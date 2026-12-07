"""V15 尾部风控护盾的纯 Python 标准库实现。

本模块只依赖 Python 标准库，可在 ``python -S`` 隔离模式下导入。默认配置取自
``ROUND2_ABLATION_REPORT.md`` 在 2026-11-29 13:15:07 生成的最新消融网格黄金高原：
``lock_ratio=0.50``、``floor_ratio=0.85``、``multiplier=3.0``、年化目标波动率
``0.15``、EWMA 半衰期 ``168`` 小时、相关性阈值 ``0.75``、相关性缩放 ``0.35``。
这组参数在双现金口径消融中保留了最高的生产级收益/Calmar 与较低尾部损失，并且
邻域稳定率满足至少 60% 的高原门槛。严格的 ``lock=0.50 + target_vol=0.08``
组合会把 24M 收益压低到约 16%，因此没有作为默认值。

四个护盾在一次 ``V15TailRiskShield.decide`` 调用中按顺序协同工作：

* CPPI 利润保险箱棘轮和冷静期微仓探针；
* 使用上一步状态的 EWMA 协方差做动态组合波动率目标；
* 滚动相关矩阵、平均成对相关性和幂迭代吸收比的拥挤降杠杆；
* 对数资金域无级插值、集中度/回撤预算和最小下单额离散化。

所有输入都进行有限数、正值、维度及边界检查。最终权重的绝对值和不会超过
1.0，现金不会为负，单币权重不会超过动态集中度上限。
"""

from dataclasses import dataclass, field
import math
import statistics
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


Number = (int, float)


def _finite(value: Any, name: str) -> float:
    if not isinstance(value, Number) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _positive(value: Any, name: str) -> float:
    value = _finite(value, name)
    if value <= 0.0:
        raise ValueError(f"{name} must be > 0")
    return value


def _bounded(value: Any, name: str, low: float, high: float) -> float:
    value = _finite(value, name)
    if value < low or value > high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return value


def validate_student_t_nu(nu: Any) -> float:
    """验证肥尾自由度，方差存在要求 ``nu > 2``。"""
    value = _finite(nu, "student_t_nu")
    if value <= 2.0:
        raise ValueError("student_t_nu must be > 2")
    return value


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _as_vector(values: Sequence[float], size: Optional[int] = None, name: str = "vector") -> List[float]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a numeric sequence")
    result = [_finite(v, f"{name}[{i}]") for i, v in enumerate(values)]
    if not result:
        raise ValueError(f"{name} must not be empty")
    if size is not None and len(result) != size:
        raise ValueError(f"{name} length {len(result)} does not match {size}")
    return result


def _matrix(values: Sequence[Sequence[float]], size: Optional[int] = None, name: str = "matrix") -> List[List[float]]:
    rows = [list(row) for row in values]
    if not rows:
        raise ValueError(f"{name} must not be empty")
    n = len(rows)
    if size is not None and n != size:
        raise ValueError(f"{name} must be {size}x{size}")
    if any(len(row) != n for row in rows):
        raise ValueError(f"{name} must be square")
    result = []
    for i, row in enumerate(rows):
        result.append([_finite(v, f"{name}[{i}][{j}]") for j, v in enumerate(row)])
    return result


def _mat_vec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> List[float]:
    return [sum(row[j] * vector[j] for j in range(len(vector))) for row in matrix]


def _outer(vector: Sequence[float]) -> List[List[float]]:
    return [[a * b for b in vector] for a in vector]


def _jacobi_eigh(matrix: Sequence[Sequence[float]], tolerance: float = 1.0e-14) -> Tuple[List[float], List[List[float]]]:
    """确定性 Jacobi 实对称特征值分解，返回升序特征值和列向量矩阵。"""
    a = _symmetrise([[float(value) for value in row] for row in matrix])
    n = len(a)
    vectors = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [a[0][0]], vectors
    for _ in range(max(32, n * n * 12)):
        p, q, largest = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(a[i][j]) > largest:
                    largest, p, q = abs(a[i][j]), i, j
        if largest <= tolerance:
            break
        theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
        cosine, sine = math.cos(theta), math.sin(theta)
        for k in range(n):
            if k != p and k != q:
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = cosine * akp - sine * akq
                a[k][q] = a[q][k] = sine * akp + cosine * akq
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = cosine * cosine * app - 2.0 * sine * cosine * apq + sine * sine * aqq
        a[q][q] = sine * sine * app + 2.0 * sine * cosine * apq + cosine * cosine * aqq
        a[p][q] = a[q][p] = 0.0
        for k in range(n):
            vkp, vkq = vectors[k][p], vectors[k][q]
            vectors[k][p] = cosine * vkp - sine * vkq
            vectors[k][q] = sine * vkp + cosine * vkq
    order = sorted(range(n), key=lambda index: (a[index][index], index))
    return [a[index][index] for index in order], [[vectors[row][index] for index in order] for row in range(n)]


def _reconstruct(eigenvalues: Sequence[float], vectors: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(eigenvalues)
    return [[sum(vectors[i][k] * eigenvalues[k] * vectors[j][k] for k in range(n)) for j in range(n)] for i in range(n)]


def _min_symmetric_eigenvalue(matrix: Sequence[Sequence[float]]) -> float:
    values, _ = _jacobi_eigh(matrix)
    return min(values)


def _project_psd(matrix: Sequence[Sequence[float]], floor: float = 0.0) -> List[List[float]]:
    values, vectors = _jacobi_eigh(matrix)
    return _symmetrise(_reconstruct([max(float(floor), value) for value in values], vectors))


def _symmetrise(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(matrix)
    return [[0.5 * (matrix[i][j] + matrix[j][i]) for j in range(n)] for i in range(n)]


def repair_psd_covariance(
    covariance: Sequence[Sequence[float]],
    variance_floor: float = 1.0e-12,
    diagonal_loading: float = 1.0e-10,
) -> List[List[float]]:
    """对称化并以对角加载修复非 PSD 或数值退化协方差矩阵。"""
    variance_floor = _positive(variance_floor, "variance_floor")
    diagonal_loading = _finite(diagonal_loading, "diagonal_loading")
    if diagonal_loading < 0.0:
        raise ValueError("diagonal_loading must be >= 0")
    matrix = _matrix(covariance, name="covariance")
    n = len(matrix)
    result = _symmetrise(matrix)
    values, vectors = _jacobi_eigh(result)
    values = [max(variance_floor, value + diagonal_loading) for value in values]
    result = _symmetrise(_reconstruct(values, vectors))
    for i in range(n):
        result[i][i] = max(variance_floor, result[i][i])
    return _symmetrise(result)


def repair_psd_correlation(correlation: Sequence[Sequence[float]]) -> List[List[float]]:
    """对显式相关矩阵做对称化、PSD 投影和单位对角线恢复。"""
    matrix = _matrix(correlation, name="correlation_matrix")
    n = len(matrix)
    matrix = _symmetrise(matrix)
    for i in range(n):
        matrix[i][i] = 1.0
        for j in range(i):
            matrix[i][j] = matrix[j][i] = _clamp(matrix[i][j], -1.0, 1.0)
    for _ in range(3):
        matrix = _project_psd(matrix, 0.0)
        scale = [math.sqrt(max(matrix[i][i], 1.0e-15)) for i in range(n)]
        matrix = [[matrix[i][j] / (scale[i] * scale[j]) for j in range(n)] for i in range(n)]
        for i in range(n):
            matrix[i][i] = 1.0
    matrix = _symmetrise(matrix)
    for i in range(n):
        for j in range(i):
            matrix[i][j] = matrix[j][i] = _clamp(matrix[i][j], -1.0, 1.0)
    return matrix


def _correlation_from_covariance(covariance: Sequence[Sequence[float]], variance_floor: float) -> List[List[float]]:
    n = len(covariance)
    result = [[0.0] * n for _ in range(n)]
    std = [math.sqrt(max(variance_floor, covariance[i][i])) for i in range(n)]
    for i in range(n):
        result[i][i] = 1.0
        for j in range(i):
            value = covariance[i][j] / (std[i] * std[j])
            value = _clamp(value, -1.0, 1.0)
            result[i][j] = result[j][i] = value
    return repair_psd_correlation(result)


def covariance_from_returns(
    returns: Sequence[Sequence[float]],
    variance_floor: float = 1.0e-12,
) -> List[List[float]]:
    """用标准库统计量计算样本协方差，样本不足时返回对角方差下界。"""
    rows = [list(row) for row in returns]
    if not rows:
        raise ValueError("returns must not be empty")
    n = len(rows[0])
    data = [_as_vector(row, n, "returns row") for row in rows]
    variance_floor = _positive(variance_floor, "variance_floor")
    if len(data) < 2:
        return [[variance_floor if i == j else 0.0 for j in range(n)] for i in range(n)]
    means = [statistics.fmean(row[j] for row in data) for j in range(n)]
    denom = float(len(data) - 1)
    result = []
    for i in range(n):
        row = []
        for j in range(n):
            value = sum((x[i] - means[i]) * (x[j] - means[j]) for x in data) / denom
            row.append(max(variance_floor, value) if i == j else value)
        result.append(row)
    return repair_psd_covariance(result, variance_floor=variance_floor)


def average_pairwise_correlation(
    correlation: Sequence[Sequence[float]],
    exclude_indices: Iterable[int] = (),
) -> float:
    """返回非对角元素的均值，通常排除 XAUT 对冲列。"""
    matrix = _matrix(correlation, name="correlation")
    excluded = set(exclude_indices)
    values = [
        matrix[i][j]
        for i in range(len(matrix))
        for j in range(i)
        if i not in excluded and j not in excluded
    ]
    return _clamp(statistics.fmean(values) if values else 0.0, -1.0, 1.0)


def principal_eigenvalue_power_iteration(
    matrix: Sequence[Sequence[float]],
    iterations: int = 60,
    tolerance: float = 1.0e-10,
) -> float:
    """兼容旧 API 的确定性最大特征值计算。"""
    matrix = _matrix(matrix, name="matrix")
    _positive(iterations, "iterations")
    _positive(tolerance, "tolerance")
    values, _ = _jacobi_eigh(matrix)
    return max(0.0, float(max(values)))


def absorption_ratio(correlation: Sequence[Sequence[float]]) -> float:
    """主特征值吸收比 ``lambda_max / trace``，结果限制在 [0, 1]。"""
    raw = _matrix(correlation, name="correlation")
    raw_trace = sum(max(0.0, raw[i][i]) for i in range(len(raw)))
    if raw_trace <= 1.0e-15:
        return 0.0
    matrix = repair_psd_correlation(raw)
    trace = sum(max(0.0, matrix[i][i]) for i in range(len(matrix)))
    if trace <= 1.0e-15:
        return 0.0
    return _clamp(principal_eigenvalue_power_iteration(matrix) / trace)


def log_interpolate(knots_x: Sequence[float], knots_y: Sequence[float], value: float) -> float:
    """在正资金节点的对数域做连续线性插值。"""
    xs = [_positive(x, "knots_x") for x in knots_x]
    ys = [_finite(y, "knots_y") for y in knots_y]
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("knots must have equal length >= 2")
    if any(xs[i] >= xs[i + 1] for i in range(len(xs) - 1)):
        raise ValueError("knots_x must be strictly increasing")
    value = _positive(value, "value")
    x = math.log(value)
    lx = [math.log(v) for v in xs]
    if x <= lx[0]:
        return ys[0]
    if x >= lx[-1]:
        return ys[-1]
    for i in range(len(lx) - 1):
        if lx[i] <= x <= lx[i + 1]:
            fraction = (x - lx[i]) / (lx[i + 1] - lx[i])
            return ys[i] + fraction * (ys[i + 1] - ys[i])
    return ys[-1]


@dataclass
class ShieldConfig:
    """V15 四组件配置和所有可审计边界。"""

    initial_equity: float = 400.0
    floor_ratio: float = 0.85
    lock_ratio: float = 0.50
    multiplier: float = 3.0
    target_ann_vol: float = 0.15
    half_life_hours: float = 168.0
    periods_per_year: float = 365.0 * 24.0
    corr_threshold: float = 0.75
    corr_scale: float = 0.35
    absorption_floor: float = 0.0
    net_exposure_threshold: float = 0.50
    long_gross_threshold: float = 0.70
    fast_window_hours: int = 48
    slow_window_hours: int = 168
    cppi_cooldown_steps: int = 6
    low_cushion_threshold: float = 0.10
    probe_fraction: float = 0.05
    max_single_weight: float = 0.35
    min_notional_rmb: float = 6.8 * 7.24
    xaut_symbol: str = "XAUT-USDT"
    xaut_vol_threshold: float = 0.08
    xaut_jump_threshold: float = 0.08
    xaut_short_loss_threshold: float = 0.12
    xaut_sync_corr_threshold: float = 0.60
    xaut_max_stressed_weight: float = 0.15
    xaut_short_window_hours: int = 6
    variance_floor: float = 1.0e-12
    diagonal_loading: float = 1.0e-10
    capital_knots_rmb: Tuple[float, ...] = (400.0, 3000.0, 30000.0, 200000.0, 1000000.0)
    slots_knots: Tuple[float, ...] = (2.0, 3.0, 5.0, 8.0, 10.0)
    w_max_knots: Tuple[float, ...] = (0.60, 0.52, 0.45, 0.38, 0.35)
    dd_budget_knots: Tuple[float, ...] = (0.12, 0.16, 0.20, 0.25, 0.30)
    student_t_nu: Optional[float] = None
    crash_fee_slippage_multiplier: float = 4.0
    # aliases accepted by callers that use the Round 2 report naming.
    target_vol: Optional[float] = None
    half_life: Optional[float] = None
    nu: Optional[float] = None

    @classmethod
    def micro_growth_preset(cls) -> "ShieldConfig":
        """400 RMB 到 30,000 RMB 的稳健滚雪球档案。"""
        return cls(
            initial_equity=400.0, floor_ratio=0.82, lock_ratio=0.35,
            multiplier=2.60, target_ann_vol=0.18, corr_threshold=0.78,
            corr_scale=0.35, max_single_weight=0.45,
            xaut_max_stressed_weight=0.15,
        )

    @classmethod
    def institutional_preset(cls) -> "ShieldConfig":
        """30,000 RMB 到 1,000,000 RMB 的低 CVaR 保本档案。"""
        return cls(
            initial_equity=30000.0, floor_ratio=0.92, lock_ratio=0.75,
            multiplier=1.50, target_ann_vol=0.08, corr_threshold=0.70,
            corr_scale=0.25, max_single_weight=0.30,
            cppi_cooldown_steps=8, low_cushion_threshold=0.12,
            xaut_max_stressed_weight=0.10,
        )

    def __post_init__(self) -> None:
        if self.target_vol is not None:
            self.target_ann_vol = self.target_vol
        if self.half_life is not None:
            self.half_life_hours = self.half_life
        if self.nu is not None:
            self.student_t_nu = self.nu
        self.initial_equity = _positive(self.initial_equity, "initial_equity")
        self.floor_ratio = _bounded(self.floor_ratio, "floor_ratio", 0.0, 1.0)
        self.lock_ratio = _bounded(self.lock_ratio, "lock_ratio", 0.0, 1.0)
        self.multiplier = _positive(self.multiplier, "multiplier")
        self.target_ann_vol = _positive(self.target_ann_vol, "target_ann_vol")
        self.half_life_hours = _positive(self.half_life_hours, "half_life_hours")
        self.target_vol = self.target_ann_vol
        self.half_life = self.half_life_hours
        self.periods_per_year = _positive(self.periods_per_year, "periods_per_year")
        self.corr_threshold = _bounded(self.corr_threshold, "corr_threshold", -1.0, 1.0)
        self.corr_scale = _bounded(self.corr_scale, "corr_scale", 0.0, 1.0)
        self.absorption_floor = _bounded(self.absorption_floor, "absorption_floor", 0.0, 1.0)
        self.net_exposure_threshold = _bounded(self.net_exposure_threshold, "net_exposure_threshold", -1.0, 1.0)
        self.long_gross_threshold = _bounded(self.long_gross_threshold, "long_gross_threshold", 0.0, 1.0)
        self.fast_window_hours = int(_positive(self.fast_window_hours, "fast_window_hours"))
        self.slow_window_hours = int(_positive(self.slow_window_hours, "slow_window_hours"))
        if self.fast_window_hours > self.slow_window_hours:
            raise ValueError("fast_window_hours must be <= slow_window_hours")
        self.cppi_cooldown_steps = int(_positive(self.cppi_cooldown_steps, "cppi_cooldown_steps"))
        self.low_cushion_threshold = _bounded(self.low_cushion_threshold, "low_cushion_threshold", 0.0, 1.0)
        self.probe_fraction = _bounded(self.probe_fraction, "probe_fraction", 0.0, 1.0)
        self.max_single_weight = _bounded(self.max_single_weight, "max_single_weight", 0.0, 1.0)
        self.min_notional_rmb = _positive(self.min_notional_rmb, "min_notional_rmb")
        self.xaut_vol_threshold = _positive(self.xaut_vol_threshold, "xaut_vol_threshold")
        self.xaut_jump_threshold = _positive(self.xaut_jump_threshold, "xaut_jump_threshold")
        self.xaut_short_loss_threshold = _positive(self.xaut_short_loss_threshold, "xaut_short_loss_threshold")
        self.xaut_sync_corr_threshold = _bounded(self.xaut_sync_corr_threshold, "xaut_sync_corr_threshold", -1.0, 1.0)
        self.xaut_max_stressed_weight = _bounded(self.xaut_max_stressed_weight, "xaut_max_stressed_weight", 0.0, 1.0)
        self.xaut_short_window_hours = int(_positive(self.xaut_short_window_hours, "xaut_short_window_hours"))
        if self.student_t_nu is not None:
            self.student_t_nu = validate_student_t_nu(self.student_t_nu)
        self.crash_fee_slippage_multiplier = _positive(self.crash_fee_slippage_multiplier, "crash_fee_slippage_multiplier")
        self.variance_floor = _positive(self.variance_floor, "variance_floor")
        self.diagonal_loading = _finite(self.diagonal_loading, "diagonal_loading")
        if self.diagonal_loading < 0.0:
            raise ValueError("diagonal_loading must be >= 0")
        self.capital_knots_rmb = tuple(_positive(v, "capital_knots_rmb") for v in self.capital_knots_rmb)
        self.slots_knots = tuple(_positive(v, "slots_knots") for v in self.slots_knots)
        self.w_max_knots = tuple(_bounded(v, "w_max_knots", 0.0, 1.0) for v in self.w_max_knots)
        self.dd_budget_knots = tuple(_bounded(v, "dd_budget_knots", 0.0, 1.0) for v in self.dd_budget_knots)
        if not (len(self.capital_knots_rmb) == len(self.slots_knots) == len(self.w_max_knots) == len(self.dd_budget_knots)):
            raise ValueError("capital interpolation knot arrays must have equal length")
        if any(self.capital_knots_rmb[i] >= self.capital_knots_rmb[i + 1] for i in range(len(self.capital_knots_rmb) - 1)):
            raise ValueError("capital_knots_rmb must be strictly increasing")


RiskShieldConfig = ShieldConfig
V15Config = ShieldConfig


@dataclass
class ShieldState:
    initial_equity: float
    peak_equity: float
    floor: float
    cooldown_remaining: int = 0
    covariance: Optional[List[List[float]]] = None
    returns_history: List[List[float]] = field(default_factory=list)
    symbols: Tuple[str, ...] = ()
    steps: int = 0


@dataclass
class ShieldDecision:
    equity: float
    peak_equity: float
    floor: float
    cushion: float
    cushion_ratio: float
    cppi_scale: float
    volatility_ann: float
    volatility_scale: float
    correlation: float
    absorption_ratio: float
    correlation_scale: float
    effective_scale: float
    target_weights: Dict[str, float]
    cash_weight: float
    effective_slots: float
    max_single_weight: float
    drawdown_budget: float
    drawdown: float
    reasons: Tuple[str, ...] = ()
    state: Dict[str, Any] = field(default_factory=dict)

    @property
    def final_weights(self) -> Dict[str, float]:
        return self.target_weights

    @property
    def cash_ratio(self) -> float:
        return self.cash_weight

    def as_dict(self) -> Dict[str, Any]:
        return {
            "equity": self.equity,
            "peak_equity": self.peak_equity,
            "floor": self.floor,
            "cushion": self.cushion,
            "cushion_ratio": self.cushion_ratio,
            "cppi_scale": self.cppi_scale,
            "volatility_ann": self.volatility_ann,
            "volatility_scale": self.volatility_scale,
            "correlation": self.correlation,
            "absorption_ratio": self.absorption_ratio,
            "correlation_scale": self.correlation_scale,
            "effective_scale": self.effective_scale,
            "target_weights": dict(self.target_weights),
            "cash_weight": self.cash_weight,
            "effective_slots": self.effective_slots,
            "max_single_weight": self.max_single_weight,
            "drawdown_budget": self.drawdown_budget,
            "drawdown": self.drawdown,
            "reasons": list(self.reasons),
            "state": dict(self.state),
        }


class V15TailRiskShield:
    """可插拔的四组件尾部风险护盾引擎。"""

    def __init__(self, config: Optional[ShieldConfig] = None, symbols: Optional[Sequence[str]] = None) -> None:
        self.config = config if config is not None else ShieldConfig()
        if symbols is not None:
            if not symbols:
                raise ValueError("symbols must not be empty")
            self.symbols = tuple(str(s) for s in symbols)
            if len(set(self.symbols)) != len(self.symbols):
                raise ValueError("symbols must be unique")
        else:
            self.symbols = ()
        self.state = ShieldState(
            initial_equity=self.config.initial_equity,
            peak_equity=self.config.initial_equity,
            floor=self.config.floor_ratio * self.config.initial_equity,
            symbols=self.symbols,
        )
        self._decision_cache: Dict[Any, ShieldDecision] = {}

    def reset(self, equity: Optional[float] = None) -> None:
        value = self.config.initial_equity if equity is None else _positive(equity, "equity")
        self.state = ShieldState(
            initial_equity=value,
            peak_equity=value,
            floor=self.config.floor_ratio * value,
            symbols=self.symbols,
        )
        self._decision_cache = {}

    def _weight_map(self, target_weights: Mapping[str, float] | Sequence[float]) -> Dict[str, float]:
        if isinstance(target_weights, Mapping):
            result = {str(k): _finite(v, f"weight[{k}]") for k, v in target_weights.items()}
            if not result:
                raise ValueError("target_weights must not be empty")
            if not self.symbols:
                self.symbols = tuple(sorted(result))
                self.state.symbols = self.symbols
            unknown = sorted(set(result) - set(self.symbols))
            if unknown:
                raise ValueError(f"unknown symbols: {unknown}")
            return {s: result.get(s, 0.0) for s in self.symbols}
        vector = _as_vector(target_weights, name="target_weights")
        if not self.symbols:
            self.symbols = tuple(f"asset_{i}" for i in range(len(vector)))
            self.state.symbols = self.symbols
        if len(vector) != len(self.symbols):
            raise ValueError("target_weights length does not match symbols")
        return dict(zip(self.symbols, vector))

    def _normalise_initial(self, weights: Mapping[str, float]) -> Dict[str, float]:
        gross = sum(abs(v) for v in weights.values())
        if gross <= 1.0:
            return dict(weights)
        return {k: v / gross for k, v in weights.items()}

    def _update_floor(self, equity: float) -> Tuple[float, float, float]:
        state = self.state
        state.peak_equity = max(state.peak_equity, equity)
        proposed = state.initial_equity * self.config.floor_ratio + self.config.lock_ratio * max(
            0.0, state.peak_equity - state.initial_equity
        )
        state.floor = max(state.floor, proposed)
        cushion = max(0.0, equity - state.floor)
        return state.floor, cushion, cushion / equity

    def _lagged_covariance(
        self,
        count: int,
        covariance: Optional[Sequence[Sequence[float]]],
    ) -> List[List[float]]:
        if covariance is not None:
            matrix = _matrix(covariance, count, "covariance")
            return repair_psd_covariance(matrix, self.config.variance_floor, self.config.diagonal_loading)
        if self.state.covariance is not None:
            return repair_psd_covariance(self.state.covariance, self.config.variance_floor, self.config.diagonal_loading)
        return [[self.config.variance_floor if i == j else 0.0 for j in range(count)] for i in range(count)]

    def _ewma_update(self, current_returns: Sequence[float], covariance: List[List[float]]) -> List[List[float]]:
        alpha = 1.0 - math.exp(-math.log(2.0) / self.config.half_life_hours)
        sample = _outer(current_returns)
        updated = [
            [(1.0 - alpha) * covariance[i][j] + alpha * sample[i][j] for j in range(len(current_returns))]
            for i in range(len(current_returns))
        ]
        return repair_psd_covariance(updated, self.config.variance_floor, self.config.diagonal_loading)

    def _rolling_correlation(
        self,
        count: int,
        supplied: Optional[Sequence[Sequence[float]]],
    ) -> Tuple[float, float, List[List[float]]]:
        if supplied is not None:
            matrices = [repair_psd_correlation(_matrix(supplied, count, "lagged_correlation_matrix"))]
        elif len(self.state.returns_history) >= 2:
            matrices = []
            for window_size in (self.config.fast_window_hours, self.config.slow_window_hours):
                window = self.state.returns_history[-window_size:]
                matrices.append(_correlation_from_covariance(covariance_from_returns(window, self.config.variance_floor), self.config.variance_floor))
        else:
            matrix = [[1.0 if i == j else 0.0 for j in range(count)] for i in range(count)]
            return 0.0, 0.0, matrix
        xaut_index = self.symbols.index(self.config.xaut_symbol) if self.config.xaut_symbol in self.symbols else -1
        excluded = () if xaut_index < 0 else (xaut_index,)
        metrics = []
        for matrix in matrices:
            if xaut_index >= 0 and count > 1:
                reduced = [[matrix[i][j] for j in range(count) if j != xaut_index] for i in range(count) if i != xaut_index]
            else:
                reduced = matrix
            metrics.append((average_pairwise_correlation(matrix, excluded), absorption_ratio(reduced)))
        # A fast-window spike is the relevant signal for a breakdown.  Taking the
        # component-wise maximum keeps the shield responsive while the covariance
        # and portfolio volatility paths remain strictly one-step lagged.
        selected = max(matrices, key=lambda matrix: average_pairwise_correlation(matrix, excluded))
        return max(metric[0] for metric in metrics), max(metric[1] for metric in metrics), selected

    def _corr_adjust(
        self,
        weights: Mapping[str, float],
        avg_corr: float,
        ar: float,
    ) -> Tuple[Dict[str, float], float, bool]:
        non_xaut_long = sum(max(0.0, w) for s, w in weights.items() if s != self.config.xaut_symbol)
        net_exposure = sum(weights.values())
        crowded_exposure = net_exposure > self.config.net_exposure_threshold or non_xaut_long > self.config.long_gross_threshold
        absorption_ok = self.config.absorption_floor <= 0.0 or ar >= self.config.absorption_floor
        crowded = avg_corr >= self.config.corr_threshold and crowded_exposure and absorption_ok
        if not crowded:
            return dict(weights), 1.0, False
        denominator = max(1.0e-12, 1.0 - self.config.corr_threshold)
        stress = _clamp((avg_corr - self.config.corr_threshold) / denominator)
        if self.config.absorption_floor > 0.0:
            stress = max(stress, _clamp((ar - self.config.absorption_floor) / max(1.0e-12, 1.0 - self.config.absorption_floor)))
        factor = _clamp(1.0 - (1.0 - self.config.corr_scale) * stress)
        adjusted = {
            symbol: (value if symbol == self.config.xaut_symbol else value * factor)
            for symbol, value in weights.items()
        }
        return adjusted, factor, True

    def _xaut_adjust(
        self,
        weights: Mapping[str, float],
    ) -> Tuple[Dict[str, float], float, List[str], Dict[str, float]]:
        """对 XAUT 独立执行波动、跳跃、短窗损失和同步下跌保护。"""
        symbol = self.config.xaut_symbol
        if symbol not in weights or not self.state.returns_history:
            return dict(weights), 1.0, [], {
                "xaut_volatility": 0.0,
                "xaut_short_loss": 0.0,
                "xaut_sync_correlation": 0.0,
            }
        index = self.symbols.index(symbol)
        history = self.state.returns_history[-self.config.xaut_short_window_hours:]
        xaut = [row[index] for row in history]
        volatility = statistics.pstdev(xaut) if len(xaut) > 1 else abs(xaut[-1])
        short_loss = max(0.0, 1.0 - math.prod(max(1.0e-12, 1.0 + value) for value in xaut))
        sync = 0.0
        if len(history) >= 2 and len(self.symbols) > 1:
            non_xaut = [statistics.fmean(row[j] for j in range(len(self.symbols)) if j != index) for row in history]
            mean_x, mean_n = statistics.fmean(xaut), statistics.fmean(non_xaut)
            cov = sum((x - mean_x) * (y - mean_n) for x, y in zip(xaut, non_xaut))
            sx = math.sqrt(sum((x - mean_x) ** 2 for x in xaut))
            sy = math.sqrt(sum((y - mean_n) ** 2 for y in non_xaut))
            sync = cov / (sx * sy) if sx > 1.0e-15 and sy > 1.0e-15 else 0.0
        stress = 0.0
        reasons: List[str] = []
        if volatility > self.config.xaut_vol_threshold:
            stress = max(stress, _clamp((volatility - self.config.xaut_vol_threshold) / self.config.xaut_vol_threshold))
            reasons.append("xaut_tail_volatility")
        if short_loss > self.config.xaut_short_loss_threshold or abs(xaut[-1]) > self.config.xaut_jump_threshold:
            stress = max(stress, _clamp(short_loss / self.config.xaut_short_loss_threshold))
            reasons.append("xaut_tail_loss")
        if sync >= self.config.xaut_sync_corr_threshold and statistics.fmean(xaut) < 0.0:
            stress = max(stress, _clamp(0.5 + (sync - self.config.xaut_sync_corr_threshold) / max(1.0e-12, 1.0 - self.config.xaut_sync_corr_threshold)))
            reasons.append("xaut_sync_breakdown")
        factor = _clamp(1.0 - stress)
        adjusted = dict(weights)
        if stress > 0.0:
            adjusted[symbol] = math.copysign(min(abs(weights[symbol]) * factor, self.config.xaut_max_stressed_weight), weights[symbol])
        return adjusted, factor, reasons, {
            "xaut_volatility": volatility,
            "xaut_short_loss": short_loss,
            "xaut_sync_correlation": sync,
        }

    def _stepless(
        self,
        weights: Mapping[str, float],
        equity: float,
        drawdown: float,
    ) -> Tuple[Dict[str, float], float, float, float, float]:
        config = self.config
        slots = log_interpolate(config.capital_knots_rmb, config.slots_knots, equity)
        dynamic_cap = min(config.max_single_weight, log_interpolate(config.capital_knots_rmb, config.w_max_knots, equity))
        budget = log_interpolate(config.capital_knots_rmb, config.dd_budget_knots, equity)
        budget_scale = 1.0 if drawdown <= budget or drawdown <= 0.0 else max(0.10, budget / drawdown)
        ordered = sorted(weights.items(), key=lambda item: (-abs(item[1]), item[0]))
        full_slots = min(len(ordered), int(math.floor(slots)))
        fraction = max(0.0, min(1.0, slots - math.floor(slots)))
        kept: Dict[str, float] = {}
        for index, (symbol, value) in enumerate(ordered):
            if index < full_slots:
                kept[symbol] = value
            elif index == full_slots and fraction > 1.0e-12:
                kept[symbol] = value * fraction
            else:
                kept[symbol] = 0.0
        clipped = {symbol: _clamp(value, -dynamic_cap, dynamic_cap) * budget_scale for symbol, value in kept.items()}
        gross = sum(abs(value) for value in clipped.values())
        if gross > 1.0:
            clipped = {symbol: value / gross for symbol, value in clipped.items()}
        # Minimum order clipping uses whole notional units and is followed by a final gross cap.
        discrete: Dict[str, float] = {}
        for symbol, value in clipped.items():
            notional = abs(value) * equity
            units = math.floor((notional + 1.0e-10) / config.min_notional_rmb)
            discrete[symbol] = math.copysign(units * config.min_notional_rmb / equity, value) if units > 0 else 0.0
        gross = sum(abs(value) for value in discrete.values())
        if gross > 1.0:
            factor = 1.0 / gross
            discrete = {symbol: value * factor for symbol, value in discrete.items()}
            gross = 1.0
        # Rounding can overshoot the concentration cap by one floating point ulp.
        discrete = {symbol: _clamp(value, -dynamic_cap, dynamic_cap) for symbol, value in discrete.items()}
        gross = min(1.0, sum(abs(value) for value in discrete.values()))
        return discrete, slots, dynamic_cap, budget, gross

    def capital_profile(self, equity: float, drawdown: float = 0.0) -> Dict[str, float]:
        """公开无级资金曲线，便于路由层在下单前审计槽位和预算。"""
        equity = _positive(equity, "equity")
        drawdown = _bounded(drawdown, "drawdown", 0.0, 1.0)
        return {
            "effective_slots": log_interpolate(self.config.capital_knots_rmb, self.config.slots_knots, equity),
            "max_single_weight": min(self.config.max_single_weight, log_interpolate(self.config.capital_knots_rmb, self.config.w_max_knots, equity)),
            "drawdown_budget": log_interpolate(self.config.capital_knots_rmb, self.config.dd_budget_knots, equity),
            "drawdown_scale": 1.0 if drawdown <= log_interpolate(self.config.capital_knots_rmb, self.config.dd_budget_knots, equity) else max(0.10, log_interpolate(self.config.capital_knots_rmb, self.config.dd_budget_knots, equity) / drawdown),
        }

    def decide(
        self,
        equity: float,
        target_weights: Mapping[str, float] | Sequence[float],
        returns: Optional[Sequence[float]] = None,
        covariance: Optional[Sequence[Sequence[float]]] = None,
        correlation_matrix: Optional[Sequence[Sequence[float]]] = None,
        drawdown: Optional[float] = None,
        *,
        lagged_covariance: Optional[Sequence[Sequence[float]]] = None,
        lagged_correlation_matrix: Optional[Sequence[Sequence[float]]] = None,
        observation_id: Any = None,
        bar_id: Any = None,
    ) -> ShieldDecision:
        if observation_id is not None and bar_id is not None and observation_id != bar_id:
            raise ValueError("observation_id and bar_id must match when both are supplied")
        cache_key = observation_id if observation_id is not None else bar_id
        if cache_key is not None:
            try:
                cached = self._decision_cache.get(cache_key)
            except TypeError as exc:
                raise ValueError("observation_id must be hashable") from exc
            if cached is not None:
                return cached
        equity = _positive(equity, "equity")
        weights = self._weight_map(target_weights)
        count = len(weights)
        if returns is not None:
            current_returns = _as_vector(returns, count, "returns")
        else:
            current_returns = None
        floor, cushion, cushion_ratio = self._update_floor(equity)
        if drawdown is None:
            drawdown = max(0.0, (self.state.peak_equity - equity) / self.state.peak_equity)
        drawdown = _bounded(drawdown, "drawdown", 0.0, 1.0)
        # 新参数明确表示调用者提供的是滞后矩阵，旧别名保留兼容性。
        lagged_cov = self._lagged_covariance(count, lagged_covariance if lagged_covariance is not None else covariance)
        weights = self._normalise_initial(weights)
        variance = sum(weights[symbol_i] * lagged_cov[i][j] * weights[symbol_j] for i, symbol_i in enumerate(weights) for j, symbol_j in enumerate(weights))
        volatility_ann = math.sqrt(max(self.config.variance_floor, variance) * self.config.periods_per_year)
        volatility_scale = _clamp(self.config.target_ann_vol / volatility_ann) if volatility_ann > 0.0 else 1.0

        avg_corr, ar, corr_matrix = self._rolling_correlation(
            count,
            lagged_correlation_matrix if lagged_correlation_matrix is not None else correlation_matrix,
        )
        weights, correlation_scale, corr_triggered = self._corr_adjust(weights, avg_corr, ar)
        weights, xaut_scale, xaut_reasons, xaut_metrics = self._xaut_adjust(weights)
        cppi_scale = _clamp(self.config.multiplier * cushion_ratio)
        reasons: List[str] = []
        reasons.extend(xaut_reasons)
        probe_requested = False
        if cushion_ratio <= self.config.low_cushion_threshold:
            if self.state.cooldown_remaining > 0:
                cppi_scale = 0.0
                reasons.append("cppi_low_cushion_cooldown")
                self.state.cooldown_remaining -= 1
            else:
                if self.config.probe_fraction > 0.0:
                    cppi_scale = max(cppi_scale, self.config.probe_fraction)
                    probe_requested = True
                    reasons.append("cppi_recovery_probe")
        if corr_triggered:
            reasons.append("correlation_breakdown")
        if volatility_scale < 1.0:
            reasons.append("volatility_target")
        combined_scale = _clamp(cppi_scale * volatility_scale * correlation_scale)
        scaled = {symbol: value * combined_scale for symbol, value in weights.items()}
        if xaut_scale < 1.0 and self.config.xaut_symbol in scaled:
            scaled[self.config.xaut_symbol] *= xaut_scale
        final_weights, slots, dynamic_cap, budget, gross = self._stepless(scaled, equity, drawdown)
        if probe_requested:
            if gross > 0.0:
                self.state.cooldown_remaining = self.config.cppi_cooldown_steps
            else:
                self.state.cooldown_remaining = 0
                reasons.append("cppi_probe_blocked_min_notional")
        cash = _clamp(1.0 - gross)

        if current_returns is not None:
            self.state.covariance = self._ewma_update(current_returns, lagged_cov)
            self.state.returns_history.append(current_returns)
            maximum_history = max(self.config.slow_window_hours * 2, 32)
            if len(self.state.returns_history) > maximum_history:
                self.state.returns_history = self.state.returns_history[-maximum_history:]
        self.state.steps += 1
        state_snapshot = {
            "steps": self.state.steps,
            "cooldown_remaining": self.state.cooldown_remaining,
            "lagged_covariance_used": True,
            "gross_exposure": gross,
            "leverage_ok": gross <= 1.0 + 1.0e-12,
            "cash_nonnegative": cash >= -1.0e-12,
            "observation_id": cache_key,
            **xaut_metrics,
        }
        decision = ShieldDecision(
            equity=equity,
            peak_equity=self.state.peak_equity,
            floor=floor,
            cushion=cushion,
            cushion_ratio=cushion_ratio,
            cppi_scale=cppi_scale,
            volatility_ann=volatility_ann,
            volatility_scale=volatility_scale,
            correlation=avg_corr,
            absorption_ratio=ar,
            correlation_scale=correlation_scale,
            effective_scale=_clamp(combined_scale * xaut_scale),
            target_weights=final_weights,
            cash_weight=cash,
            effective_slots=slots,
            max_single_weight=dynamic_cap,
            drawdown_budget=budget,
            drawdown=drawdown,
            reasons=tuple(reasons),
            state=state_snapshot,
        )
        if cache_key is not None:
            self._decision_cache[cache_key] = decision
        return decision

    step = decide
    evaluate = decide
    update = decide
    apply = decide
    run = decide


V15TailRiskShieldEngine = V15TailRiskShield
TailRiskShield = V15TailRiskShield


__all__ = [
    "ShieldConfig", "RiskShieldConfig", "V15Config", "ShieldState", "ShieldDecision",
    "V15TailRiskShield", "V15TailRiskShieldEngine", "TailRiskShield", "repair_psd_covariance", "repair_psd_correlation",
    "covariance_from_returns", "average_pairwise_correlation", "principal_eigenvalue_power_iteration",
    "absorption_ratio", "log_interpolate",
    "validate_student_t_nu",
]
