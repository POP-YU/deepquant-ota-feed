#!/usr/bin/env bash
set -euo pipefail

# DeepQuant V15 云端一键全自动运行脚本（零本机负载）
# 兼容：AMD Radeon Cloud (/workspace 持久化) | 魔搭 192GB AMD MI300X | 魔搭 24GB NV | 魔搭 8核 32GB CPU | Kaggle 2xT4

WORK_BASE="/workspace"
if [ ! -d "$WORK_BASE" ]; then
  WORK_BASE="${HOME}/deepquant_cloud"
  mkdir -p "$WORK_BASE"
fi
cd "$WORK_BASE"

export MIOPEN_FIND_MODE=FAST
export MIOPEN_USER_DB_PATH="/tmp/miopen_cache"
export MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen_cache"
export PYTORCH_TUNABLEOP_ENABLED=1
export PYTORCH_TUNABLEOP_TUNING=0

echo "=== [1/3] 拉取最新 DeepQuant V15 OTA 仓 ==="
if [ -d "deepquant-ota-feed/.git" ]; then
  git -C deepquant-ota-feed pull --ff-only || true
else
  git clone --depth 1 https://github.com/POP-YU/deepquant-ota-feed.git
fi

echo "=== [2/3] 验证纯标准库 V15 生产引擎隔离导入 (python -S) ==="
python3 -S -c "
import sys; sys.path.insert(0, 'deepquant-ota-feed')
from v15_five_core_engine import DeepQuantV15FiveCoreEngine
from smart_execution_optimizer import SmartExecutionOptimizer
from v15_tail_risk_shield import V15TailRiskShield
print('✅ python -S 纯标准库 V15 三大件全部导入成功！')
"

echo "=== [3/4] 启动跨 ROCm/CUDA/CPU 自适应 EXP01 尾部护盾与离散化高原压测 ==="
python3 -u deepquant-ota-feed/workers/cloud_gpu_exp01_v15_validator.py \
  --cache-path deepquant-ota-feed/v15_ml/okx_24month_17520h_cache.json.gz \
  --out-dir "${WORK_BASE}/deepquant_exp01_out"

echo "=== [4/4] 启动跨 ROCm/CUDA/CPU 自适应 EXP02 Meta-Labeling 严谨 CPCV 验真 ==="
python3 -u deepquant-ota-feed/workers/cloud_gpu_exp02_v15_metalabel_trainer.py \
  --cache-path deepquant-ota-feed/v15_ml/okx_24month_17520h_cache.json.gz \
  --out-dir "${WORK_BASE}/deepquant_exp02_out"

echo "=== 全部完成！报告位置: ${WORK_BASE}/deepquant_exp01_out & ${WORK_BASE}/deepquant_exp02_out ==="
