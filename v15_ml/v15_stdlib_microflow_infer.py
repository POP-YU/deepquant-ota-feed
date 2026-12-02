#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V15 Student Microflow 的纯 Python 标准库推理器。

本模块不依赖 numpy、torch、scipy 或 pandas。它直接读取 NPZ 中的 NPY
v1/v2/v3 数组，严格接受 little-endian float32 的 C-order payload，然后
执行 winsorize、z-score、两层 ReLU MLP 和稳定 softmax。
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


MAGIC = b"\x93NUMPY"
_REQUIRED_ARRAYS = (
    "feat_mean", "feat_std", "feat_winsor_lo", "feat_winsor_hi",
    "w1", "b1", "w2", "b2", "w3", "b3",
    "feature_names_utf8_f32", "schema_version",
)
_EPS = 1.0e-12


@dataclass(frozen=True)
class NpyArray:
    """一个经过严格校验、按 C-order 展开的 NPY 数组。"""

    name: str
    shape: Tuple[int, ...]
    descr: str
    fortran_order: bool
    values: Tuple[float, ...]


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _is_finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(float(value)) for value in values)


def _shape_size(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        if int(dim) < 0:
            raise ValueError("NPY shape cannot contain a negative dimension")
        total *= int(dim)
    return total


def _parse_header(raw: bytes) -> Tuple[int, str, bool, Tuple[int, ...], int]:
    if len(raw) < 10 or raw[:6] != MAGIC:
        raise ValueError("invalid NPY magic")
    major, minor = raw[6], raw[7]
    if major == 1:
        header_start = 10
        header_length = struct.unpack("<H", raw[8:10])[0]
    elif major in (2, 3):
        if len(raw) < 12:
            raise ValueError("truncated NPY v2/v3 header")
        header_start = 12
        header_length = struct.unpack("<I", raw[8:12])[0]
    else:
        raise ValueError("unsupported NPY major version %d.%d" % (major, minor))
    header_end = header_start + header_length
    if header_end > len(raw):
        raise ValueError("NPY header extends beyond member payload")
    try:
        encoding = "utf-8" if major == 3 else "latin1"
        header = ast.literal_eval(raw[header_start:header_end].decode(encoding).strip())
    except (UnicodeDecodeError, SyntaxError, ValueError) as exc:
        raise ValueError("invalid NPY header literal") from exc
    if not isinstance(header, dict) or set(("descr", "fortran_order", "shape")) - set(header):
        raise ValueError("NPY header misses descr/fortran_order/shape")
    descr = header["descr"]
    fortran_order = header["fortran_order"]
    shape_obj = header["shape"]
    if not isinstance(descr, str) or not isinstance(fortran_order, bool):
        raise ValueError("invalid NPY descr or fortran_order")
    if descr != "<f4":
        raise ValueError("only little-endian float32 NPY arrays are supported")
    if fortran_order:
        raise ValueError("only C-order NPY arrays are supported")
    if isinstance(shape_obj, int):
        shape = (int(shape_obj),)
    elif isinstance(shape_obj, (tuple, list)):
        shape = tuple(int(dim) for dim in shape_obj)
    else:
        raise ValueError("NPY shape must be tuple/list")
    _shape_size(shape)
    return major, descr, fortran_order, shape, header_end


def parse_npy(raw: bytes, name: str = "<memory>") -> NpyArray:
    """解析一个完整的 NPY v1/v2/v3 C-order float32 payload。"""

    _major, descr, fortran_order, shape, data_offset = _parse_header(raw)
    expected_bytes = _shape_size(shape) * 4
    payload = raw[data_offset:]
    if len(payload) != expected_bytes:
        raise ValueError("%s payload length %d != expected %d" % (name, len(payload), expected_bytes))
    count = _shape_size(shape)
    try:
        values = tuple(float(value) for value in struct.unpack("<%df" % count, payload))
    except struct.error as exc:
        raise ValueError("cannot unpack %s" % name) from exc
    if not _is_finite(values):
        raise ValueError("%s contains NaN or Inf" % name)
    return NpyArray(name, shape, descr, bool(fortran_order), values)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_npz_arrays(npz_path: Path, manifest_path: Optional[Path] = None,
                    verify_sha256: bool = True) -> Dict[str, NpyArray]:
    """读取 NPZ，并按 manifest 校验文件 SHA-256。"""

    npz_path = Path(npz_path)
    if not npz_path.is_file():
        raise FileNotFoundError(str(npz_path))
    if manifest_path is not None:
        manifest_path = Path(manifest_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(str(manifest_path))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = str(manifest.get("sha256", "")).lower()
        if verify_sha256 and expected and sha256_file(npz_path) != expected:
            raise ValueError("NPZ sha256 mismatch")
    arrays: Dict[str, NpyArray] = {}
    with zipfile.ZipFile(str(npz_path), "r") as archive:
        for member in archive.namelist():
            if not member.endswith(".npy"):
                continue
            key = member[:-4]
            if key in arrays:
                raise ValueError("duplicate NPZ array %r" % key)
            arrays[key] = parse_npy(archive.read(member), member)
    if not arrays:
        raise ValueError("NPZ contains no NPY arrays")
    return arrays


def _require_vector(arrays: Dict[str, NpyArray], key: str) -> Tuple[float, ...]:
    arr = arrays[key]
    if len(arr.shape) != 1:
        raise ValueError("%s must be one-dimensional" % key)
    return arr.values


def _decode_feature_names(arr: NpyArray) -> Tuple[str, ...]:
    if len(arr.shape) != 2:
        raise ValueError("feature_names_utf8_f32 must be a matrix")
    rows, width = arr.shape
    names: List[str] = []
    for row in range(rows):
        data = bytearray()
        for value in arr.values[row * width:(row + 1) * width]:
            code = int(round(value))
            if code == 0:
                break
            if not 0 <= code <= 255:
                raise ValueError("feature name byte out of range")
            data.append(code)
        try:
            names.append(bytes(data).decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 feature name") from exc
    return tuple(names)


class MicroflowModel:
    """加载后的 V15 float32 Student 模型。"""

    def __init__(self, arrays: Dict[str, NpyArray], npz_sha256: str = "") -> None:
        missing = [key for key in _REQUIRED_ARRAYS if key not in arrays]
        if missing:
            raise ValueError("NPZ missing required arrays: %s" % ", ".join(missing))
        self.arrays = arrays
        self.npz_sha256 = npz_sha256
        self.mean = tuple(_f32(v) for v in _require_vector(arrays, "feat_mean"))
        self.std = tuple(_f32(v) for v in _require_vector(arrays, "feat_std"))
        self.lo = tuple(_f32(v) for v in _require_vector(arrays, "feat_winsor_lo"))
        self.hi = tuple(_f32(v) for v in _require_vector(arrays, "feat_winsor_hi"))
        self.in_dim = len(self.mean)
        if self.in_dim < 1 or any(len(values) != self.in_dim for values in (self.std, self.lo, self.hi)):
            raise ValueError("inconsistent scaler dimensions")
        if not all(_is_finite(values) for values in (self.mean, self.std, self.lo, self.hi)):
            raise ValueError("scaler contains NaN or Inf")
        if any(value <= 0.0 for value in self.std) or any(self.lo[i] > self.hi[i] for i in range(self.in_dim)):
            raise ValueError("invalid scaler bounds")
        w1 = arrays["w1"]
        if len(w1.shape) != 2 or w1.shape[0] != self.in_dim:
            raise ValueError("w1 input dimension mismatch")
        self.h1_dim = w1.shape[1]
        self.w1 = tuple(_f32(v) for v in w1.values)
        self.b1 = tuple(_f32(v) for v in _require_vector(arrays, "b1"))
        w2 = arrays["w2"]
        if len(w2.shape) != 2 or w2.shape[0] != self.h1_dim:
            raise ValueError("w2 input dimension mismatch")
        self.h2_dim = w2.shape[1]
        self.w2 = tuple(_f32(v) for v in w2.values)
        self.b2 = tuple(_f32(v) for v in _require_vector(arrays, "b2"))
        w3 = arrays["w3"]
        if len(w3.shape) != 2 or w3.shape[0] != self.h2_dim:
            raise ValueError("w3 input dimension mismatch")
        self.out_dim = w3.shape[1]
        if self.out_dim != 3:
            raise ValueError("V15 classifier must have exactly three outputs")
        self.w3 = tuple(_f32(v) for v in w3.values)
        self.b3 = tuple(_f32(v) for v in _require_vector(arrays, "b3"))
        if len(self.b1) != self.h1_dim or len(self.b2) != self.h2_dim or len(self.b3) != 3:
            raise ValueError("bias dimension mismatch")
        if len(self.w1) != self.in_dim * self.h1_dim or len(self.w2) != self.h1_dim * self.h2_dim or len(self.w3) != self.h2_dim * 3:
            raise ValueError("weight payload dimension mismatch")
        if not all(_is_finite(values) for values in (self.w1, self.b1, self.w2, self.b2, self.w3, self.b3)):
            raise ValueError("model weights contain NaN or Inf")
        self.feature_names = _decode_feature_names(arrays["feature_names_utf8_f32"])
        if len(self.feature_names) != self.in_dim:
            raise ValueError("feature name count does not match model input dimension")
        version = _require_vector(arrays, "schema_version")
        if len(version) != 1 or abs(version[0] - 15.0) > 1.0e-6:
            raise ValueError("unsupported V15 schema version")
        self.schema_version = 15

    @classmethod
    def from_npz(cls, npz_path: Path, manifest_path: Optional[Path] = None,
                 verify_sha256: bool = True) -> "MicroflowModel":
        npz_path = Path(npz_path)
        digest = sha256_file(npz_path)
        model = cls(load_npz_arrays(npz_path, manifest_path, verify_sha256), digest)
        if manifest_path is not None and Path(manifest_path).is_file():
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            if int(manifest.get("feature_dim", model.in_dim)) != model.in_dim:
                raise ValueError("manifest feature_dim mismatch")
            names = tuple(str(value) for value in manifest.get("feature_names", []))
            if names and names != model.feature_names:
                raise ValueError("manifest feature_names mismatch")
        return model

    def preprocess_one(self, raw_features: Sequence[float]) -> List[float]:
        if len(raw_features) != self.in_dim:
            raise ValueError("expected %d raw features, got %d" % (self.in_dim, len(raw_features)))
        scaled: List[float] = []
        for i, raw in enumerate(raw_features):
            value = _f32(raw)
            if not math.isfinite(value):
                raise ValueError("raw feature %d is NaN or Inf" % i)
            value = min(self.hi[i], max(self.lo[i], value))
            scaled.append(_f32(_f32(value - self.mean[i]) / self.std[i]))
        return scaled

    @staticmethod
    def _softmax(logits: Sequence[float]) -> List[float]:
        peak = max(float(value) for value in logits)
        exps = [math.exp(max(-40.0, min(40.0, float(value) - peak))) for value in logits]
        total = max(sum(exps), _EPS)
        return [_f32(value / total) for value in exps]

    def infer_one(self, raw_features: Sequence[float]) -> List[float]:
        x = self.preprocess_one(raw_features)
        z1 = [_f32(value) for value in self.b1]
        for i in range(self.in_dim):
            for j in range(self.h1_dim):
                z1[j] = _f32(z1[j] + _f32(x[i] * self.w1[i * self.h1_dim + j]))
        h1 = [_f32(max(0.0, value)) for value in z1]
        z2 = [_f32(value) for value in self.b2]
        for i in range(self.h1_dim):
            for j in range(self.h2_dim):
                z2[j] = _f32(z2[j] + _f32(h1[i] * self.w2[i * self.h2_dim + j]))
        h2 = [_f32(max(0.0, value)) for value in z2]
        logits = [_f32(value) for value in self.b3]
        for i in range(self.h2_dim):
            for k in range(3):
                logits[k] = _f32(logits[k] + _f32(h2[i] * self.w3[i * 3 + k]))
        return self._softmax(logits)

    def infer_batch(self, raw_matrix: Sequence[Sequence[float]]) -> List[List[float]]:
        return [self.infer_one(row) for row in raw_matrix]


def _read_feature_payload(path: Path) -> List[List[float]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("features", payload.get("raw_features"))
    if not isinstance(payload, list):
        raise ValueError("features JSON must be a list or an object containing features")
    if not payload:
        return []
    if isinstance(payload[0], (int, float)):
        return [[float(value) for value in payload]]
    return [[float(value) for value in row] for row in payload]


def _self_test(model: MicroflowModel, manifest_path: Optional[Path]) -> Dict[str, Any]:
    if manifest_path is None or not manifest_path.is_file():
        raise ValueError("--self-test requires a manifest containing golden_input_output")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    golden = manifest.get("golden_input_output")
    if not isinstance(golden, dict):
        raise ValueError("manifest has no golden_input_output")
    raw = [float(value) for value in golden["raw_features"]]
    expected_scaled = [float(value) for value in golden["scaled_features"]]
    expected_output = [float(value) for value in golden["softmax_output"]]
    scaled = model.preprocess_one(raw)
    output = model.infer_one(raw)
    scaled_errors = [abs(a - b) for a, b in zip(scaled, expected_scaled)]
    output_errors = [abs(a - b) for a, b in zip(output, expected_output)]
    scaled_max = max(scaled_errors) if scaled_errors else 0.0
    output_max = max(output_errors) if output_errors else 0.0
    if scaled_max >= 1.0e-5 or output_max >= 1.0e-5:
        raise AssertionError("golden self-test error exceeds 1e-5")
    return {
        "self_test": True,
        "sample_count": 1,
        "scaled_max_abs_err": scaled_max,
        "probability_max_abs_err": output_max,
        "probabilities": [output],
        "threshold": 1.0e-5,
        "exit_code": 0,
    }


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="V15 pure-stdlib microflow inference")
    parser.add_argument("--npz", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--features-json", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--skip-sha256", action="store_true")
    args = parser.parse_args(argv)
    manifest = args.manifest
    if manifest is None:
        candidate = args.npz.with_name("manifest.json")
        manifest = candidate if candidate.is_file() else None
    model = MicroflowModel.from_npz(args.npz, manifest, verify_sha256=not args.skip_sha256)
    if args.self_test:
        result = _self_test(model, manifest)
    else:
        if args.features_json is None:
            parser.error("either --features-json or --self-test is required")
        rows = _read_feature_payload(args.features_json)
        result = {
            "self_test": False,
            "schema_version": model.schema_version,
            "npz_sha256": model.npz_sha256,
            "feature_dim": model.in_dim,
            "feature_names": list(model.feature_names),
            "sample_count": len(rows),
            "probabilities": model.infer_batch(rows),
            "exit_code": 0,
        }
    result.update({
        "schema_version": model.schema_version,
        "npz_sha256": model.npz_sha256,
        "feature_dim": model.in_dim,
        "feature_names": list(model.feature_names),
    })
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_json is not None:
        args.output_json.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(_cli())
    except Exception as exc:
        print("V15_STDLIB_ERROR: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        raise SystemExit(1)
