"""ModelForge-only per-tensor INT8 storage; loading restores FP32 NumPy weights.

This is not GGUF, a generic HF quantizer, or an integer inference runtime.
Only load files from trusted sources: model specs can allocate significant memory.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

from modelforge.architectures.models import build_model_from_spec
from modelforge.training.checkpoints import load_checkpoint, weights_sha256

FORMAT = 'modelforge-int8-symmetric-v1'


def _digest(tensors: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(tensors):
        arr = np.asarray(tensors[name])
        header = json.dumps([name, list(arr.shape), arr.dtype.str], ensure_ascii=True, separators=(',', ':')).encode()
        h.update(len(header).to_bytes(8, 'little'))
        h.update(header)
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def export_int8(checkpoint_path: str | Path, output_file: Path, *, model_id: str = "") -> Dict[str, Any]:
    """Quantize an existing verified ModelForge checkpoint, preserving its source."""
    try:
        from safetensors.numpy import save_file
    except ImportError as exc:
        raise RuntimeError('Install safetensors to use ModelForge INT8 export') from exc
    checkpoint_dir = Path(checkpoint_path).resolve()
    if checkpoint_dir.is_file():
        checkpoint_dir = checkpoint_dir.parent
    output_file = Path(output_file).resolve()
    if output_file.parent == checkpoint_dir or checkpoint_dir in output_file.parents:
        raise ValueError('INT8 output cannot overwrite the source checkpoint')
    loaded = load_checkpoint(checkpoint_dir)
    weights = loaded['weights']
    quantized, scales = {}, {}
    total, sum_sq, maximum, fp_bytes, int_bytes = 0, 0.0, 0.0, 0, 0
    for name, arr in weights.items():
        if not np.isfinite(arr).all():
            raise ValueError('Cannot quantize non-finite weights')
        maximum_abs = float(np.max(np.abs(arr.astype(np.float64)))) if arr.size else 0.0
        scale = maximum_abs / 127.0 if maximum_abs else 1.0
        q = np.clip(np.rint(arr.astype(np.float64) / scale), -127, 127).astype(np.int8)
        q = np.array(q, dtype=np.int8, copy=True, order='C')
        restored = (q.astype(np.float64) * scale).astype(np.float32)
        error = arr.astype(np.float64) - restored.astype(np.float64)
        if error.size:
            maximum = max(maximum, float(np.max(np.abs(error))))
            sum_sq += float(np.sum(error * error))
        total += arr.size
        fp_bytes += arr.nbytes
        int_bytes += q.nbytes
        quantized[name], scales[name] = q, scale
    if not quantized or not total:
        raise ValueError('Checkpoint has no weights')
    tokenizer_path = Path(loaded['tokenizer_path']) if loaded['tokenizer_path'] else None
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() if tokenizer_path else ''
    metadata = {
        'format': FORMAT,
        'source_model_id': model_id, 'tokenizer_sha256': tokenizer_hash,
        'spec': json.dumps(loaded['manifest']['spec'], ensure_ascii=False, separators=(',', ':')),
        'scales': json.dumps(scales, sort_keys=True, separators=(',', ':'), allow_nan=False),
        'quantized_sha256': _digest(quantized),
        'source_weights_sha256': weights_sha256(weights),
        'source_checksum_verified': 'true' if loaded['manifest'].get('weights_sha256') else 'false',
        'source_checkpoint_step': str(loaded['manifest'].get('step', '')),
    }
    metadata['manifest_sha256'] = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix='.int8-', suffix='.safetensors', dir=output_file.parent)
    os.close(fd)
    try:
        save_file(quantized, temp_name, metadata=metadata)
        os.replace(temp_name, output_file)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    with output_file.open('rb') as f:
        file_sha = hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _file_sha(f)
    return {
        'format': FORMAT, 'path': str(output_file), 'sha256': file_sha,
        'source_weights_sha256': metadata['source_weights_sha256'], 'quantized_sha256': metadata['quantized_sha256'],
        'tensor_count': len(quantized), 'parameter_count': int(total),
        'float32_tensor_bytes': fp_bytes, 'int8_tensor_bytes': int_bytes,
        'file_size_bytes': output_file.stat().st_size,
        'max_absolute_weight_error': maximum, 'weight_rmse': math.sqrt(sum_sq / total),
        'runtime': 'dequantize to float32 before NumPy inference; no INT8 acceleration',
    }


def _file_sha(file) -> str:
    h = hashlib.sha256()
    for block in iter(lambda: file.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


def load_int8(path: str | Path) -> Dict[str, Any]:
    """Verify our format and restore FP32 weights into a ModelForge NumPy model."""
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError('Install safetensors to load ModelForge INT8') from exc
    with safe_open(str(path), framework='np') as f:
        meta = f.metadata() or {}
        if meta.get('format') != FORMAT:
            raise ValueError('Unsupported quantized format')
        expected_manifest = meta.get('manifest_sha256', '')
        fields = {k: v for k, v in meta.items() if k != 'manifest_sha256'}
        actual_manifest = hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
        if actual_manifest != expected_manifest:
            raise ValueError('Quantized manifest integrity check failed')
        try:
            scales = json.loads(meta['scales'])
            spec = json.loads(meta['spec'])
        except (KeyError, json.JSONDecodeError) as exc:
            raise ValueError('Invalid quantized metadata') from exc
        names = f.keys()
        if not isinstance(scales, dict) or set(scales) != set(names):
            raise ValueError('Invalid INT8 scale table')
        q = {name: f.get_tensor(name) for name in names}
    if not q or any(arr.dtype != np.int8 for arr in q.values()) or _digest(q) != meta.get('quantized_sha256'):
        raise ValueError('Quantized tensor integrity check failed')
    weights = {}
    for name, arr in q.items():
        scale = scales[name]
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid INT8 scale')
        weights[name] = (arr.astype(np.float64) * scale).astype(np.float32)
        if not np.isfinite(weights[name]).all():
            raise ValueError('Invalid dequantized weights')
    model = build_model_from_spec(spec, seed=int(spec.get('seed', 42)))
    model.load_weights_dict(weights, strict=True)
    return {'model': model, 'weights': weights, 'spec': spec, 'metadata': meta}
