"""Coarse HF memory estimates, not runtime compatibility checks or benchmarks."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any


class CapabilitiesRequired(ValueError):
    pass


def load_capabilities(home: Path) -> dict[str, Any]:
    try:
        report = json.loads((home / 'capabilities.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        raise CapabilitiesRequired('Run `modelforge doctor --capabilities` first; saved report not found or invalid') from None
    return validate_capabilities(report)


def validate_capabilities(report):
    try:
        budget = report['memory_budget']['bytes']
        reference = report['benchmark']['reference_step']
        peak = reference['peak_rss_bytes']
        valid = (report['status'] == 'completed' and reference['status'] == 'ok'
                 and reference['weights_changed'] is True and type(budget) is int and budget > 0
                 and type(peak) is int and peak > 0)
    except (TypeError, KeyError):
        valid = False
    if not valid:
        raise CapabilitiesRequired('A completed doctor --capabilities report with a measured reference step and memory budget is required')
    return report


def assess_models(models: list[dict], report: dict) -> dict:
    validate_capabilities(report)
    budget = report['memory_budget']['bytes']
    reference_rss = report['benchmark']['reference_step']['peak_rss_bytes']
    recommendations, hidden = [], []
    for model in models:
        params = model.get('parameters')
        reason = None
        inference_estimate = finetune_estimate = None
        if type(params) is not int or params <= 0:
            fits = None
            reason = 'unknown parameter count; memory estimate unavailable'
        else:
            # FP32 weights plus measured reference process RSS; an approximation only.
            inference_estimate = 4 * params + reference_rss
            finetune_estimate = 16 * params + reference_rss
            fits = inference_estimate <= budget
            if not fits:
                reason = 'estimated inference memory exceeds measured available-memory budget'
        item = {'model': model, 'fits_inference': fits, 'fits_finetune': None,
                'inference_memory_estimate_bytes': inference_estimate,
                'finetune_memory_estimate_bytes': finetune_estimate,
                'finetune_estimate_fits_memory': finetune_estimate <= budget if finetune_estimate is not None else None,
                'memory_budget_bytes': budget,
                'estimate_note': 'ESTIMATE only: FP32 parameter bytes + measured RSS of an unrelated reference step. Does not include model-specific activations, tokenizer, KV cache or loader overhead; no HF inference was executed.',
                'finetune_status': 'EXPERIMENTAL: offline CPU fine-tuning supports a subset of locally downloaded single-file or sharded safetensors causal LMs; actual compatibility is unverified',
                'inference_status': 'NOT IMPLEMENTED: ModelForge cannot load or run these HF weights',
                'reason': reason}
        (recommendations if fits is True else hidden).append(item)
    return {'recommendations': recommendations, 'hidden': hidden, 'hidden_count': len(hidden),
            'warning': 'Memory-only estimates, not proof of runtime compatibility. Report is a snapshot and may be stale or from another device.'}
