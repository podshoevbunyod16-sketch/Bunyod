"""On-demand measured local model suggestions; does not execute external code."""
from __future__ import annotations

from typing import Any

from modelforge.platforms.capabilities import ProbeConfig, measure_capabilities
from modelforge.model_builder.builder import ModelSpec


def measured_candidates(report: dict) -> list[dict]:
    if report.get('status') != 'completed':
        raise ValueError('Device probe did not complete: ' + str(report.get('reason', 'no candidate passed')))
    reference = report.get('benchmark', {}).get('reference_step', {})
    rows = []
    if reference.get('status') == 'ok' and reference.get('weights_changed') is True:
        rows.append(reference)
    rows.extend(c for c in report.get('candidates', []) if c.get('status') == 'passed' and c.get('weights_changed') is True)
    rows = [r for r in rows if isinstance(r.get('parameters'), int) and isinstance(r.get('spec'), dict)]
    if not rows:
        raise ValueError('No isolated training step passed on this device')
    return rows


def probe_for_model(home, platform, *, vocab_size=256, loop_passes=1, target_weight_mb=None):
    defaults = ProbeConfig()
    # Limit experiments to the requested weight target, not a device-dependent hard limit.
    candidates = defaults.candidates
    if target_weight_mb is not None:
        candidates = tuple(n for n in candidates if n * 4 <= target_weight_mb * 1024**2)
        if not candidates:
            candidates = (defaults.candidates[0],)
    config = ProbeConfig(vocab_size=max(32, vocab_size), loop_passes=loop_passes, candidates=candidates)
    return measure_capabilities(config, path=home, low_memory_mode=platform.low_memory_mode)


def select_measured_model(report: dict, target_weight_mb: float, vocab_size: int, loop_passes: int, platform) -> dict[str, Any]:
    rows = measured_candidates(report)
    eligible = []
    for row in rows:
        spec = row['spec']
        if spec.get('architecture') != 'tiny_transformer' or spec.get('loop_passes', 1) != loop_passes:
            continue
        width = spec['d_model']
        # The builder replaces probe vocabulary with the tokenizer's actual vocabulary.
        params = 20*width*width + (2*vocab_size + 13)*width
        size = params * 4 / 1024**2
        if size <= target_weight_mb and (not platform.low_memory_mode or params <= platform.recommended_max_params):
            eligible.append((params, size, row))
    if not eligible:
        raise ValueError('No measured candidate satisfies the requested weight and existing low-memory safeguards')
    params, size, row = max(eligible, key=lambda v: v[0])
    raw = row['spec']
    model_spec = ModelSpec(name='Моя модель', architecture='tiny_transformer', d_model=raw['d_model'],
                           n_heads=raw['n_heads'], n_layers=raw['n_layers'], vocab_size=max(32, vocab_size),
                           context_length=raw['context_length'], batch_size=row['batch_size'], tokenizer_type='char',
                           loop_passes=loop_passes, dropout=0.0, norm_type=raw['norm_type'],
                           positional_encoding=raw['positional_encoding'])
    return {'spec': model_spec, 'estimated_weight_mb': round(size, 4),
            'estimated_peak_ram_mb': round(row['peak_rss_bytes'] / 1024**2, 2),
            'target_weight_mb': target_weight_mb, 'target_met': True,
            'measurement': {'probe_parameters': row['parameters'], 'step_seconds': row['step_seconds'],
                            'peak_rss_bytes': row['peak_rss_bytes'], 'weights_changed': row['weights_changed'],
                            'note': 'Measured on synthetic tokens; tokenizer vocabulary may differ. Not a full training run.'}}


def recommendations(core, purpose='model', hf_query=None):
    if purpose not in ('model', 'agent'):
        raise ValueError('purpose must be model or agent')
    report = probe_for_model(core.home_dir, core.platform_info)
    rows = measured_candidates(report)
    native = [{'parameters': r['parameters'], 'spec': r['spec'], 'step_seconds': r['step_seconds'],
               'peak_rss_bytes': r['peak_rss_bytes'], 'weights_changed': r['weights_changed'],
               'finetune_status': 'ModelForge checkpoints support fine-tuning',
               'agent_status': 'NOT IMPLEMENTED: agent model_ref is not used by agent execution'} for r in rows]
    result: dict[str, Any] = {'purpose': purpose, 'device': report['device'], 'probe_status': report['status'],
                              'native_candidates': native, 'external_catalog': None,
                              'note': 'One synthetic step per candidate, not full training or measured inference. No model downloaded.'}
    if hf_query is not None:
        from modelforge.integrations.huggingface import HuggingFaceError
        from modelforge.registry.fit import assess_models
        try:
            result['external_catalog'] = assess_models(core.huggingface.search(hf_query), report)
        except HuggingFaceError as exc:
            result['external_catalog'] = {'status': 'unavailable', 'reason': core.secrets.redact(str(exc))}
    return result
