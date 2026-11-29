"""Real local CPU PEFT integration using only synthetic GPT-2 and data."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from modelforge.core.runtime import ModelForgeCore
from modelforge.integrations.huggingface.training import finetune, HFFinetuneError

HAVE_LORA = all(importlib.util.find_spec(p) is not None for p in
                ('torch', 'transformers', 'safetensors', 'tokenizers', 'peft', 'accelerate'))


def test_lora_missing_dependencies_and_bad_configuration(tmp_path, monkeypatch):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        # Provide backend probes even on minimal CI without torch.
        monkeypatch.setattr('modelforge.integrations.huggingface.training.importlib.util.find_spec',
                            lambda name: None if name == 'peft' else object())
        with pytest.raises(HFFinetuneError, match='LoRA dependencies'):
            finetune(core, 'x', 'x', license_confirmed=True, max_seconds=1, method='lora')
        with pytest.raises(ValueError, match='Supported training methods'):
            finetune(core, 'x', 'x', license_confirmed=True, max_seconds=1, method='qlora')
    finally:
        core.shutdown()


@pytest.mark.skipif(not HAVE_LORA, reason='optional LoRA dependencies not installed')
def test_lora_real_training_saves_and_reloads_adapter(tmp_path):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, AutoModelForCausalLM
    from peft import PeftModel
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        source = tmp_path / 'hf_downloads' / 'synthetic-gpt2'
        source.mkdir(parents=True)
        words = {'[UNK]':0, '[PAD]':1, '[EOS]':2, 'alpha':3, 'beta':4, 'gamma':5, 'delta':6}
        tok = Tokenizer(WordLevel(vocab=words, unk_token='[UNK]'))
        tok.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tok, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]').save_pretrained(source)
        torch.manual_seed(42)
        GPT2LMHeadModel(GPT2Config(vocab_size=len(words), n_positions=16, n_ctx=16, n_embd=16, n_layer=1, n_head=2)).save_pretrained(source, safe_serialization=True)
        source_hash = hashlib.sha256((source / 'model.safetensors').read_bytes()).hexdigest()
        project = core.projects.create_project('synthetic-lora')
        data = core.datasets.ingest_dataset(project.id, 'synthetic', 'alpha beta gamma\nbeta gamma delta\ngamma delta alpha\ndelta alpha beta\nalpha gamma beta\ngamma beta delta', license_name='synthetic', seed=42)
        split = Path(data['stored_path']).parent / 'splits.json'
        split_before = split.read_bytes()
        result = finetune(core, 'synthetic-gpt2', data['id'], license_confirmed=True, max_seconds=60,
                          context_length=8, learning_rate=0.01, seed=42, method='lora', lora_rank=4)
        assert result['status'] == 'completed', result
        assert result['method'] == 'lora' and result['steps'] > 0 and result['weights_changed']
        assert 0 < result['trainable_parameters'] < result['total_parameters']
        assert result['tracked_weights_sha256_before'] != result['tracked_weights_sha256_after']
        adapter = Path(result['output_path'])
        assert (adapter / 'adapter_model.safetensors').exists()
        assert not (adapter / 'model.safetensors').exists()
        assert json.loads((adapter / 'adapter_config.json').read_text())['r'] == 4
        assert hashlib.sha256((source / 'model.safetensors').read_bytes()).hexdigest() == source_hash
        assert split.read_bytes() == split_before
        def base():
            return AutoModelForCausalLM.from_pretrained(source, local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()
        raw = base()
        loaded = PeftModel.from_pretrained(base(), adapter, local_files_only=True).eval()
        loaded_again = PeftModel.from_pretrained(base(), adapter, local_files_only=True).eval()
        inputs = torch.tensor([[3, 4, 5]])
        with torch.no_grad():
            original = raw(inputs).logits
            adapted = loaded(inputs).logits
            reloaded = loaded_again(inputs).logits
        assert not torch.allclose(original, adapted, atol=1e-7, rtol=1e-7)
        assert torch.equal(adapted, reloaded)
    finally:
        core.shutdown()


def test_hf_rejects_split_changed_after_verification(tmp_path, monkeypatch):
    """Simulate a local concurrent modification without executing a worker."""
    import numpy as np
    from safetensors.numpy import save_file
    import modelforge.integrations.huggingface.training as hf
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        source = tmp_path / 'hf_downloads' / 'fixture'
        source.mkdir(parents=True)
        save_file({'synthetic': np.ones((2, 2), dtype=np.float32)}, str(source / 'model.safetensors'))
        (source / 'config.json').write_text('{}')
        (source / 'tokenizer.json').write_text('{}')
        project = core.projects.create_project('snapshot race')
        ds = core.datasets.ingest_dataset(project.id, 'synthetic', 'one\ntwo\nthree\nfour', seed=42)
        split_path = Path(ds['stored_path']).parent / 'splits.json'
        orig_load = core.datasets.load_splits
        def mutate_after_load(dataset_id):
            splits = orig_load(dataset_id)
            changed = dict(splits)
            changed['test'] = ['changed test record']
            split_path.write_text(json.dumps(changed))
            return splits
        monkeypatch.setattr(core.datasets, 'load_splits', mutate_after_load)
        monkeypatch.setattr(hf.importlib.util, 'find_spec', lambda name: object())
        monkeypatch.setattr(hf, 'device_info', lambda home: {'memory': {'available_for_budget_bytes': 1000000}})
        with pytest.raises(HFFinetuneError, match='split changed'):
            finetune(core, 'fixture', ds['id'], license_confirmed=True, max_seconds=10)
        assert not (tmp_path / 'hf_runs').exists()
    finally:
        core.shutdown()


def test_lora_api_validates_options(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from modelforge.backend.api import create_app
    import modelforge.integrations.huggingface.training as hf
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        calls = []
        def fake(core, **kwargs):
            calls.append(kwargs)
            return {'status': 'mock only'}
        monkeypatch.setattr(hf, 'finetune', fake)
        with TestClient(create_app(core=core)) as client:
            data = {'download_name': 'synthetic', 'dataset_id': 'synthetic', 'license_confirmed': True,
                    'max_seconds': 5, 'method': 'lora', 'lora_rank': 4}
            assert client.post('/api/v1/hf/finetune', json=data).status_code == 200
            assert calls[0]['method'] == 'lora' and calls[0]['lora_rank'] == 4
            data['method'] = 'qlora'
            assert client.post('/api/v1/hf/finetune', json=data).status_code == 422
            data['method'] = 'lora'
            data['lora_rank'] = True
            assert client.post('/api/v1/hf/finetune', json=data).status_code == 422
    finally:
        core.shutdown()


def test_lora_cli_passes_options_and_reports_worker_failure(tmp_path, monkeypatch, capsys):
    from modelforge.cli.main import main
    import modelforge.integrations.huggingface.training as hf
    calls = []
    def fake(core, *args, **kwargs):
        calls.append(kwargs)
        return {'status': 'stopped', 'reason': 'synthetic failure'}
    monkeypatch.setattr(hf, 'finetune', fake)
    result = main(['--home', str(tmp_path), 'hf', 'finetune', 'synthetic', '--dataset', 'test',
                   '--confirm-license', '--max-seconds', '5', '--method', 'lora', '--lora-rank', '8'])
    assert result == 1
    assert calls[0]['method'] == 'lora' and calls[0]['lora_rank'] == 8
    assert 'synthetic failure' in capsys.readouterr().out
