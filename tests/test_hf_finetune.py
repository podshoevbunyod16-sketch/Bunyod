"""HF fine-tuning with synthetic local weights/data; no HF network requests."""
from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path
import pytest

from modelforge.core.runtime import ModelForgeCore
from modelforge.integrations.huggingface.training import finetune, HFFinetuneError

HAVE_HF = all(importlib.util.find_spec(p) is not None for p in ('torch', 'transformers', 'safetensors', 'tokenizers'))


def test_confirmation_is_required_without_accessing_model(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        with pytest.raises(HFFinetuneError, match='license'):
            finetune(core, 'not-found', 'not-found', license_confirmed=False, max_seconds=30)
    finally:
        core.shutdown()


def test_missing_backend_is_explained(tmp_path, monkeypatch):
    core = ModelForgeCore(home_dir=tmp_path)
    monkeypatch.setattr('modelforge.integrations.huggingface.training.importlib.util.find_spec', lambda _: None)
    try:
        with pytest.raises(HFFinetuneError, match='install'):
            finetune(core, 'not-found', 'not-found', license_confirmed=True, max_seconds=30)
    finally:
        core.shutdown()


@pytest.mark.skipif(not HAVE_HF, reason='optional HF training dependencies are not installed')
def test_actual_local_hf_finetuning_changes_weights_and_preserves_source_and_splits(tmp_path):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        model_dir = tmp_path / 'hf_downloads' / 'synthetic-fixture'
        model_dir.mkdir(parents=True)
        vocab = {'[UNK]':0, '[PAD]':1, '[EOS]':2, 'alpha':3, 'beta':4, 'gamma':5, 'delta':6}
        tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]')
        tok.save_pretrained(model_dir)
        torch.manual_seed(42)
        GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=16, n_ctx=16, n_embd=16, n_layer=1, n_head=2)).save_pretrained(model_dir, safe_serialization=True)
        original = hashlib.sha256((model_dir / 'model.safetensors').read_bytes()).hexdigest()
        project = core.projects.create_project('hf-finetune-test')
        ds = core.datasets.ingest_dataset(project_id=project.id, name='synthetic', fmt='txt', license_name='synthetic',
                                          raw_content='alpha beta gamma\nbeta gamma delta\ngamma delta alpha\ndelta alpha beta\nalpha gamma beta\ngamma beta delta')
        split_file = Path(ds['stored_path']).parent / 'splits.json'
        before = split_file.read_bytes()
        result = finetune(core, 'synthetic-fixture', ds['id'], license_confirmed=True, max_seconds=60, context_length=8)
        assert result['status'] == 'completed', result
        assert result['weights_changed'] is True and result['steps'] > 0
        assert result['trust_remote_code'] is False
        assert (Path(result['output_path']) / 'model.safetensors').exists()
        assert hashlib.sha256((model_dir / 'model.safetensors').read_bytes()).hexdigest() == original
        assert split_file.read_bytes() == before
        assert result['split_sha256'] == hashlib.sha256(before).hexdigest()
        timeout = finetune(core, 'synthetic-fixture', ds['id'], license_confirmed=True, max_seconds=0.001, context_length=8)
        assert timeout['status'] == 'stopped' and 'time budget' in timeout['reason']
        assert not (Path(timeout['run_path']) / 'model').exists()
        assert split_file.read_bytes() == before
    finally:
        core.shutdown()


def test_api_rejects_cross_origin_and_unconfirmed_training(tmp_path):
    from fastapi.testclient import TestClient
    from modelforge.backend.api import create_app
    core = ModelForgeCore(home_dir=tmp_path)
    payload = {'download_name':'missing', 'dataset_id':'missing', 'license_confirmed':False, 'max_seconds':30}
    try:
        with TestClient(create_app(core=core)) as client:
            response = client.post('/api/v1/hf/finetune', json=payload)
            assert response.status_code == 400 and 'license' in response.json()['detail']
            payload['license_confirmed'] = True
            response = client.post('/api/v1/hf/finetune', json=payload, headers={'Origin':'https://evil.example'})
            assert response.status_code == 403
    finally:
        core.shutdown()
