"""Offline synthetic Llama/Qwen2 PEFT round trips, not real HF downloads."""
import hashlib
import importlib.util
from pathlib import Path
import pytest

from modelforge.core.runtime import ModelForgeCore
from modelforge.integrations.huggingface.training import finetune

HAVE = all(importlib.util.find_spec(p) is not None for p in ('torch', 'transformers', 'safetensors', 'tokenizers', 'peft', 'accelerate'))


@pytest.mark.skipif(not HAVE, reason='optional HF LoRA dependencies missing')
@pytest.mark.parametrize('architecture,sharded', [('llama', False), ('qwen2', False), ('qwen2', True)])
def test_synthetic_architecture_lora_roundtrip(tmp_path, architecture, sharded):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast, AutoModelForCausalLM
    from peft import PeftModel
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        model_dir = tmp_path / 'hf_downloads' / ('synthetic-' + architecture)
        model_dir.mkdir(parents=True)
        vocab = {'[UNK]':0, '[PAD]':1, '[EOS]':2, 'alpha':3, 'beta':4, 'gamma':5, 'delta':6}
        tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]').save_pretrained(model_dir)
        torch.manual_seed(42)
        kwargs = dict(vocab_size=7, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=16)
        model = LlamaForCausalLM(LlamaConfig(**kwargs)) if architecture == 'llama' else Qwen2ForCausalLM(Qwen2Config(**kwargs))
        model.save_pretrained(model_dir, safe_serialization=True, max_shard_size='2KB' if sharded else '5GB')
        weight_paths = sorted(model_dir.glob('*.safetensors'))
        if sharded:
            assert len(weight_paths) > 1 and (model_dir / 'model.safetensors.index.json').exists()
        source_sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in weight_paths}
        project = core.projects.create_project('synthetic lora')
        if sharded:
            from test_pdf_dataset import pdf_bytes
            raw = pdf_bytes(['alpha beta gamma alpha beta gamma alpha beta gamma alpha',
                             'beta gamma delta beta gamma delta beta gamma delta beta',
                             'gamma delta alpha gamma delta alpha gamma delta alpha gamma',
                             'delta alpha beta delta alpha beta delta alpha beta delta',
                             'alpha gamma beta alpha gamma beta alpha gamma beta alpha',
                             'gamma beta delta gamma beta delta gamma beta delta gamma'])
            ds = core.datasets.ingest_dataset(project.id, 'synthetic PDF', raw, fmt='pdf', license_name='synthetic', seed=42)
            assert ds['format'] == 'pdf'
        else:
            ds = core.datasets.ingest_dataset(project.id, 'synthetic', 'alpha beta gamma\nbeta gamma delta\ngamma delta alpha\ndelta alpha beta\nalpha gamma beta\ngamma beta delta', seed=42)
        split = Path(ds['stored_path']).parent / 'splits.json'
        before_split = split.read_bytes()
        if sharded:
            from fastapi.testclient import TestClient
            from modelforge.backend.api import create_app
            with TestClient(create_app(core=core)) as client:
                response = client.post('/api/v1/hf/finetune/jobs', json={
                    'download_name':model_dir.name, 'dataset_id':ds['id'], 'license_confirmed':True,
                    'max_seconds':60, 'context_length':8, 'learning_rate':.01,
                    'method':'lora', 'lora_rank':4, 'seed':42})
                assert response.status_code == 200, response.text
                task = core.tasks.wait_for(response.json()['id'], timeout=80)
                assert task.status == 'completed', task.to_dict()
                out = task.result
        else:
            out = finetune(core, model_dir.name, ds['id'], license_confirmed=True, max_seconds=60, context_length=8,
                           learning_rate=.01, method='lora', lora_rank=4, seed=42)
        assert out['status'] == 'completed', out
        assert out['model_type'] == architecture and out['weights_changed'] and out['steps'] > 0
        if sharded:
            assert out['steps'] > len(core.datasets.load_splits(ds['id'])['train'])
            assert out['effective_context_length'] == 8
        assert 0 < out['trainable_parameters'] < out['total_parameters']
        assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in weight_paths} == source_sha
        assert out['model_files_sha256'] == source_sha
        assert bool(out['weight_index_sha256']) == sharded
        assert split.read_bytes() == before_split
        def base():
            return AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()
        plain = base()
        adapted = PeftModel.from_pretrained(base(), out['output_path'], local_files_only=True).eval()
        reloaded = PeftModel.from_pretrained(base(), out['output_path'], local_files_only=True).eval()
        with torch.no_grad():
            ids = torch.tensor([[3,4,5]])
            orig = plain(ids).logits
            changed = adapted(ids).logits
            repeat = reloaded(ids).logits
        assert not torch.allclose(orig, changed, rtol=1e-7, atol=1e-7)
        assert torch.equal(changed, repeat)
    finally:
        core.shutdown()


def test_shard_index_rejects_traversal_and_missing_files(tmp_path, monkeypatch):
    import json
    import modelforge.integrations.huggingface.training as hf
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        directory = tmp_path / 'hf_downloads' / 'unsafe'
        directory.mkdir(parents=True)
        (directory / 'config.json').write_text('{}')
        (directory / 'tokenizer.json').write_text('{}')
        index = directory / 'model.safetensors.index.json'
        monkeypatch.setattr(hf.importlib.util, 'find_spec', lambda name: object())
        for name in ('../outside.safetensors', 'C:\\outside.safetensors', '/absolute.safetensors'):
            index.write_text(json.dumps({'weight_map': {'param': name}}))
            with pytest.raises(hf.HFFinetuneError, match='unsafe safetensors shard index'):
                hf.finetune(core, 'unsafe', 'unused', license_confirmed=True, max_seconds=10)
        index.write_text(json.dumps({'weight_map': {'param': 'missing.safetensors'}}))
        with pytest.raises(hf.HFFinetuneError, match='Missing or unsafe'):
            hf.finetune(core, 'unsafe', 'unused', license_confirmed=True, max_seconds=10)
    finally:
        core.shutdown()
