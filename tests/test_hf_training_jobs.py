"""Job adapter tests use fake worker outcomes, never claim fake training occurred."""
import threading
import time
from fastapi.testclient import TestClient
from modelforge.backend.api import create_app
from modelforge.core.runtime import ModelForgeCore


def test_failed_worker_does_not_become_completed(tmp_path, monkeypatch):
    import modelforge.integrations.huggingface.training as hf
    core = ModelForgeCore(home_dir=tmp_path)
    monkeypatch.setattr(hf, 'finetune', lambda *a, **kw: {'status':'stopped', 'reason':'synthetic failure', 'run_path':'mock-only'})
    try:
        project = core.projects.create_project('job')
        ds = core.datasets.ingest_dataset(project.id, 'mock', 'one\ntwo\nthree')
        with TestClient(create_app(core=core)) as client:
            payload = {'download_name':'mock', 'dataset_id':ds['id'], 'max_seconds':5, 'license_confirmed':True}
            res = client.post('/api/v1/hf/finetune/jobs', json=payload)
            assert res.status_code == 200
            task_id = res.json()['id']
            for _ in range(100):
                task = client.get('/api/v1/tasks/'+task_id).json()
                if task['status'] in ('failed', 'completed'): break
                time.sleep(.01)
            assert task['status'] == 'failed'
            assert 'synthetic failure' in task['error']
            payload['license_confirmed'] = False
            assert client.post('/api/v1/hf/finetune/jobs', json=payload).status_code == 400
    finally:
        core.shutdown()


def test_worker_respects_cancel_before_execution(tmp_path):
    import pytest
    from modelforge.integrations.huggingface.training import finetune
    core = ModelForgeCore(home_dir=tmp_path)
    cancel = threading.Event(); cancel.set()
    try:
        with pytest.raises(InterruptedError, match='cancelled'):
            finetune(core, 'unused', 'unused', license_confirmed=True, max_seconds=1, cancel_event=cancel)
    finally:
        core.shutdown()


def test_cancel_real_hf_subprocess_before_completion(tmp_path, monkeypatch):
    """Start the real HF worker on synthetic weights, then cancel it; no network."""
    import importlib.util
    import pytest
    if not all(importlib.util.find_spec(p) is not None for p in ('torch', 'transformers', 'tokenizers', 'safetensors')):
        pytest.skip('optional HF training dependencies are not installed')
    import torch
    from pathlib import Path
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    import modelforge.integrations.huggingface.training as hf
    core = ModelForgeCore(home_dir=tmp_path)
    started = threading.Event()
    try:
        model_dir = tmp_path / 'hf_downloads' / 'synthetic-cancel'
        model_dir.mkdir(parents=True)
        tokenizer = Tokenizer(WordLevel({'[UNK]':0, '[PAD]':1, '[EOS]':2, 'a':3, 'b':4, 'c':5}, unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]').save_pretrained(model_dir)
        torch.manual_seed(42)
        GPT2LMHeadModel(GPT2Config(vocab_size=6, n_positions=16, n_ctx=16, n_embd=16, n_layer=1, n_head=2)).save_pretrained(model_dir, safe_serialization=True)
        project = core.projects.create_project('real-worker-cancel')
        ds = core.datasets.ingest_dataset(project.id, 'synthetic', 'a b c\nb c a\nc a b\na c b\nb a c\nc b a', license_name='synthetic')
        popen = hf.subprocess.Popen
        def observe_popen(args, *a, **kw):
            process = popen(args, *a, **kw)
            if isinstance(args, list) and 'modelforge.integrations.huggingface.training_worker' in args:
                started.set()
            return process
        monkeypatch.setattr(hf.subprocess, 'Popen', observe_popen)
        def job(ctx):
            result = hf.finetune(core, 'synthetic-cancel', ds['id'], license_confirmed=True,
                                 max_seconds=60, context_length=8, cancel_event=ctx.cancel_event)
            if result.get('reason') == 'cancelled by user':
                raise InterruptedError('cancelled; run record: ' + result['run_path'])
            return result
        task = core.tasks.submit('hf_finetune', 'synthetic cancellation', job)
        assert started.wait(20)
        assert core.tasks.cancel(task.id).stage == 'cancelling'
        finished = core.tasks.wait_for(task.id, timeout=20)
        assert finished.status == 'cancelled'
        runs = list((tmp_path / 'hf_runs').iterdir())
        assert len(runs) == 1
        import json
        result = json.loads((runs[0] / 'result.json').read_text())
        assert result['reason'] == 'cancelled by user'
        assert not (runs[0] / 'model').exists()
    finally:
        core.shutdown()
