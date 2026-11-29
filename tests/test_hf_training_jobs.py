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
