"""Device selection tests. Numbers in unit tests are synthetic mocks only."""
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from modelforge.core.runtime import ModelForgeCore
from modelforge.model_builder.device_selection import measured_candidates, select_measured_model, recommendations


def fake_report():
    spec = {'architecture':'tiny_transformer','d_model':60,'n_heads':4,'n_layers':2,'vocab_size':256,
            'context_length':16,'norm_type':'rmsnorm','positional_encoding':'sinusoidal','loop_passes':2}
    row = {'status':'ok','spec':spec,'batch_size':1,'parameters':103500,'weights_changed':True,
           'peak_rss_bytes':123456,'step_seconds':0.1}
    return {'status':'completed', 'device':{'platform':'mock-only'}, 'benchmark':{'reference_step':row}, 'candidates':[]}


def test_choose_only_passed_steps_with_actual_loop_count():
    p = SimpleNamespace(low_memory_mode=False, recommended_max_params=1)
    selected = select_measured_model(fake_report(), 1, 256, 2, p)
    assert selected['spec'].loop_passes == 2
    assert selected['measurement']['weights_changed'] is True
    with pytest.raises(ValueError, match='No measured candidate'):
        select_measured_model(fake_report(), 1, 256, 3, p)
    with pytest.raises(ValueError, match='did not complete'):
        measured_candidates({'status':'unavailable', 'reason':'mock memory limit unavailable'})


def test_agent_selection_and_external_failure_are_honest(tmp_path, monkeypatch):
    core = ModelForgeCore(home_dir=tmp_path)
    monkeypatch.setattr('modelforge.model_builder.device_selection.probe_for_model', lambda *a, **k: fake_report())
    from modelforge.integrations.huggingface import HuggingFaceError
    def failing(*args): raise HuggingFaceError('mock network unavailable')
    monkeypatch.setattr(core.huggingface, 'search', failing)
    try:
        result = recommendations(core, 'agent', hf_query='mock')
        assert 'NOT IMPLEMENTED' in result['native_candidates'][0]['agent_status']
        assert result['external_catalog']['status'] == 'unavailable'
        with TestClient(__import__('modelforge.backend.api', fromlist=['create_app']).create_app(core=core)) as client:
            response = client.post('/api/v1/system/recommendations', json={'purpose':'agent'})
            assert response.status_code == 200 and response.json()['probe_status'] == 'completed'
    finally:
        core.shutdown()


def test_no_probe_success_cannot_be_recommended(tmp_path, monkeypatch):
    core = ModelForgeCore(home_dir=tmp_path)
    monkeypatch.setattr('modelforge.model_builder.device_selection.probe_for_model', lambda *a, **k: {'status':'unavailable', 'reason':'mock no app limit'})
    try:
        with pytest.raises(ValueError, match='mock no app limit'):
            recommendations(core)
    finally:
        core.shutdown()


def test_real_automatic_model_can_be_finetuned(tmp_path):
    from modelforge.backend.api import create_app
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        with TestClient(create_app(core=core)) as client:
            project = client.post('/api/v1/projects', json={'name': 'on-device selection'}).json()['id']
            result = client.post('/api/v1/models/automatic', json={
                'project_id': project, 'purpose': 'test', 'target_weight_mb': 1.0, 'loop_passes': 1,
                'text': 'Привет мир\nСалом ҷаҳон\nВторая запись\nСанҷиши модел',
            })
            assert result.status_code == 200, result.text
            created = result.json()
            assert created['plan']['measurement']['weights_changed'] is True
            for mode in ('scratch', 'finetune'):
                response = client.post('/api/v1/training/run', json={'model_id':created['model']['id'],
                    'dataset_id':created['dataset']['id'], 'epochs':1, 'batch_size':1, 'mode':mode, 'wait':True})
                assert response.status_code == 200, response.text
                assert response.json()['result']['metrics']['weights_changed'] is True
    finally:
        core.shutdown()
