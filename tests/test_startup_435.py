import threading
from unittest.mock import patch
import uvicorn
from fastapi.testclient import TestClient
import main
from app.server import app


def test_health_skips_hardware_and_model_probes():
    with patch('app.server.available_encoders', side_effect=AssertionError('hardware probe')), patch('app.server._apex_present', side_effect=AssertionError('model probe')):
        response = TestClient(app).get('/api/health')
        assert response.status_code == 200
        assert response.json() == {'service':'yt-clipforge','status':'ready','version':app.version}


def test_real_server_readiness_with_slow_diagnostics(monkeypatch, tmp_path):
    from app import job_manager as jm
    monkeypatch.setattr(jm, 'JOBS_DIR', tmp_path/'jobs')
    monkeypatch.setattr(jm, '_JOBS', {})
    port = main.find_free_port(8765)
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port, log_level='error'))
    thread = threading.Thread(target=server.run, daemon=True)
    monkeypatch.setenv('HTTP_PROXY','http://127.0.0.1:1')
    monkeypatch.setenv('NO_PROXY','')
    with patch('app.server.available_encoders', side_effect=AssertionError('readiness must not benchmark')):
        thread.start()
        try:
            assert main.wait_for_server(f'http://127.0.0.1:{port}', timeout=8, server_thread=thread)
        finally:
            server.should_exit = True
            thread.join(timeout=5)
    assert not thread.is_alive()


def test_exited_backend_reports_immediately(capsys):
    thread = threading.Thread(target=lambda: None)
    thread.start(); thread.join()
    assert not main.wait_for_server('http://127.0.0.1:1', timeout=2, server_thread=thread)
    assert 'Backend thread exited' in capsys.readouterr().err
