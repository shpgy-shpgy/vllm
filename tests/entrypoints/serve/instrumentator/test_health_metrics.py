# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.serve.instrumentator import health, metrics
from vllm.v1.engine.exceptions import EngineDeadError


class _Engine:
    def __init__(self, failed: bool = False):
        self.failed = failed

    async def check_health(self):
        if self.failed:
            raise EngineDeadError()


def test_ready_reports_engine_health():
    app = FastAPI()
    app.include_router(health.router)
    client = TestClient(app)
    app.state.engine_client = None
    assert client.get("/ready").status_code == 200
    app.state.engine_client = _Engine()
    assert client.get("/ready").status_code == 200
    app.state.engine_client = _Engine(failed=True)
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.text == "Service Unavailable"


def test_runtime_metrics_does_not_shadow_http_metrics():
    app = FastAPI()
    metrics.attach_router(app)
    client = TestClient(app, follow_redirects=False)
    for path in ("/metrics", "/runtime-metrics"):
        response = client.get(path)
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
