# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import logging
import os
import threading
from typing import Any

import pytest
import requests

from tests.utils import RemoteOpenAIServer

MODEL_NAME = "Qwen/Qwen3-0.6B"


class TestWorkerExtension:
    def get_model_name(self) -> str:
        """Test non-pydantic return type."""
        return MODEL_NAME

    def echo_args_kwargs(self, *args, **kwargs) -> dict[str, Any]:
        """Echo back both args and kwargs."""
        return dict(
            args=list(args),
            kwargs=kwargs,
            total_items=len(args) + len(kwargs),
        )

    def return_none(self, *args, **kwargs) -> None:
        """Test method that does not return anything."""
        return

    def check_shared_log_writer(self) -> dict[str, Any]:
        from vllm.logging_utils.async_handler import AsyncStreamHandler

        existing = set(threading.enumerate())
        entered = threading.Event()
        release = threading.Event()

        class BlockedStream(io.StringIO):
            def write(self, message):
                entered.set()
                if not release.wait(15):
                    raise TimeoutError("log output remained blocked")
                return super().write(message)

        stream = BlockedStream()
        handler = AsyncStreamHandler(stream)
        logger = logging.Logger("worker-shared-log-test", logging.INFO)
        logger.addHandler(handler)
        counts = []
        try:
            logger.warning("initial")
            if not entered.wait(5):
                raise TimeoutError("log writer did not start")
            for index in range(3):
                logger.removeHandler(handler)
                handler.close()
                handler = AsyncStreamHandler(stream)
                logger.addHandler(handler)
                logger.warning("record-%s", index)
                counts.append(
                    sum(
                        thread not in existing
                        and thread.name == "vllm-python-log-writer"
                        for thread in threading.enumerate()
                    )
                )
            release.set()
            handler.flush()
            return {"writer_counts": counts, "records": stream.getvalue().splitlines()}
        finally:
            release.set()
            logger.removeHandler(handler)
            handler.close()


@pytest.fixture(scope="module")
def server():
    args = [
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "128",
        "--worker-extension-cls",
        "tests.entrypoints.serve.dev.rpc.test_collective_rpc.TestWorkerExtension",
    ]
    with RemoteOpenAIServer(
        MODEL_NAME,
        args,
        env_dict={
            "VLLM_SERVER_DEV_MODE": "1",
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        },
    ) as remote_server:
        yield remote_server


def test_get_model_name(server):
    """Test basic response."""
    response = requests.post(
        server.url_for("collective_rpc"), json={"method": "get_model_name"}
    )
    assert response.status_code == 200
    results = response.json()
    assert "results" in results
    assert results["results"] == [MODEL_NAME]


def test_return_none(server):
    """Test return none."""
    response = requests.post(
        server.url_for("collective_rpc"), json={"method": "return_none"}
    )
    assert response.status_code == 200
    results = response.json()
    assert results["results"] == [None]


def test_echo_args_kwargs(server):
    """Test args, kwargs, and dict response."""
    args = ["arg1", "arg2"]
    kwargs = {"key1": "value1", "key2": "value2"}
    response = requests.post(
        server.url_for("collective_rpc"),
        json={"method": "echo_args_kwargs", "args": args, "kwargs": kwargs},
    )
    assert response.status_code == 200
    results = response.json()
    result = results["results"][0]
    assert result["args"] == args
    assert result["kwargs"] == kwargs
    assert result["total_items"] == len(args) + len(kwargs)


def test_shared_log_writer_in_real_worker(server):
    response = requests.post(
        server.url_for("collective_rpc"),
        json={"method": "check_shared_log_writer", "timeout": 20},
        timeout=30,
    )
    assert response.status_code == 200
    assert response.json()["results"] == [
        {
            "writer_counts": [1, 1, 1],
            "records": ["initial", "record-0", "record-1", "record-2"],
        }
    ]

    response = requests.post(
        server.url_for("v1", "completions"),
        json={"model": MODEL_NAME, "prompt": "Hello", "max_tokens": 4},
        timeout=30,
    )
    assert response.status_code == 200
    assert response.json()["choices"]
