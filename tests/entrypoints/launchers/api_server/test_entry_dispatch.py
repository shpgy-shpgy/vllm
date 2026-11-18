# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys

import pytest
import uvloop

from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.entrypoints.launchers.api_server import entry


@pytest.mark.parametrize("server_count", [None, 1, 2])
def test_api_server_entry_dispatches_requested_server_count(monkeypatch, server_count):
    argv = ["vllm.entrypoints.launchers.api_server.entry"]
    if server_count is not None:
        argv += ["--api-server-count", str(server_count)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr("vllm.entrypoints.common.startup.cli_env_setup", lambda: None)
    monkeypatch.setattr(entry, "configure_logging_from_args", lambda args: None)
    calls = []
    marker = object()
    monkeypatch.setattr(
        ServeSubcommand,
        "cmd",
        lambda args: calls.append(("multi", args.api_server_count)),
    )
    monkeypatch.setattr(entry, "run_server", lambda args: marker)
    monkeypatch.setattr(uvloop, "run", lambda coro: calls.append(("single", coro)))

    entry.main()

    expected = [("multi", 2)] if server_count == 2 else [("single", marker)]
    assert calls == expected
