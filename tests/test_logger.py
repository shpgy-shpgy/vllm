# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import enum
import gc
import io
import json
import logging
import multiprocessing
import os
import select
import subprocess
import sys
import tempfile
import threading
import weakref
from dataclasses import dataclass
from json.decoder import JSONDecodeError
from tempfile import NamedTemporaryFile
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest

import vllm.logger as vllm_logger
from vllm.config import LoggingConfig
from vllm.logger import (
    _DATE_FORMAT,
    _FORMAT,
    _JSON_FORMAT,
    _configure_vllm_root_logger,
    _use_color,
    configure_logging,
    enable_trace_function_call,
    init_logger,
)
from vllm.logging_utils import NewLineFormatter
from vllm.logging_utils.dump_input import prepare_object_to_dump
from vllm.utils.system_utils import decorate_logs


def f1(x):
    return f2(x)


def f2(x):
    return x


def test_trace_function_call():
    fd, path = tempfile.mkstemp()
    cur_dir = os.path.dirname(__file__)
    enable_trace_function_call(path, cur_dir)
    f1(1)
    with open(path) as f:
        content = f.read()

    assert "f1" in content
    assert "f2" in content
    sys.settrace(None)
    os.remove(path)


def test_caplog_vllm_captures_info_before_runtime_logging_is_configured(caplog_vllm):
    message = "Capture this unconfigured INFO record"
    logger = init_logger(f"vllm.test_logger.{uuid4()}")

    logger.info(message)

    assert message in caplog_vllm.text


@pytest.mark.parametrize("logger_kind", ["vllm", "uvicorn"])
def test_default_logger_does_not_block_when_output_pipe_is_full(logger_kind):
    """A full log sink must not block the thread handling a request."""
    script = """
import logging
import os
import sys

if sys.argv[1] == 'vllm':
    from vllm.logger import _configure_vllm_root_logger
    _configure_vllm_root_logger()
    logger = logging.getLogger('vllm.test.blocked_output')
    def log(message):
        logger.warning('%s', message)
else:
    from argparse import Namespace
    import uvicorn
    from vllm.entrypoints.launchers.utils.server_utils import get_uvicorn_log_config
    config = get_uvicorn_log_config(Namespace(
        logging_config=None, log_config_file=None,
        disable_access_log_for_endpoints=None, uvicorn_log_level='info',
    ))
    uvicorn.Config(app=None, log_config=config or uvicorn.config.LOGGING_CONFIG)
    logger = logging.getLogger('uvicorn.access')
    def log(message):
        logger.info('%s - "%s %s HTTP/%s" %d', message, 'GET', '/health', '1.1', 200)

message = 'x' * 4096
for _ in range(1024):
    log(message)
os.write(int(sys.argv[2]), b'done')
"""
    read_fd, write_fd = os.pipe()
    env = os.environ.copy()
    env.update(VLLM_TARGET_DEVICE="cpu", VLLM_CONFIGURE_LOGGING="1")
    env.pop("VLLM_LOGGING_CONFIG_PATH", None)
    env.pop("VLLM_PYTHON_ASYNC_LOGGING", None)
    process = subprocess.Popen(
        [sys.executable, "-c", script, logger_kind, str(write_fd)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(write_fd,),
        env=env,
    )
    os.close(write_fd)
    try:
        ready, _, _ = select.select([read_fd], [], [], 15)
        result = os.read(read_fd, 4) if ready else b""
    finally:
        process.kill()
        process.communicate(timeout=5)
        os.close(read_fd)
    assert result == b"done", f"{logger_kind} logger blocked on a full pipe"


@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_async_logger_continues_in_multiprocessing_children(tmp_path, method):
    script = tmp_path / "child_logging.py"
    script.write_text("""
import logging
import multiprocessing
import sys
from vllm.logger import _configure_vllm_root_logger

def child(method):
    if method == 'spawn':
        _configure_vllm_root_logger()
    logging.getLogger('vllm.child_test').warning('child-record')

if __name__ == '__main__':
    _configure_vllm_root_logger()
    logger = logging.getLogger('vllm.child_test')
    logger.warning('parent-before')
    logging.getLogger('vllm').handlers[0].flush()
    process = multiprocessing.get_context(sys.argv[1]).Process(
        target=child, args=(sys.argv[1],)
    )
    process.start()
    process.join(15)
    if process.is_alive():
        process.kill()
        process.join()
        raise RuntimeError('child did not exit')
    if process.exitcode != 0:
        raise RuntimeError(f'child exit code: {process.exitcode}')
    logger.warning('parent-after')
    logging.getLogger('vllm').handlers[0].flush()
""")
    env = os.environ.copy()
    env.update(VLLM_TARGET_DEVICE="cpu", VLLM_CONFIGURE_LOGGING="1")
    env.pop("VLLM_LOGGING_CONFIG_PATH", None)
    env.pop("VLLM_PYTHON_ASYNC_LOGGING", None)
    result = subprocess.run(
        [sys.executable, str(script), method],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert result.stdout.count("parent-before") == 1
    assert result.stdout.count("child-record") == 1
    assert result.stdout.count("parent-after") == 1


def test_async_logger_after_fork_during_writer_initialization():
    script = """
import io
import logging
import multiprocessing
import os
import threading
from vllm.logging_utils.async_handler import AsyncStreamHandler

parent = os.getpid()
entered = threading.Event()
release = threading.Event()

class InitializingStream(io.StringIO):
    @property
    def encoding(self):
        if os.getpid() == parent:
            entered.set()
            assert release.wait(10)
        return 'utf-8'

def child(send):
    stream = io.StringIO()
    handler = AsyncStreamHandler(stream)
    logger = logging.Logger('child', logging.INFO)
    logger.addHandler(handler)
    logger.warning('child-record')
    handler.flush()
    send.send(stream.getvalue())
    handler.close()

handler = AsyncStreamHandler(InitializingStream())
logger = logging.Logger('parent', logging.INFO)
logger.addHandler(handler)
producer = threading.Thread(target=logger.warning, args=('parent-record',))
producer.start()
process = None
try:
    assert entered.wait(5)
    ctx = multiprocessing.get_context('fork')
    receive, send = ctx.Pipe(duplex=False)
    process = ctx.Process(target=child, args=(send,))
    process.start()
    send.close()
    assert receive.poll(5), 'child logging blocked on the inherited registry lock'
    assert receive.recv() == 'child-record\\n'
finally:
    release.set()
    producer.join(5)
    if process is not None:
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()
        assert process.exitcode == 0
    handler.close()
"""
    env = os.environ.copy()
    env["VLLM_TARGET_DEVICE"] = "cpu"
    subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )


def test_async_logging_drops_overflow_and_reports_after_recovery():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    entered = threading.Event()
    release = threading.Event()
    notice = threading.Event()

    class BlockedStream(io.StringIO):
        def write(self, message):
            entered.set()
            assert release.wait(5)
            if "async log queue dropped" in message:
                notice.set()
            return super().write(message)

    stream = BlockedStream()
    handler = AsyncStreamHandler(stream)
    other_handler = AsyncStreamHandler(stream)
    logger = logging.Logger("async-overflow", logging.INFO)
    other_logger = logging.Logger("async-overflow-other", logging.INFO)
    logger.addHandler(handler)
    other_logger.addHandler(other_handler)
    try:
        logger.warning("start")
        assert entered.wait(5)
        message = "x" * 8192
        for index in range(3000):
            (logger if index % 2 else other_logger).warning("%s", message)
        stats = handler.get_async_stats()
        assert stats["dropped"] > 0
        assert stats["pending_bytes"] <= 16 * 1024 * 1024
        assert other_handler.get_async_stats() == stats
        release.set()
        assert notice.wait(5)
        handler.flush()
        assert "async log queue dropped" in stream.getvalue()
    finally:
        release.set()
        logger.removeHandler(handler)
        other_logger.removeHandler(other_handler)
        handler.close()
        other_handler.close()


def test_async_handlers_share_one_writer_for_the_same_stream():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    existing = set(threading.enumerate())
    stream = io.StringIO()
    first = AsyncStreamHandler(stream)
    second = AsyncStreamHandler(stream)
    first.setFormatter(logging.Formatter("first: %(message)s"))
    second.setFormatter(logging.Formatter("second: %(message)s"))
    logger = logging.Logger("async-shared-stream", logging.INFO)
    logger.addHandler(first)
    logger.addHandler(second)
    try:
        logger.info("one")
        first.flush()
        second.flush()
        writers = [
            t
            for t in threading.enumerate()
            if t not in existing and t.name == "vllm-python-log-writer"
        ]
        assert len(writers) == 1
        assert stream.getvalue().splitlines() == ["first: one", "second: one"]

        logger.removeHandler(first)
        first.close()
        logger.info("two")
        second.flush()
        assert stream.getvalue().splitlines()[-1] == "second: two"
        assert writers[0].is_alive()
    finally:
        logger.removeHandler(first)
        logger.removeHandler(second)
        first.close()
        second.close()


def test_async_reconfiguration_does_not_accumulate_blocked_writers():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    existing = set(threading.enumerate())
    entered = threading.Event()
    release = threading.Event()

    class BlockedStream(io.StringIO):
        def write(self, message):
            entered.set()
            assert release.wait(10)
            return super().write(message)

    stream = BlockedStream()
    handler = AsyncStreamHandler(stream)
    logger = logging.Logger("async-reconfiguration", logging.INFO)
    logger.addHandler(handler)
    writers = []
    try:
        logger.warning("before")
        assert entered.wait(5)
        for index in range(3):
            handler.close()
            if index == 1:
                logger.removeHandler(handler)
                handler = AsyncStreamHandler(stream)
                logger.addHandler(handler)
            logger.warning("after")
        writers = [
            t
            for t in threading.enumerate()
            if t not in existing and t.name == "vllm-python-log-writer"
        ]
        assert len(writers) == 1
        release.set()
        handler.flush()
        assert stream.getvalue().splitlines() == ["before", "after", "after", "after"]
    finally:
        release.set()
        logger.removeHandler(handler)
        handler.close()
        for writer in writers:
            writer.join(timeout=5)


def test_async_handlers_keep_distinct_streams_independent():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    entered = threading.Event()
    release = threading.Event()

    class BlockedStream(io.StringIO):
        def write(self, message):
            entered.set()
            assert release.wait(5)
            return super().write(message)

    blocked = AsyncStreamHandler(BlockedStream())
    available_stream = io.StringIO()
    available = AsyncStreamHandler(available_stream)
    first = logging.Logger("async-blocked-stream", logging.INFO)
    second = logging.Logger("async-available-stream", logging.INFO)
    first.addHandler(blocked)
    second.addHandler(available)
    try:
        first.warning("blocked")
        assert entered.wait(5)
        second.warning("available")
        available.flush()
        assert available_stream.getvalue() == "available\n"
    finally:
        release.set()
        first.removeHandler(blocked)
        second.removeHandler(available)
        blocked.close()
        available.close()


def test_concurrent_async_handlers_share_one_stream_writer():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    existing = set(threading.enumerate())
    stream = io.StringIO()
    handlers = [AsyncStreamHandler(stream) for _ in range(8)]
    start = threading.Barrier(len(handlers) + 1)
    completed = threading.Barrier(len(handlers) + 1)

    def write(index: int) -> None:
        logger = logging.Logger(f"async-concurrent-{index}", logging.INFO)
        logger.addHandler(handlers[index])
        start.wait(timeout=5)
        logger.warning("record-%s", index)
        completed.wait(timeout=5)

    threads = [threading.Thread(target=write, args=(i,)) for i in range(len(handlers))]
    try:
        for thread in threads:
            thread.start()
        start.wait(timeout=5)
        completed.wait(timeout=5)
        handlers[0].flush()
        writers = [
            t
            for t in threading.enumerate()
            if t not in existing and t.name == "vllm-python-log-writer"
        ]
        assert len(writers) == 1
        assert set(stream.getvalue().splitlines()) == {
            f"record-{i}" for i in range(len(handlers))
        }
    finally:
        for thread in threads:
            thread.join(timeout=5)
        for handler in handlers:
            handler.close()


def test_async_writer_exits_when_last_handler_is_collected():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    existing = set(threading.enumerate())
    handler = AsyncStreamHandler(io.StringIO())
    logger = logging.Logger("async-collected-handler", logging.INFO)
    logger.addHandler(handler)
    logger.warning("one")
    handler.flush()
    writers = [
        t
        for t in threading.enumerate()
        if t not in existing and t.name == "vllm-python-log-writer"
    ]
    assert len(writers) == 1
    logger.removeHandler(handler)
    del handler
    gc.collect()
    writers[0].join(timeout=5)
    assert not writers[0].is_alive()


def test_async_blocked_writer_releases_stream_after_last_handler_closes():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    existing = set(threading.enumerate())
    entered = threading.Event()
    release = threading.Event()

    class BlockedStream(io.StringIO):
        def write(self, message):
            entered.set()
            assert release.wait(5)
            return super().write(message)

    stream = BlockedStream()
    stream_ref = weakref.ref(stream)
    handler = AsyncStreamHandler(stream)
    logger = logging.Logger("async-released-stream", logging.INFO)
    logger.addHandler(handler)
    try:
        logger.warning("blocked")
        assert entered.wait(5)
        writers = [
            t
            for t in threading.enumerate()
            if t not in existing and t.name == "vllm-python-log-writer"
        ]
        assert len(writers) == 1
        logger.removeHandler(handler)
        handler.close()
        del handler, stream
        assert stream_ref() is not None
        release.set()
        writers[0].join(timeout=5)
        assert not writers[0].is_alive()
        gc.collect()
        assert stream_ref() is None
    finally:
        release.set()


def test_async_handler_shutdown_is_bounded_when_output_is_blocked():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class BlockedStream(io.StringIO):
        def write(self, message):
            entered.set()
            assert release.wait(5)
            return super().write(message)

    handler = AsyncStreamHandler(BlockedStream())
    logger = logging.Logger("async-shutdown", logging.INFO)
    logger.addHandler(handler)
    logger.warning("blocked")
    assert entered.wait(5)

    def close_handler():
        handler.close()
        closed.set()

    worker = threading.Thread(target=close_handler)
    worker.start()
    try:
        assert closed.wait(2)
    finally:
        release.set()
        worker.join(timeout=5)
        logger.removeHandler(handler)


def test_async_handler_set_stream_flushes_existing_records():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    first = io.StringIO()
    second = io.StringIO()
    handler = AsyncStreamHandler(first)
    logger = logging.Logger("async-set-stream", logging.INFO)
    logger.addHandler(handler)
    try:
        logger.info("first")
        assert handler.setStream(second) is first
        logger.info("second")
        handler.flush()
        assert first.getvalue() == "first\n"
        assert second.getvalue() == "second\n"
    finally:
        logger.removeHandler(handler)
        handler.close()


def test_async_handler_counts_output_errors():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    attempted = threading.Event()

    class BrokenStream(io.StringIO):
        def write(self, message):
            attempted.set()
            raise OSError("output failed")

    handler = AsyncStreamHandler(BrokenStream())
    logger = logging.Logger("async-broken-output", logging.INFO)
    logger.addHandler(handler)
    try:
        logger.warning("message")
        assert attempted.wait(5)
        handler.flush()
        assert handler.get_async_stats()["write_errors"] == 1
    finally:
        logger.removeHandler(handler)
        handler.close()


def test_uvicorn_reconfiguration_preserves_vllm_log_output():
    script = """
import logging
import uvicorn
from vllm.logger import _configure_vllm_root_logger
from vllm.logging_utils.uvicorn_logging import create_uvicorn_log_config
_configure_vllm_root_logger()
logger = logging.getLogger('vllm.reconfiguration_test')
logger.warning('before-uvicorn')
logging.getLogger('vllm').handlers[0].flush()
uvicorn.Config(app=None, log_config=create_uvicorn_log_config())
logger.warning('after-uvicorn')
logging.getLogger('vllm').handlers[0].flush()
"""
    env = os.environ.copy()
    env.update(VLLM_TARGET_DEVICE="cpu", VLLM_CONFIGURE_LOGGING="1")
    env.pop("VLLM_LOGGING_CONFIG_PATH", None)
    env.pop("VLLM_PYTHON_ASYNC_LOGGING", None)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "before-uvicorn" in result.stdout
    assert "after-uvicorn" in result.stdout


def test_uvicorn_reconfiguration_reuses_blocked_vllm_writer():
    script = """
import logging
import os
import sys
import threading
import uvicorn
from vllm.logger import _configure_vllm_root_logger
from vllm.logging_utils.uvicorn_logging import create_uvicorn_log_config

filler = os.open('/proc/self/fd/1', os.O_WRONLY | os.O_NONBLOCK)
try:
    while True:
        os.write(filler, b'x' * 4096)
except BlockingIOError:
    pass
finally:
    os.close(filler)

_configure_vllm_root_logger()
logger = logging.getLogger('vllm.reconfiguration_test')
logger.warning('before-uvicorn')
for _ in range(3):
    uvicorn.Config(app=None, log_config=create_uvicorn_log_config())
    logger.warning('after-uvicorn')
count = sum(t.name == 'vllm-python-log-writer' for t in threading.enumerate())
os.write(int(sys.argv[1]), str(count).encode())
"""
    read_fd, write_fd = os.pipe()
    env = os.environ.copy()
    env.update(
        VLLM_TARGET_DEVICE="cpu",
        VLLM_CONFIGURE_LOGGING="1",
        VLLM_LOGGING_STREAM="ext://sys.stdout",
    )
    env.pop("VLLM_LOGGING_CONFIG_PATH", None)
    env.pop("VLLM_PYTHON_ASYNC_LOGGING", None)
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(write_fd)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(write_fd,),
        env=env,
    )
    os.close(write_fd)
    try:
        ready, _, _ = select.select([read_fd], [], [], 20)
        count = os.read(read_fd, 16) if ready else b""
    finally:
        process.kill()
        process.communicate(timeout=5)
        os.close(read_fd)
    assert count == b"1"


def test_async_handler_reports_a_single_oversized_record():
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    notice = threading.Event()

    class NotificationStream(io.StringIO):
        def write(self, message):
            result = super().write(message)
            if "async log queue dropped" in message:
                notice.set()
            return result

    stream = NotificationStream()
    handler = AsyncStreamHandler(stream)
    logger = logging.Logger("async-oversized", logging.INFO)
    logger.addHandler(handler)
    try:
        logger.warning("%s", "x" * (16 * 1024 * 1024))
        assert notice.wait(5)
        assert handler.get_async_stats()["dropped"] == 1
        assert "dropped 1 records" in stream.getvalue()
    finally:
        logger.removeHandler(handler)
        handler.close()


def test_python_async_logging_can_be_disabled(monkeypatch):
    from vllm.logging_utils.async_handler import AsyncStreamHandler

    try:
        with monkeypatch.context() as context:
            context.setenv("VLLM_PYTHON_ASYNC_LOGGING", "0")
            _configure_vllm_root_logger(LoggingConfig())
            handler = logging.getLogger("vllm").handlers[0]
            assert type(handler) is logging.StreamHandler
            assert not isinstance(handler, AsyncStreamHandler)
    finally:
        _configure_vllm_root_logger(LoggingConfig())


def test_default_vllm_root_logger_configuration(monkeypatch):
    """This test presumes that VLLM_CONFIGURE_LOGGING (default: True) and
    VLLM_LOGGING_CONFIG_PATH (default: None) are not configured and default
    behavior is activated."""
    monkeypatch.setenv("VLLM_LOGGING_COLOR", "0")
    early_logger = init_logger(f"vllm.test_logger.{uuid4()}")
    configure_logging(LoggingConfig())

    logger = logging.getLogger("vllm")
    assert logger.level == logging.INFO
    assert not logger.propagate
    assert early_logger.isEnabledFor(logging.INFO)

    handler = logger.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert handler.stream == sys.stdout
    # we use DEBUG level for testing by default
    # assert handler.level == logging.INFO

    formatter = handler.formatter
    assert formatter is not None
    assert isinstance(formatter, NewLineFormatter)
    assert formatter._fmt == _FORMAT
    assert formatter.datefmt == _DATE_FORMAT


def test_offline_llm_configures_logging_before_logging_args(monkeypatch):
    import vllm.entrypoints.llm as llm_module

    class StopInitialization(Exception):
        pass

    configured = False

    def configure_logging(_):
        nonlocal configured
        configured = True

    def log_args(_):
        assert configured
        raise StopInitialization

    monkeypatch.setattr(llm_module, "configure_logging_if_needed", configure_logging)
    monkeypatch.setattr(llm_module, "log_non_default_args", log_args)

    with pytest.raises(StopInitialization):
        llm_module.LLM(model="facebook/opt-125m")


def test_json_logging(monkeypatch, tmp_path):
    output = io.StringIO()
    logging_config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "json": {
                "class": "pythonjsonlogger.jsonlogger.JsonFormatter",
                "format": (
                    "%(asctime)s %(levelname)s %(name)s %(vllm_process_name)s "
                    "%(process)d %(message)s"
                ),
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "json",
                "stream": "ext://sys.stdout",
            },
        },
        "loggers": {
            "vllm": {
                "handlers": ["console"],
                "level": "INFO",
                "propagate": False,
            },
        },
    }

    logging_config_path = tmp_path / "logging_config.json"
    logging_config_path.write_text(json.dumps(logging_config))

    try:
        with monkeypatch.context() as context:
            context.setattr(sys, "stdout", output)
            # Restore this module-global state when the context exits.
            context.setattr(vllm_logger, "_vllm_process_info", None)
            _configure_vllm_root_logger(
                LoggingConfig(pylogging_config_file=str(logging_config_path))
            )
            decorate_logs("Worker_DP0")
            init_logger("vllm.structured_log_probe").info("structured log probe")

            log = json.loads(output.getvalue())
    finally:
        _configure_vllm_root_logger(LoggingConfig())

    assert log["message"] == "structured log probe"
    assert log["vllm_process_name"] == "Worker_DP0"
    assert log["process"] == os.getpid()


@pytest.mark.parametrize("factory_order", ["before", "after", "replacement"])
def test_configure_logging_preserves_application_record_factory(
    monkeypatch, factory_order
):
    """Application fields survive initial configuration and reconfiguration."""
    original_factory = logging.getLogRecordFactory()
    monkeypatch.setattr(vllm_logger, "dictConfig", lambda _: None)
    monkeypatch.setattr(vllm_logger, "_last_configured_logging_config", None)
    monkeypatch.setattr(vllm_logger, "_vllm_process_info", None)
    config = LoggingConfig()
    formatter = logging.Formatter("%(request_id)s %(vllm_process_name)s %(message)s")

    try:
        logging.setLogRecordFactory(logging.LogRecord)
        if factory_order != "before":
            configure_logging(config)
        base_factory = (
            logging.LogRecord
            if factory_order == "replacement"
            else logging.getLogRecordFactory()
        )

        def application_factory(*args, **kwargs):
            record = base_factory(*args, **kwargs)
            record.request_id = "request-123"
            return record

        logging.setLogRecordFactory(application_factory)
        decorate_logs("Worker_DP0")
        for _ in range(2):
            configure_logging(config)
            record = logging.getLogger("application").makeRecord(
                "application", logging.INFO, __file__, 1, "probe", (), None
            )
            assert formatter.format(record) == "request-123 Worker_DP0 probe"
    finally:
        logging.setLogRecordFactory(original_factory)


def test_builtin_json_formatter(monkeypatch):
    output = io.StringIO()

    try:
        with monkeypatch.context() as context:
            context.setattr(sys, "stdout", output)
            context.setattr(vllm_logger, "_vllm_process_info", None)
            _configure_vllm_root_logger(LoggingConfig(formatter="json"))
            decorate_logs("Worker_DP0")
            init_logger("vllm.structured_log_probe").info("structured log probe")

            handler = logging.getLogger("vllm").handlers[0]
            handler.flush()
            log = json.loads(output.getvalue())
            formatter = handler.formatter
    finally:
        _configure_vllm_root_logger(LoggingConfig())

    assert log == {
        "asctime": log["asctime"],
        "levelname": "INFO",
        "name": "vllm.structured_log_probe",
        "processName": multiprocessing.current_process().name,
        "process": os.getpid(),
        "message": "structured log probe",
        "vllm_process_name": "Worker_DP0",
    }
    assert formatter is not None
    assert formatter._fmt == _JSON_FORMAT


def test_use_color_force_color(monkeypatch):
    """FORCE_COLOR forces colored logs without a TTY, while NO_COLOR and an
    explicit VLLM_LOGGING_COLOR=0 take precedence over it."""
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    for var in ("NO_COLOR", "FORCE_COLOR", "VLLM_LOGGING_COLOR"):
        monkeypatch.delenv(var, raising=False)

    assert not _use_color()

    monkeypatch.setenv("FORCE_COLOR", "1")
    assert _use_color()

    monkeypatch.setenv("VLLM_LOGGING_COLOR", "0")
    assert not _use_color()
    monkeypatch.delenv("VLLM_LOGGING_COLOR")

    monkeypatch.setenv("NO_COLOR", "1")
    assert not _use_color()


def test_descendent_loggers_depend_on_and_propagate_logs_to_root_logger(monkeypatch):
    """This test presumes that VLLM_CONFIGURE_LOGGING (default: True) and
    VLLM_LOGGING_CONFIG_PATH (default: None) are not configured and default
    behavior is activated."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "1")
    monkeypatch.delenv("VLLM_LOGGING_CONFIG_PATH", raising=False)

    root_logger = logging.getLogger("vllm")
    root_handler = root_logger.handlers[0]

    unique_name = f"vllm.{uuid4()}"
    logger = init_logger(unique_name)
    assert logger.name == unique_name
    assert logger.level == logging.NOTSET
    assert not logger.handlers
    assert logger.propagate

    message = "Hello, world!"
    with patch.object(root_handler, "emit") as root_handle_mock:
        logger.info(message)

    root_handle_mock.assert_called_once()
    _, call_args, _ = root_handle_mock.mock_calls[0]
    log_record = call_args[0]
    assert unique_name == log_record.name
    assert message == log_record.msg
    assert message == log_record.msg
    assert log_record.levelno == logging.INFO


def test_logger_configuring_can_be_disabled(monkeypatch):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however mocks are used to ensure no changes in behavior or
    configuration occur."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "0")
    monkeypatch.delenv("VLLM_LOGGING_CONFIG_PATH", raising=False)

    original_factory = logging.getLogRecordFactory()
    with patch("vllm.logger.dictConfig") as dict_config_mock:
        configure_logging(LoggingConfig(configure_logging=False))
    dict_config_mock.assert_not_called()
    assert logging.getLogRecordFactory() is original_factory


def test_an_error_is_raised_when_custom_logging_config_file_does_not_exist(monkeypatch):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however it fails before any change in behavior or
    configuration occurs."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "1")
    monkeypatch.setenv(
        "VLLM_LOGGING_CONFIG_PATH",
        "/if/there/is/a/file/here/then/you/did/this/to/yourself.json",
    )

    with pytest.raises(RuntimeError) as ex_info:
        _configure_vllm_root_logger()
    assert ex_info.type == RuntimeError  # noqa: E721
    assert "File does not exist" in str(ex_info)


def test_an_error_is_raised_when_custom_logging_config_is_invalid_json(monkeypatch):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however it fails before any change in behavior or
    configuration occurs."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "1")

    with NamedTemporaryFile(encoding="utf-8", mode="w") as logging_config_file:
        logging_config_file.write("---\nloggers: []\nversion: 1")
        logging_config_file.flush()
        monkeypatch.setenv("VLLM_LOGGING_CONFIG_PATH", logging_config_file.name)
        with pytest.raises(JSONDecodeError) as ex_info:
            _configure_vllm_root_logger()
        assert ex_info.type == JSONDecodeError
        assert "Expecting value" in str(ex_info)


@pytest.mark.parametrize(
    "unexpected_config",
    (
        "Invalid string",
        [{"version": 1, "loggers": []}],
        0,
    ),
)
def test_an_error_is_raised_when_custom_logging_config_is_unexpected_json(
    monkeypatch,
    unexpected_config: Any,
):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however it fails before any change in behavior or
    configuration occurs."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "1")

    with NamedTemporaryFile(encoding="utf-8", mode="w") as logging_config_file:
        logging_config_file.write(json.dumps(unexpected_config))
        logging_config_file.flush()
        monkeypatch.setenv("VLLM_LOGGING_CONFIG_PATH", logging_config_file.name)
        with pytest.raises(ValueError) as ex_info:
            _configure_vllm_root_logger()
        assert ex_info.type == ValueError  # noqa: E721
        assert "Invalid logging config. Expected dict, got" in str(ex_info)


def test_custom_logging_config_is_parsed_and_used_when_provided(monkeypatch):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however mocks are used to ensure no changes in behavior or
    configuration occur."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "1")

    valid_logging_config = {
        "loggers": {
            "vllm.test_logger.logger": {
                "handlers": [],
                "propagate": False,
            }
        },
        "version": 1,
    }
    with NamedTemporaryFile(encoding="utf-8", mode="w") as logging_config_file:
        logging_config_file.write(json.dumps(valid_logging_config))
        logging_config_file.flush()
        monkeypatch.delenv("VLLM_LOGGING_CONFIG_PATH", raising=False)
        with patch("vllm.logger.dictConfig") as dict_config_mock:
            configure_logging(
                LoggingConfig(pylogging_config_file=logging_config_file.name)
            )
            dict_config_mock.assert_called_with(valid_logging_config)


def test_custom_logging_config_causes_an_error_if_configure_logging_is_off(monkeypatch):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however mocks are used to ensure no changes in behavior or
    configuration occur."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "0")

    valid_logging_config = {
        "loggers": {
            "vllm.test_logger.logger": {
                "handlers": [],
            }
        },
        "version": 1,
    }
    with NamedTemporaryFile(encoding="utf-8", mode="w") as logging_config_file:
        logging_config_file.write(json.dumps(valid_logging_config))
        logging_config_file.flush()
        monkeypatch.delenv("VLLM_LOGGING_CONFIG_PATH", raising=False)
        with pytest.raises(RuntimeError) as ex_info:
            configure_logging(
                LoggingConfig(
                    configure_logging=False,
                    pylogging_config_file=logging_config_file.name,
                )
            )
        assert ex_info.type is RuntimeError
        expected_message_snippet = (
            "Logging configuration is disabled, but a Python logging config "
            "file was given."
        )
        assert expected_message_snippet in str(ex_info)

        # Remember! The root logger is assumed to have been configured as
        # though VLLM_CONFIGURE_LOGGING=1 and VLLM_LOGGING_CONFIG_PATH=None.
        root_logger = logging.getLogger("vllm")
        other_logger_name = f"vllm.test_logger.{uuid4()}"
        other_logger = init_logger(other_logger_name)
        assert other_logger.handlers != root_logger.handlers
        assert other_logger.level != root_logger.level
        assert other_logger.propagate


def test_prepare_object_to_dump():
    str_obj = "str"
    assert prepare_object_to_dump(str_obj) == "'str'"

    list_obj = [1, 2, 3]
    assert prepare_object_to_dump(list_obj) == "[1, 2, 3]"

    dict_obj = {"a": 1, "b": "b"}
    assert prepare_object_to_dump(dict_obj) in [
        "{a: 1, b: 'b'}",
        "{b: 'b', a: 1}",
    ]

    set_obj = {1, 2, 3}
    assert prepare_object_to_dump(set_obj) == "[1, 2, 3]"

    tuple_obj = ("a", "b", "c")
    assert prepare_object_to_dump(tuple_obj) == "['a', 'b', 'c']"

    class CustomEnum(enum.Enum):
        A = enum.auto()
        B = enum.auto()
        C = enum.auto()

    assert prepare_object_to_dump(CustomEnum.A) == repr(CustomEnum.A)

    @dataclass
    class CustomClass:
        a: int
        b: str

    assert prepare_object_to_dump(CustomClass(1, "b")) == "CustomClass(a=1, b='b')"


# Add vllm prefix to make sure logs go through the vllm logger
test_logger = init_logger("vllm.test_logger")


def mp_function(**kwargs):
    # This function runs in a subprocess
    if logging_config := kwargs.pop("logging_config", None):
        configure_logging(logging_config)

    test_logger.warning("This is a subprocess: %s", kwargs.get("a"))
    test_logger.error("This is a subprocess error.")
    test_logger.debug("This is a subprocess debug message: %s.", kwargs.get("b"))


def test_caplog_mp_fork(caplog_vllm, caplog_mp_fork):
    with caplog_vllm.at_level(logging.DEBUG, logger="vllm"), caplog_mp_fork():
        import multiprocessing

        ctx = multiprocessing.get_context("fork")
        p = ctx.Process(
            target=mp_function,
            name=f"SubProcess{1}",
            kwargs={"a": "AAAA", "b": "BBBBB"},
        )
        p.start()
        p.join()

    assert "AAAA" in caplog_vllm.text
    assert "BBBBB" in caplog_vllm.text


def test_caplog_mp_spawn(caplog_mp_spawn):
    with caplog_mp_spawn(logging.DEBUG) as log_holder:
        import multiprocessing

        ctx = multiprocessing.get_context("spawn")
        p = ctx.Process(
            target=mp_function,
            name=f"SubProcess{1}",
            kwargs={
                "a": "AAAA",
                "b": "BBBBB",
                "logging_config": LoggingConfig(
                    pylogging_config_file=os.environ["VLLM_LOGGING_CONFIG_PATH"]
                ),
            },
        )
        p.start()
        p.join()

    assert "AAAA" in log_holder.text
    assert "BBBBB" in log_holder.text
