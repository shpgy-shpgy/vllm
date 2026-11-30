# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded, process-local background output for default Python logging."""

import logging
import multiprocessing.util
import os
import sys
import threading
import time
import weakref
from collections import deque
from contextlib import suppress
from typing import IO

_MAX_RECORDS = 8192
_MAX_BYTES = 16 * 1024 * 1024
_SHUTDOWN_TIMEOUT = 0.5
_outputs_lock = threading.RLock()
_outputs: weakref.WeakValueDictionary[int, "_AsyncOutput"] = (
    weakref.WeakValueDictionary()
)


class _AsyncOutput:
    def __init__(self, stream: IO[str]) -> None:
        self.pid = os.getpid()
        self.stream = stream
        self.key = id(stream)
        self.fd: int | None = None
        if stream is sys.stdout or stream is sys.stderr:
            # A separate descriptor avoids holding the shared TextIO lock
            # while an external log reader is blocked.
            with suppress(OSError, ValueError, AttributeError):
                self.fd = os.dup(stream.fileno())
        self.encoding = getattr(stream, "encoding", None) or "utf-8"
        self.errors = getattr(stream, "errors", None) or "backslashreplace"
        self.condition = threading.Condition()
        self.records: deque[tuple[str, int]] = deque()
        self.pending_bytes = 0
        self.dropped = 0
        self.unreported_drops = 0
        self.write_errors = 0
        self.users = 0
        self.closing = False
        self.retiring = False
        self.thread = threading.Thread(
            target=self._run, name="vllm-python-log-writer", daemon=True
        )
        # multiprocessing can exit via os._exit, bypassing normal atexit hooks.
        self.finalizer = multiprocessing.util.Finalize(
            None, self.close, exitpriority=10
        )
        try:
            self.thread.start()
        except BaseException:
            self.finalizer.cancel()
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
            raise

    def submit(self, message: str) -> None:
        size = sys.getsizeof(message)
        with self.condition:
            if (
                self.closing
                or len(self.records) >= _MAX_RECORDS
                or self.pending_bytes + size > _MAX_BYTES
            ):
                self.dropped += 1
                self.unreported_drops += 1
                self.condition.notify()
                return
            self.pending_bytes += size
            self.records.append((message, size))
            self.condition.notify()

    def record_drop(self) -> None:
        with self.condition:
            self.dropped += 1
            self.unreported_drops += 1
            self.condition.notify()

    def _write(self, message: str) -> None:
        if self.fd is None:
            self.stream.write(message)
            self.stream.flush()
            return
        data = message.encode(self.encoding, self.errors)
        view = memoryview(data)
        while view:
            written = os.write(self.fd, view)
            if written <= 0:
                raise OSError("logging output accepted no data")
            view = view[written:]

    def _run(self) -> None:
        try:
            while True:
                with self.condition:
                    while (
                        not self.records
                        and not self.unreported_drops
                        and not self.closing
                        and self.users
                    ):
                        self.condition.wait()
                    if not self.records and not self.unreported_drops:
                        retire = True
                        item = None
                    else:
                        retire = False
                        item = self.records.popleft() if self.records else None
                if retire:
                    with _outputs_lock, self.condition:
                        if (
                            self.records
                            or self.unreported_drops
                            or (self.users and not self.closing)
                        ):
                            continue
                        self.retiring = True
                    break
                if item is not None:
                    message, size = item
                    try:
                        self._write(message)
                    except Exception:
                        with self.condition:
                            self.write_errors += 1
                with self.condition:
                    if item is not None:
                        self.pending_bytes -= size
                    dropped = self.unreported_drops
                    self.unreported_drops = 0
                    self.condition.notify_all()
                if dropped:
                    try:
                        self._write(
                            f"(vLLM pid={self.pid}) WARNING async log queue "
                            f"dropped {dropped} records\n"
                        )
                    except Exception:
                        with self.condition:
                            self.write_errors += 1
        finally:
            with _outputs_lock, self.condition:
                self.retiring = True
                self.condition.notify_all()
            fd = self.fd
            self.fd = None
            if fd is not None:
                os.close(fd)
            self.finalizer.cancel()

    def flush(self) -> None:
        if self.pid != os.getpid():
            return
        deadline = time.monotonic() + _SHUTDOWN_TIMEOUT
        with self.condition:
            while self.pending_bytes and self.thread.is_alive():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)

    def close(self) -> None:
        if self.pid != os.getpid():
            # The writer thread does not survive fork, but its descriptor does.
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
            return
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        if self.thread is not threading.current_thread():
            self.thread.join(_SHUTDOWN_TIMEOUT)


def _acquire_output(stream: IO[str]) -> _AsyncOutput:
    key = id(stream)
    while True:
        with _outputs_lock:
            output = _outputs.get(key)
            if output is None:
                output = _AsyncOutput(stream)
                _outputs[key] = output
            with output.condition:
                if not output.retiring:
                    output.users += 1
                    output.condition.notify()
                    return output
        # The writer has finished output; do not overlap its replacement.
        output.thread.join()
        with _outputs_lock:
            if _outputs.get(key) is output:
                del _outputs[key]


def _release_output(output: _AsyncOutput) -> None:
    if output.pid != os.getpid():
        return
    with output.condition:
        output.users -= 1
        last_user = not output.users
        output.condition.notify()
    if last_user and output.thread is not threading.current_thread():
        output.thread.join(_SHUTDOWN_TIMEOUT)
        with _outputs_lock:
            if _outputs.get(output.key) is output and not output.thread.is_alive():
                del _outputs[output.key]


def _reset_outputs_after_fork() -> None:
    global _outputs, _outputs_lock
    for output in tuple(_outputs.values()):
        if output.fd is not None:
            with suppress(OSError):
                os.close(output.fd)
            output.fd = None
    _outputs = weakref.WeakValueDictionary()
    _outputs_lock = threading.RLock()


os.register_at_fork(after_in_child=_reset_outputs_after_fork)


class AsyncStreamHandler(logging.StreamHandler):
    """Format on the caller and share a bounded writer for each stream."""

    def __init__(self, stream: IO[str] | None = None) -> None:
        super().__init__(stream)
        self._output: _AsyncOutput | None = None
        self._release: weakref.finalize | None = None

    def _detach_output(self) -> None:
        release = self._release
        self._release = None
        self._output = None
        if release is not None:
            release()

    def _get_output(self) -> _AsyncOutput:
        output = self._output
        if output is not None and (output.pid != os.getpid() or output.retiring):
            self._detach_output()
            output = None
        if output is None:
            output = _acquire_output(self.stream)
            self._output = output
            self._release = weakref.finalize(self, _release_output, output)
            self._release.atexit = False  # type: ignore[misc]
        return output

    def emit(self, record: logging.LogRecord) -> None:
        output = self._get_output()
        try:
            message = self.format(record) + self.terminator
        except Exception:
            # logging.Handler.handleError writes to stderr on the caller and can
            # itself block when the destination is full.
            output.record_drop()
            return
        output.submit(message)

    def flush(self) -> None:
        output = self._output
        if output is not None:
            output.flush()

    def setStream(self, stream: IO[str]) -> IO[str] | None:
        self.acquire()
        try:
            if stream is self.stream:
                return None
            old_stream = self.stream
            output = self._output
            if output is not None:
                output.flush()
                self._detach_output()
            self.stream = stream
            return old_stream
        finally:
            self.release()

    def close(self) -> None:
        self.acquire()
        try:
            if self._output is not None:
                self._detach_output()
            super().close()
        finally:
            self.release()

    def get_async_stats(self) -> dict[str, int]:
        """Return this process's counters for the handler's shared stream."""
        output = self._output
        if output is None or output.pid != os.getpid():
            return {"dropped": 0, "write_errors": 0, "pending_bytes": 0}
        with output.condition:
            return {
                "dropped": output.dropped,
                "write_errors": output.write_errors,
                "pending_bytes": output.pending_bytes,
            }
