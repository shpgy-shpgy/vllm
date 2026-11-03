# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import multiprocessing
import os
import queue
import threading
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.v1.worker import gpu_xid_monitor as xid


class FakeNvml:
    class NVMLError_Timeout(Exception):
        pass

    nvmlEventTypeXidCriticalError = 8

    def __init__(self):
        self.events: queue.Queue[SimpleNamespace | Exception] = queue.Queue()
        self.cleaned = threading.Event()
        self.register_error = False
        self.registered_uuid = None
        self.freed = False
        self.shutdown = False

    def nvmlInit(self):
        pass

    def nvmlDeviceGetHandleByUUID(self, uuid):
        self.registered_uuid = uuid
        return "handle"

    def nvmlDeviceGetIndex(self, handle):
        return 4

    def nvmlDeviceGetPciInfo(self, handle):
        return SimpleNamespace(busId=b"00000000:9A:00.0")

    def nvmlDeviceGetSupportedEventTypes(self, handle):
        return self.nvmlEventTypeXidCriticalError

    def nvmlEventSetCreate(self):
        return "event_set"

    def nvmlDeviceRegisterEvents(self, handle, event_type, event_set):
        if self.register_error:
            raise RuntimeError("registration failed")

    def nvmlEventSetWait(self, event_set, timeout):
        try:
            event = self.events.get(timeout=0.02)
        except queue.Empty:
            raise self.NVMLError_Timeout() from None
        if isinstance(event, Exception):
            raise event
        return event

    def nvmlEventSetFree(self, event_set):
        self.freed = True

    def nvmlShutdown(self):
        self.shutdown = True
        self.cleaned.set()


@pytest.fixture
def nvml(monkeypatch):
    fake = FakeNvml()
    monkeypatch.setattr(xid, "nvml", fake)
    return fake


@pytest.mark.parametrize(
    ("setting", "expected"), [(None, "fail"), ("log", "log"), ("off", "off")]
)
def test_monitor_mode_default_and_overrides(monkeypatch, setting, expected):
    if setting is None:
        monkeypatch.delenv("VLLM_XID_MONITOR", raising=False)
    else:
        monkeypatch.setenv("VLLM_XID_MONITOR", setting)
    assert envs.environment_variables["VLLM_XID_MONITOR"]() == expected


def test_report_event_for_actual_cuda_uuid_and_stop(nvml, monkeypatch, caplog):
    exit_codes: list[int] = []
    monkeypatch.setattr(xid.os, "_exit", exit_codes.append)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(uuid="device-uuid"),
    )
    with caplog.at_level(logging.INFO, logger=xid.logger.name):
        monitor = xid.start_xid_monitor(torch.device("cuda:0"), "log")
        assert monitor is not None
        nvml.events.put(SimpleNamespace(eventType=8, eventData=79))
        for _ in range(100):
            if "Xid=79" in caplog.text:
                break
            threading.Event().wait(0.01)
        monitor.stop()

    assert nvml.registered_uuid == "GPU-device-uuid"
    assert "Xid=79 GPU=4 UUID=GPU-device-uuid PCI=00000000:9A:00.0" in caplog.text
    assert exit_codes == []
    assert nvml.freed and nvml.shutdown


@pytest.mark.parametrize(
    ("event", "expected_code"),
    [
        (SimpleNamespace(eventType=8, eventData=13), xid.XID_EXIT_CODE),
        (SimpleNamespace(eventType=8, eventData=31), xid.XID_EXIT_CODE),
        (SimpleNamespace(eventType=8, eventData=79), xid.XID_EXIT_CODE),
        (SimpleNamespace(eventType=8, eventData=119), xid.XID_EXIT_CODE),
        (RuntimeError("GPU is lost"), xid.MONITOR_ERROR_EXIT_CODE),
    ],
)
def test_fail_mode_exits_worker_on_xid_or_monitor_error(
    nvml, monkeypatch, event, expected_code
):
    exit_codes: list[int] = []
    monkeypatch.setattr(xid.os, "_exit", exit_codes.append)
    monitor = xid.XidMonitor("device-uuid", fail_on_xid=True)
    monitor.start()
    nvml.events.put(event)

    assert nvml.cleaned.wait(2)
    monitor.stop()
    assert exit_codes == [expected_code]
    assert nvml.freed and nvml.shutdown


@pytest.mark.parametrize("code", [45, 63, 92, 93, 154, 999])
def test_fail_mode_logs_nonfatal_xid_without_exiting(nvml, monkeypatch, caplog, code):
    exit_codes: list[int] = []
    monkeypatch.setattr(xid.os, "_exit", exit_codes.append)
    with caplog.at_level(logging.INFO, logger=xid.logger.name):
        monitor = xid.XidMonitor("device-uuid", fail_on_xid=True)
        monitor.start()
        nvml.events.put(SimpleNamespace(eventType=8, eventData=code))
        for _ in range(100):
            if f"Xid={code} " in caplog.text:
                break
            threading.Event().wait(0.01)
        assert monitor.thread is not None and monitor.thread.is_alive()
        monitor.stop()

    assert f"Xid={code} " in caplog.text
    assert exit_codes == []
    assert nvml.freed and nvml.shutdown


@pytest.mark.parametrize("mode", ["log", "fail"])
def test_registration_failure_is_visible_and_releases_nvml(
    nvml, monkeypatch, caplog, mode
):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(uuid="device-uuid"),
    )
    nvml.register_error = True
    with caplog.at_level(logging.ERROR, logger=xid.logger.name):
        if mode == "fail":
            with pytest.raises(RuntimeError, match="registration failed"):
                xid.start_xid_monitor(torch.device("cuda:0"), mode)
        else:
            assert xid.start_xid_monitor(torch.device("cuda:0"), mode) is None

    assert "Unable to start Xid monitoring" in caplog.text
    assert nvml.freed and nvml.shutdown


def _worker_exits_after_xid():
    fake = FakeNvml()
    xid.nvml = fake
    fake.events.put(SimpleNamespace(eventType=8, eventData=79))
    monitor = xid.XidMonitor("device-uuid", fail_on_xid=True)
    monitor.start()
    assert monitor.thread is not None
    monitor.thread.join(timeout=5)
    os._exit(99)


def test_fail_mode_really_terminates_worker_process():
    proc = multiprocessing.get_context("spawn").Process(target=_worker_exits_after_xid)
    proc.start()
    proc.join(timeout=20)
    if proc.is_alive():
        proc.kill()
        proc.join()
        pytest.fail("Worker did not terminate after receiving Xid")
    assert proc.exitcode == xid.XID_EXIT_CODE


@pytest.mark.parametrize("mode", ["off", "log", "fail"])
def test_worker_starts_monitor_for_its_cuda_device(monkeypatch, mode):
    from vllm.v1.worker import gpu_worker

    class StopBeforeModelSetup(Exception):
        pass

    def stop_after_monitor(dtype):
        raise StopBeforeModelSetup

    started = []
    monkeypatch.setattr(
        xid, "start_xid_monitor", lambda device, mode: started.append((device, mode))
    )
    monkeypatch.setattr(gpu_worker, "envs", SimpleNamespace(VLLM_XID_MONITOR=mode))
    monkeypatch.setattr(
        gpu_worker,
        "current_platform",
        SimpleNamespace(
            logical_device_id_to_visible_device_id=lambda rank: 1,
            is_cuda=lambda: True,
            check_if_supports_dtype=stop_after_monitor,
        ),
    )
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 2)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda device: None)
    worker = SimpleNamespace(
        device_config=SimpleNamespace(device_type="cuda"),
        parallel_config=SimpleNamespace(
            distributed_executor_backend="external_launcher",
            data_parallel_backend="mp",
            nnodes_within_dp=1,
            assigned_physical_gpu_ids=None,
        ),
        local_rank=0,
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        xid_monitor=None,
    )

    init_device = getattr(gpu_worker.Worker.init_device, "__wrapped__", None)
    assert init_device is not None
    with pytest.raises(StopBeforeModelSetup):
        init_device(worker)

    assert started == ([] if mode == "off" else [(torch.device("cuda:1"), mode)])
