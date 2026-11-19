# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Monitor NVML Xid events for one CUDA worker's GPU."""

import os
import threading
from typing import Literal

import torch

from vllm.logger import init_logger
from vllm.utils.import_utils import import_pynvml

logger = init_logger(__name__)
nvml = import_pynvml()

XID_EXIT_CODE = 70
MONITOR_ERROR_EXIT_CODE = 71
FATAL_XIDS = frozenset(
    (13, 31, 32, 43, 46, 48, 62, 64, 79, 94, 95, 109, 110, 119, 120, 140, 143, 158)
)
_WAIT_MS = 500


class XidMonitor:
    def __init__(self, cuda_uuid: str, *, fail_on_xid: bool):
        self.uuid = cuda_uuid if cuda_uuid.startswith("GPU-") else f"GPU-{cuda_uuid}"
        self.fail_on_xid = fail_on_xid
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.event_set = None
        self.nvml_initialized = False

    def start(self) -> None:
        try:
            nvml.nvmlInit()
            self.nvml_initialized = True
            handle = nvml.nvmlDeviceGetHandleByUUID(self.uuid)
            index = nvml.nvmlDeviceGetIndex(handle)
            pci = nvml.nvmlDeviceGetPciInfo(handle).busId
            if isinstance(pci, bytes):
                pci = pci.decode("ascii", errors="replace")
            supported = nvml.nvmlDeviceGetSupportedEventTypes(handle)
            if not supported & nvml.nvmlEventTypeXidCriticalError:
                raise RuntimeError(f"GPU {index} does not support NVML Xid events")
            self.event_set = nvml.nvmlEventSetCreate()
            nvml.nvmlDeviceRegisterEvents(
                handle, nvml.nvmlEventTypeXidCriticalError, self.event_set
            )
            self.device_description = f"GPU={index} UUID={self.uuid} PCI={pci}"
            self.thread = threading.Thread(
                target=self._run, daemon=True, name="XidMonitor"
            )
            self.thread.start()
            logger.info("Monitoring NVML Xid events: %s", self.device_description)
        except Exception:
            self._cleanup()
            raise

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                logger.error("Xid monitor thread did not stop for %s", self.uuid)

    def _run(self) -> None:
        try:
            while not self.stop_event.is_set():
                try:
                    event = nvml.nvmlEventSetWait(self.event_set, _WAIT_MS)
                except nvml.NVMLError_Timeout:
                    continue
                if self.stop_event.is_set():
                    break
                if event.eventType & nvml.nvmlEventTypeXidCriticalError:
                    logger.error(
                        "NVIDIA Xid=%s %s; inspect the host kernel log for details",
                        event.eventData,
                        self.device_description,
                    )
                    if self.fail_on_xid and event.eventData in FATAL_XIDS:
                        logger.error(
                            "Exiting GPU worker after fatal Xid=%s", event.eventData
                        )
                        os._exit(XID_EXIT_CODE)
                        return
        except Exception:
            logger.exception("Xid monitor failed for %s", self.device_description)
            if self.fail_on_xid:
                os._exit(MONITOR_ERROR_EXIT_CODE)
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        if self.event_set is not None:
            try:
                nvml.nvmlEventSetFree(self.event_set)
            except Exception:
                logger.exception("Failed to free NVML Xid event set for %s", self.uuid)
            self.event_set = None
        if self.nvml_initialized:
            try:
                nvml.nvmlShutdown()
            except Exception:
                logger.exception("Failed to shut down NVML for Xid monitor")
            self.nvml_initialized = False


def start_xid_monitor(
    device: torch.device, mode: Literal["log", "fail"]
) -> XidMonitor | None:
    try:
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        monitor = XidMonitor(uuid, fail_on_xid=mode == "fail")
        monitor.start()
        return monitor
    except Exception:
        logger.exception("Unable to start Xid monitoring for CUDA device %s", device)
        if mode == "fail":
            raise
        return None
