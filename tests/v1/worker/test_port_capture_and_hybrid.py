# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.model_executor.layers import hybrid_nvfp4_lm_head
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
)
from vllm.v1.worker.gpu import hybrid_nvfp4
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


def test_hybrid_head_preparation_allows_batch_sharder(monkeypatch):
    monkeypatch.setenv("VLLM_HYBRID_NVFP4_LM_HEAD", "1")
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "has_device_capability", lambda _: True)
    prepare = MagicMock(return_value=False)
    monkeypatch.setattr(hybrid_nvfp4_lm_head, "prepare_hybrid_nvfp4_lm_head", prepare)
    head = SimpleNamespace(
        weight=object(),
        quant_method=UnquantizedEmbeddingMethod(),
        shard_indices=SimpleNamespace(num_added_elements_padded=0),
    )
    model = SimpleNamespace(
        lm_head=head, logits_processor=SimpleNamespace(logits_as_input=False)
    )
    runner = SimpleNamespace(batch_sharder=object(), get_model=lambda: model)

    assert hybrid_nvfp4.prepare(runner, SimpleNamespace()) == 0
    prepare.assert_called_once_with(head, candidates=128)


@pytest.mark.parametrize("matching_dtype", [True, False])
def test_encoder_graph_dtype_mismatch_uses_eager_without_corrupting_pixels(
    matching_dtype,
):
    manager = object.__new__(EncoderCudaGraphManager)
    manager.max_batch_size = 1
    manager.max_frames_per_batch = 1
    manager.graph_hits = manager.graph_misses = 0
    manager.config = EncoderCudaGraphConfig(
        modalities=["image"], buffer_keys=[], out_hidden_size=1
    )
    captured = torch.tensor([0, 0], dtype=torch.uint8)
    pixels = torch.tensor(
        [1, 2], dtype=torch.uint8 if matching_dtype else torch.float32
    )
    graph = MagicMock()
    graph_output = torch.tensor([3])
    eager_output = torch.tensor([4])
    manager.budget_graphs = {
        "default": {
            2: SimpleNamespace(
                input_buffers={"pixels": captured},
                output_buffer=graph_output,
                graph=graph,
            )
        }
    }
    manager.model = MagicMock()
    manager.model.prepare_encoder_cudagraph_replay_buffers.return_value = (
        EncoderCudaGraphReplayBuffers(values={"pixels": pixels})
    )
    manager.model.encoder_eager_forward.return_value = eager_output
    manager._get_item_specs = lambda _: [object()]
    mm_kwargs = {"pixels": pixels}

    result = manager._run_budget_graph(mm_kwargs, 2)

    if matching_dtype:
        assert result is graph_output
        torch.testing.assert_close(captured, pixels)
        graph.replay.assert_called_once()
        assert (manager.graph_hits, manager.graph_misses) == (1, 0)
    else:
        assert result is eager_output
        torch.testing.assert_close(captured, torch.zeros_like(captured))
        graph.replay.assert_not_called()
        manager.model.encoder_eager_forward.assert_called_once_with(
            mm_kwargs, path="default"
        )
        assert (manager.graph_hits, manager.graph_misses) == (0, 1)


def test_speculator_graph_forwards_stream_warmup(monkeypatch):
    manager = object.__new__(SpeculatorCudaGraphManager)
    capture = MagicMock()
    monkeypatch.setattr(CudaGraphManager, "capture", capture)
    warmup = lambda: None
    manager.capture(None, None, None, None, None, None, capture_stream_warmup=warmup)
    assert capture.call_args.args[2] is warmup


def test_speculator_prepares_mxfp6_for_each_capture_stream(monkeypatch):
    from vllm.model_executor.kernels.linear.mxfp6 import sm120

    warmup = MagicMock()
    monkeypatch.setattr(sm120, "warmup_sm120_stream", warmup)
    prefill, decode = MagicMock(), MagicMock()
    prefill.use_breakable_cg = False
    prefill.capture_token_counts.return_value = [1, 4, 8]
    decode.capture_token_counts.return_value = [1, 2]
    for manager in (prefill, decode):
        manager.capture.side_effect = lambda *args, **kwargs: kwargs[
            "capture_stream_warmup"
        ]()
    model = object()
    speculator = SimpleNamespace(
        last_token_indices=MagicMock(),
        idx_mapping=MagicMock(),
        model=model,
        prefill_cudagraph_manager=prefill,
        decode_cudagraph_manager=decode,
        on_prefill_begin=MagicMock(),
        on_prefill_end=MagicMock(),
        on_multi_step_decode_begin=MagicMock(),
        on_multi_step_decode_end=MagicMock(),
        max_num_reqs=8,
        num_speculative_steps=2,
        supports_decode_metadata_update=False,
        _prefill=MagicMock(),
        _generate_fused_drafts=MagicMock(),
        _generate_draft=MagicMock(),
        model_state=object(),
        target_input_buffers=object(),
        input_buffers=object(),
        block_tables=object(),
        target_attn_groups=object(),
        attn_groups=object(),
        kv_cache_config=object(),
    )

    TargetDependentARSpeculator.capture(speculator)

    assert warmup.call_args_list == [((model, [1, 4, 8]),), ((model, [1, 2]),)]
