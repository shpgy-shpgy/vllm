# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GDNAttentionMetadataBuilder.build() — specifically the
reclassification of non-spec decodes as prefills when spec decodes exist.
Covers the fix for https://github.com/vllm-project/vllm/issues/34845.
"""

from dataclasses import dataclass

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
    plan_flashinfer_checkpoints,
)
from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor
from vllm.v1.kv_cache_interface import MambaSpec

BLOCK_SIZE = 16
DEVICE = torch.device("cpu")


@dataclass
class GDNBuildTestCase:
    """Specification for a GDN metadata builder classification test."""

    seq_lens: list[int]
    query_lens: list[int]
    num_decode_draft_tokens: list[int] | None  # None = no spec config
    num_speculative_tokens: int
    expected_num_decodes: int
    expected_num_prefills: int
    expected_num_prefill_tokens: int
    expected_num_spec_decodes: int


GDN_BUILD_TEST_CASES = {
    # The original #34845 crash: non-spec query_len=1 + spec decode
    "mixed_decode_and_spec_decode": GDNBuildTestCase(
        seq_lens=[65, 20],
        query_lens=[1, 3],
        num_decode_draft_tokens=[-1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=1,
        expected_num_prefill_tokens=1,
        expected_num_spec_decodes=1,
    ),
    # All requests are spec decodes — no reclassification needed
    "pure_spec_decode": GDNBuildTestCase(
        seq_lens=[50, 30],
        query_lens=[3, 3],
        num_decode_draft_tokens=[2, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=2,
    ),
    # Padded (CUDA graph) sequences trail the spec decodes
    "pure_spec_decode_with_padding": GDNBuildTestCase(
        seq_lens=[50, 30, 16],
        query_lens=[3, 3, 0],
        num_decode_draft_tokens=[2, 2, -1],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=2,
    ),
    # No speculative config at all — standard decode path
    "pure_regular_decode": GDNBuildTestCase(
        seq_lens=[40, 30, 20],
        query_lens=[1, 1, 1],
        num_decode_draft_tokens=None,
        num_speculative_tokens=0,
        expected_num_decodes=3,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=0,
    ),
    # No speculative config, decode alongside prefill
    "regular_decode_with_prefill": GDNBuildTestCase(
        seq_lens=[40, 100],
        query_lens=[1, 50],
        num_decode_draft_tokens=None,
        num_speculative_tokens=0,
        expected_num_decodes=1,
        expected_num_prefills=1,
        expected_num_prefill_tokens=50,
        expected_num_spec_decodes=0,
    ),
    # Multi-token prefill alongside spec decode — no decode to reclassify
    "spec_decode_with_real_prefill": GDNBuildTestCase(
        seq_lens=[100, 20],
        query_lens=[50, 3],
        num_decode_draft_tokens=[-1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=1,
        expected_num_prefill_tokens=50,
        expected_num_spec_decodes=1,
    ),
    # All three types in one batch — decode gets reclassified
    "prefill_decode_and_spec_decode": GDNBuildTestCase(
        seq_lens=[100, 65, 20],
        query_lens=[50, 1, 3],
        num_decode_draft_tokens=[-1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=2,
        expected_num_prefill_tokens=51,
        expected_num_spec_decodes=1,
    ),
    # Multiple non-spec query_len=1 requests all reclassified
    "multiple_decodes_reclassified": GDNBuildTestCase(
        seq_lens=[40, 50, 60, 20],
        query_lens=[1, 1, 1, 3],
        num_decode_draft_tokens=[-1, -1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=3,
        expected_num_prefill_tokens=3,
        expected_num_spec_decodes=1,
    ),
    # Zero-length padded sequence excluded from counts
    "zero_length_padding_with_spec": GDNBuildTestCase(
        seq_lens=[16, 65, 20],
        query_lens=[0, 1, 3],
        num_decode_draft_tokens=[-1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=1,
        expected_num_prefill_tokens=1,
        expected_num_spec_decodes=1,
    ),
}


def _create_gdn_builder(
    num_speculative_tokens: int = 0,
    full_cuda_graph: bool = False,
    adaptive_verification: bool = False,
) -> GDNAttentionMetadataBuilder:
    """Create a GDNAttentionMetadataBuilder with minimal config."""
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=BLOCK_SIZE,
    )
    vllm_config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_AND_PIECEWISE if full_cuda_graph else CUDAGraphMode.NONE
    )
    if num_speculative_tokens > 0:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=num_speculative_tokens,
            enable_adaptive_verification=adaptive_verification,
        )
    mamba_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    return GDNAttentionMetadataBuilder(
        kv_cache_spec=mamba_spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )


def _build(
    builder: GDNAttentionMetadataBuilder,
    batch_spec: BatchSpec,
    num_decode_draft_tokens: list[int] | None = None,
    block_table: torch.Tensor | None = None,
) -> GDNAttentionMetadata:
    """Build GDN attention metadata, optionally with spec-decode kwargs."""
    common = create_common_attn_metadata(batch_spec, BLOCK_SIZE, DEVICE)
    if block_table is not None:
        common = common.replace(block_table_tensor=block_table)
    kwargs: dict = {}
    if num_decode_draft_tokens is not None:
        kwargs["num_decode_draft_tokens_cpu"] = torch.tensor(
            num_decode_draft_tokens, dtype=torch.int32
        )
        kwargs["num_accepted_tokens"] = torch.ones(
            batch_spec.batch_size, dtype=torch.int32, device=DEVICE
        )
    return builder.build(common_prefix_len=0, common_attn_metadata=common, **kwargs)


@pytest.mark.parametrize(
    "test_case", GDN_BUILD_TEST_CASES.values(), ids=GDN_BUILD_TEST_CASES.keys()
)
def test_gdn_build_classification(test_case: GDNBuildTestCase):
    """Test that GDN metadata builder classifies requests correctly."""
    builder = _create_gdn_builder(test_case.num_speculative_tokens)
    batch = BatchSpec(seq_lens=test_case.seq_lens, query_lens=test_case.query_lens)
    meta = _build(builder, batch, test_case.num_decode_draft_tokens)

    assert meta.num_decodes == test_case.expected_num_decodes
    assert meta.num_prefills == test_case.expected_num_prefills
    assert meta.num_prefill_tokens == test_case.expected_num_prefill_tokens
    assert meta.num_spec_decodes == test_case.expected_num_spec_decodes
    if meta.spec_state_indices_tensor is not None:
        assert len(meta.spec_state_indices_tensor) == meta.num_spec_decodes


@pytest.mark.parametrize("mamba_cache_mode", ["none", "align"])
@pytest.mark.parametrize("full_cuda_graph", [False, True])
@pytest.mark.parametrize(
    "test_case", GDN_BUILD_TEST_CASES.values(), ids=GDN_BUILD_TEST_CASES.keys()
)
def test_update_block_table_matches_build(
    test_case: GDNBuildTestCase, full_cuda_graph: bool, mamba_cache_mode: str
):
    """update_block_table() on another group's metadata matches build()."""
    batch = BatchSpec(seq_lens=test_case.seq_lens, query_lens=test_case.query_lens)
    src, dst, ref = (
        _create_gdn_builder(test_case.num_speculative_tokens, full_cuda_graph)
        for _ in range(3)
    )
    for builder in (src, dst, ref):
        builder.vllm_config.cache_config.mamba_cache_mode = mamba_cache_mode
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    if mamba_cache_mode == "align":
        # MRV2 precomputes these for every Mamba group each step.
        dst.mamba_aligned_state_indices = ref.mamba_aligned_state_indices = (
            mamba_get_block_table_tensor(
                common.block_table_tensor, common.seq_lens, ref.kv_cache_spec, "align"
            )
        )
    draft_tokens = test_case.num_decode_draft_tokens
    expected = _build(ref, batch, draft_tokens, common.block_table_tensor)
    source = _build(src, batch, draft_tokens)
    fields = (
        "spec_state_indices_tensor",
        "non_spec_state_indices_tensor",
        "prefill_state_indices",
    )
    source_indices = [getattr(source, f) for f in fields]
    source_indices = [t if t is None else t.clone() for t in source_indices]
    meta = dst.update_block_table(
        source, common.block_table_tensor, common.slot_mapping
    )

    for field, source_index in zip(fields, source_indices):
        actual = getattr(meta, field)
        torch.testing.assert_close(actual, getattr(expected, field))
        # The source group's indices are untouched.
        torch.testing.assert_close(getattr(source, field), source_index)
        # FULL graph state indices land in this group's own buffers.
        if full_cuda_graph and meta.num_prefills == 0 and actual is not None:
            assert actual.data_ptr() == getattr(dst, field).data_ptr()


def test_has_initial_state_after_reclassification():
    """After reclassification, num_prefills > 0 so the prefill kernel path
    should compute has_initial_state. For the reclassified request with
    context_lens > 0, the corresponding entry must be True."""
    builder = _create_gdn_builder(num_speculative_tokens=2)
    batch = BatchSpec(seq_lens=[65, 20], query_lens=[1, 3])
    meta = _build(builder, batch, num_decode_draft_tokens=[-1, 2])

    assert meta.num_prefills > 0, "reclassification should produce prefills"
    assert meta.has_initial_state is not None
    # req0 has context_lens = 65 - 1 = 64 > 0, so has_initial_state[0] = True
    assert meta.has_initial_state[0].item() is True


def test_full_cudagraph_spec_metadata_uses_request_count():
    """FULL cudagraph token padding must not pad request-indexed metadata."""
    num_speculative_tokens = 3
    builder = _create_gdn_builder(
        num_speculative_tokens=num_speculative_tokens,
        full_cuda_graph=True,
    )
    batch = BatchSpec(seq_lens=[80, 96], query_lens=[4, 4])
    meta = _build(builder, batch, num_decode_draft_tokens=[3, 3])

    assert meta.num_spec_decodes == batch.batch_size
    assert meta.num_spec_decode_tokens == batch.compute_num_tokens()
    assert meta.spec_state_indices_tensor is not None
    assert meta.spec_state_indices_tensor.shape == (
        batch.batch_size,
        num_speculative_tokens + 1,
    )
    assert meta.spec_sequence_masks is not None
    assert meta.spec_sequence_masks.shape == (batch.batch_size,)
    assert meta.spec_query_start_loc is not None
    assert meta.spec_query_start_loc.shape == (batch.batch_size + 1,)
    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens.shape == (batch.batch_size,)


@pytest.mark.parametrize("num_speculative_tokens", [3, 15])
def test_adaptive_verification_uses_device_query_boundaries(
    num_speculative_tokens: int,
):
    """GDN keeps the CPU batch plan while executing the GPU's ragged plan."""
    builder = _create_gdn_builder(
        num_speculative_tokens=num_speculative_tokens,
        adaptive_verification=True,
    )
    batch = BatchSpec(seq_lens=[80, 96, 112], query_lens=[3, 3, 3])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)
    device_query_start_loc = torch.tensor([0, 1, 5, 9], dtype=torch.int32)
    common = common.replace(query_start_loc=device_query_start_loc)

    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.ones(3, dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([2, 2, 2], dtype=torch.int32),
    )

    assert GDNAttentionBackend.supports_device_cpu_query_lens_mismatch()
    assert (
        builder.get_varlen_cudagraph_max_query_len(
            builder.vllm_config, builder.kv_cache_spec
        )
        == num_speculative_tokens + 1
    )
    torch.testing.assert_close(meta.spec_query_start_loc, device_query_start_loc)
    assert meta.num_spec_decode_tokens == 9
    assert meta.num_spec_decodes == 3
    assert meta.uniform_spec_sequence_length is None


def test_adaptive_cudagraph_capture_uses_spec_decode_path():
    """A varlen graph captured as one-token rows must replay multi-token rows."""
    builder = _create_gdn_builder(
        num_speculative_tokens=3,
        full_cuda_graph=True,
        adaptive_verification=True,
    )
    # Varlen graph capture maximizes the request count, so a four-token graph
    # is captured as four one-token dummy rows. At replay it may instead hold
    # one four-token speculative row. Capture must therefore freeze the
    # speculative path, whose padded rows can also process one-token decodes.
    batch = BatchSpec(seq_lens=[1, 1, 1, 1], query_lens=[1, 1, 1, 1])
    common = create_common_attn_metadata(batch, BLOCK_SIZE, DEVICE)

    meta = builder.build_for_cudagraph_capture(common)

    assert meta.num_spec_decodes == 4
    assert meta.num_decodes == 0
    assert meta.spec_query_start_loc is not None
    assert meta.spec_sequence_masks_cpu is not None
    assert meta.spec_sequence_masks_cpu.device.type == "cpu"
    torch.testing.assert_close(meta.spec_query_start_loc, common.query_start_loc)


def _build_non_spec(
    batch: BatchSpec,
    is_prefilling: list[bool] | None,
    full_cuda_graph: bool = False,
):
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, DEVICE, arange_block_indices=True
    ).replace(
        is_prefilling=None
        if is_prefilling is None
        else torch.tensor(is_prefilling, dtype=torch.bool)
    )
    builder = _create_gdn_builder(full_cuda_graph=full_cuda_graph)
    return builder, common, builder.build(0, common)


@pytest.mark.parametrize(
    ("prefill_ends", "expected"),
    [([384, 256], True), ([64, 256], False), ([64, 128], False)],
)
def test_indexed_prefill_proves_all_initial_states_on_cpu(prefill_ends, expected):
    batch = BatchSpec(seq_lens=[100, *prefill_ends], query_lens=[1, 64, 128])
    builder, common, _ = _build_non_spec(batch, [False, True, True])
    builder.gdn_prefill_backend = "flashinfer"
    metadata = builder.build(0, common)

    assert metadata.prefill_all_have_initial_state is expected
    assert metadata.prefill_has_initial_state.tolist() == [
        end > query_len for end, query_len in zip(prefill_ends, [64, 128])
    ]


def test_indexed_prefill_keeps_zeroing_with_speculation():
    batch = BatchSpec(seq_lens=[100, 384], query_lens=[1, 64])
    builder, common, _ = _build_non_spec(batch, [False, True])
    builder.gdn_prefill_backend = "flashinfer"
    builder.num_spec = 1

    assert not builder.build(0, common).prefill_all_have_initial_state


@pytest.mark.parametrize("full_cuda_graph", [False, True])
def test_precomputed_state_indices_and_fallback(full_cuda_graph: bool):
    batch = BatchSpec(seq_lens=[40, 30, 20], query_lens=[1, 1, 1])
    builder, common, baseline = _build_non_spec(
        batch, [False, False, False], full_cuda_graph
    )
    assert baseline.non_spec_state_indices_tensor is not None
    baseline_indices = baseline.non_spec_state_indices_tensor.clone()
    precomputed = torch.tensor([[17], [23], [42]], dtype=torch.int32)
    builder._precomputed_aligned_state_indices = precomputed

    fused = builder.build(0, common)
    assert torch.equal(fused.non_spec_state_indices_tensor, precomputed[:, 0])
    assert builder._precomputed_aligned_state_indices is None

    builder._precomputed_aligned_state_indices = None
    fallback = builder.build(0, common)
    assert torch.equal(fallback.non_spec_state_indices_tensor, baseline_indices)


def test_direct_state_indices_are_consumed_once():
    batch = BatchSpec(seq_lens=[40, 30, 20], query_lens=[1, 1, 1])
    builder, common, baseline = _build_non_spec(batch, [False] * 3, True)
    assert baseline.non_spec_state_indices_tensor is not None
    baseline_indices = baseline.non_spec_state_indices_tensor.clone()
    expected = torch.tensor([17, 23, 42], dtype=torch.int32)
    builder.non_spec_state_indices_tensor[:3].copy_(expected)
    builder._precomputed_aligned_state_indices = builder.non_spec_state_indices_tensor[
        :3, None
    ]
    builder._precomputed_aligned_indices_direct = True

    fused = builder.build(0, common)
    assert torch.equal(fused.non_spec_state_indices_tensor, expected)
    assert builder._precomputed_aligned_state_indices is None
    assert not builder._precomputed_aligned_indices_direct

    fallback = builder.build(0, common)
    assert torch.equal(fallback.non_spec_state_indices_tensor, baseline_indices)


@pytest.mark.parametrize(
    ("seq_len", "query_len", "is_prefilling", "num_prefills"),
    [
        pytest.param(1, 1, True, 1, id="first-chunk"),
        pytest.param(65, 1, True, 0, id="resumed-chunk"),
        pytest.param(0, 0, True, 0, id="padding"),
        pytest.param(1, 1, None, 0, id="missing-prefill-flag"),
    ],
)
def test_one_token_chunk_classification(
    seq_len: int,
    query_len: int,
    is_prefilling: bool | None,
    num_prefills: int,
):
    """Only a real first chunk with a prefill flag needs state initialization."""
    _, _, meta = _build_non_spec(
        BatchSpec(seq_lens=[100, seq_len], query_lens=[1, query_len]),
        is_prefilling=None if is_prefilling is None else [False, is_prefilling],
    )

    assert meta.num_prefills == num_prefills
    assert meta.num_decodes == 2 - num_prefills
    assert meta.num_prefill_tokens == num_prefills
    assert meta.num_decode_tokens == 1 + query_len - num_prefills
    if num_prefills:
        assert meta.has_initial_state is not None
        assert meta.has_initial_state.tolist() == [True, False]
    else:
        assert meta.has_initial_state is None


@pytest.mark.parametrize("batch_size", [64, 65])
@pytest.mark.parametrize(
    "seq_len,is_prefilling,num_prefills",
    [(100, False, 0), (65, True, 0), (1, True, 1)],
)
def test_one_token_chunk_classification_at_batch_boundary(
    batch_size, seq_len, is_prefilling, num_prefills
):
    """Both small and large batches preserve stateless-first-token handling."""
    batch = BatchSpec(
        seq_lens=[100] * (batch_size - 1) + [seq_len],
        query_lens=[1] * batch_size,
    )
    _, _, meta = _build_non_spec(batch, [False] * (batch_size - 1) + [is_prefilling])

    assert (meta.num_decodes, meta.num_prefills) == (
        batch_size - num_prefills,
        num_prefills,
    )
    if num_prefills:
        assert meta.has_initial_state is not None
        assert not meta.has_initial_state[-1].item()


def test_one_token_first_chunk_excludes_padding():
    """Padded rows must not enter the first-token prefill region."""
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[100, 1, 0, 0], query_lens=[1, 1, 0, 0]),
        BLOCK_SIZE,
        DEVICE,
        arange_block_indices=True,
    ).replace(
        is_prefilling=torch.tensor([False, True, False, False], dtype=torch.bool),
        num_actual_tokens=4,
    )
    meta = _create_gdn_builder().build(0, common)

    assert meta.num_decodes == 1
    assert meta.num_prefills == 1
    assert meta.num_decode_tokens == 1
    assert meta.num_prefill_tokens == 1


def test_single_first_token_masks_existing_state():
    """A lone first token must initialize its state even without decode peers."""
    _, _, meta = _build_non_spec(
        BatchSpec(seq_lens=[1], query_lens=[1]), is_prefilling=[True]
    )

    assert meta.num_decodes == 0
    assert meta.num_prefills == 1
    assert meta.has_initial_state is not None
    assert meta.has_initial_state.tolist() == [False]


def test_first_token_and_long_prefill_exclude_padding():
    """A mixed batch must initialize the first token and ignore padded rows."""
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[100, 1, 20, 0, 0], query_lens=[1, 1, 20, 0, 0]),
        BLOCK_SIZE,
        DEVICE,
        arange_block_indices=True,
    ).replace(
        is_prefilling=torch.tensor([False, True, True, False, False]),
        num_actual_tokens=24,
    )
    meta = _create_gdn_builder().build(0, common)

    assert (meta.num_decodes, meta.num_prefills) == (1, 2)
    assert (meta.num_decode_tokens, meta.num_prefill_tokens) == (1, 21)
    assert meta.has_initial_state is not None
    assert meta.has_initial_state[:3].tolist() == [True, False, False]


@pytest.mark.parametrize("is_prefilling", [None, [False, False, False, False]])
def test_padded_decode_batch_stays_decode_only(is_prefilling):
    """Padded graph rows must retain the decode batch's padded token count."""
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[100, 90, 0, 0], query_lens=[1, 1, 0, 0]),
        BLOCK_SIZE,
        DEVICE,
        arange_block_indices=True,
    ).replace(
        is_prefilling=None if is_prefilling is None else torch.tensor(is_prefilling),
        num_actual_tokens=4,
    )
    meta = _create_gdn_builder(full_cuda_graph=True).build(0, common)

    assert (meta.num_decodes, meta.num_prefills) == (4, 0)
    assert (meta.num_decode_tokens, meta.num_prefill_tokens) == (4, 0)
    assert meta.has_initial_state is None


def test_cudagraph_capture_batch_stays_decode_only():
    """Capture dummy rows have no history, but must remain decodes."""
    batch = BatchSpec(seq_lens=[1] * 4, query_lens=[1] * 4)
    builder, common, _ = _build_non_spec(batch, [False] * 4, full_cuda_graph=True)
    meta = builder.build_for_cudagraph_capture(common)

    assert meta.num_prefills == 0
    assert meta.num_decodes == 4
    assert meta.has_initial_state is None
    staged = meta.non_spec_state_indices_tensor
    assert staged is not None
    assert staged.data_ptr() == builder.non_spec_state_indices_tensor.data_ptr()
    torch.testing.assert_close(staged, common.block_table_tensor[:, 0])


def _create_checkpoint_builder_and_batch(
    num_spec: int, prefix_match_unit: int | None = 16, checkpoint_alignment: int = 16
) -> tuple[GDNAttentionMetadataBuilder, CommonAttentionMetadata, dict]:
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=BLOCK_SIZE,
    )
    if num_spec > 0:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=num_spec,
        )
    vllm_config.cache_config.mamba_cache_mode = "align"
    vllm_config.cache_config.prefix_match_unit = prefix_match_unit
    mamba_spec = MambaSpec(
        block_size=64,
        shapes=MambaStateShapeCalculator.gated_delta_net_state_shape(
            1, 1, 1, 4, 4, 4, num_spec
        ),
        dtypes=(torch.float16, torch.float32),
        mamba_cache_mode="align",
        num_speculative_blocks=num_spec,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=checkpoint_alignment,
    )
    builder = GDNAttentionMetadataBuilder(
        kv_cache_spec=mamba_spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )
    vllm_config.cache_config.hash_block_size = prefix_match_unit or 64
    vllm_config.cache_config.cache_hit_alignment_tokens = prefix_match_unit or 64
    batch = BatchSpec(
        seq_lens=[65, 100, 100], query_lens=[3 if num_spec else 1, 100, 99]
    )
    common = create_common_attn_metadata(batch, 64, DEVICE, arange_block_indices=True)
    table = common.block_table_tensor + 1
    if num_spec:
        table = torch.cat([table, torch.zeros(3, num_spec, dtype=table.dtype)], dim=1)
    common = common.replace(block_table_tensor=table)
    kwargs = {}
    if num_spec:
        kwargs = dict(
            num_decode_draft_tokens_cpu=torch.tensor([2, -1, -1], dtype=torch.int32),
            num_accepted_tokens=torch.ones(3, dtype=torch.int32),
        )
    return builder, common, kwargs


@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize(
    "prefix_match_unit, expected_offset", [(None, 64), (16, 96), (8, 96)]
)
def test_checkpoint_metadata_preserves_non_spec_order(
    num_spec, prefix_match_unit, expected_offset
):
    """Only eligible non-spec rows get a checkpoint in their reserved page."""
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    builder, common, kwargs = _create_checkpoint_builder_and_batch(
        num_spec, prefix_match_unit
    )
    actual = builder.build(0, common, **kwargs)
    assert actual.checkpoint is not None
    offsets = [expected_offset, 0] if num_spec else [0, expected_offset, 0]
    slots = [common.block_table_tensor[1, 0].item(), NULL_BLOCK_ID]
    if not num_spec:
        slots.insert(0, NULL_BLOCK_ID)
    torch.testing.assert_close(
        actual.checkpoint.checkpoint_offsets, torch.tensor(offsets, dtype=torch.int32)
    )
    torch.testing.assert_close(
        actual.checkpoint.state_indices, torch.tensor(slots, dtype=torch.int32)
    )


@pytest.mark.parametrize("num_spec", [0, 3])
def test_update_block_table_regathers_checkpoint(num_spec):
    """Checkpoint pages come from the target group's block table, not the
    source group's (otherwise the target group's checkpoint page is never
    written while the prefix cache treats it as valid)."""
    src, common, kwargs = _create_checkpoint_builder_and_batch(num_spec)
    dst, _, _ = _create_checkpoint_builder_and_batch(num_spec)
    ref, _, _ = _create_checkpoint_builder_and_batch(num_spec)
    other_table = common.block_table_tensor + 100
    other = common.replace(block_table_tensor=other_table)
    dst.mamba_aligned_state_indices = mamba_get_block_table_tensor(
        other_table, other.seq_lens, dst.kv_cache_spec, "align"
    )

    source = src.build(0, common, **kwargs)
    expected = ref.build(0, other, **kwargs)
    actual = dst.update_block_table(source, other_table, other.slot_mapping)

    assert source.checkpoint is not None and expected.checkpoint is not None
    assert actual.checkpoint is not None
    torch.testing.assert_close(
        actual.checkpoint.state_indices, expected.checkpoint.state_indices
    )
    torch.testing.assert_close(
        actual.checkpoint.checkpoint_offsets, expected.checkpoint.checkpoint_offsets
    )
    assert not torch.equal(
        actual.checkpoint.state_indices, source.checkpoint.state_indices
    )


@pytest.mark.parametrize("num_spec", [0, 3])
def test_flashinfer_exports_prefill_rows_at_original_conv_offsets(num_spec):
    builder, common, kwargs = _create_checkpoint_builder_and_batch(
        num_spec, prefix_match_unit=64, checkpoint_alignment=64
    )
    if builder.gdn_prefill_backend != "flashinfer":
        pytest.skip("requires the FlashInfer GDN backend")
    meta = builder.build(0, common, **kwargs)

    assert meta.checkpoint is not None
    assert meta.checkpoint.request_rows is not None
    assert meta.checkpoint.request_rows.tolist() == [1, 2]
    assert meta.checkpoint.offsets == [64, 0]
    plan = meta.flashinfer_checkpoint_plan
    assert plan is not None
    assert plan.source_rows.tolist() == [64 if num_spec else 65, 0, 0, 0]
    assert plan.cu_starts.tolist() == [0, 1, 2]
    assert plan.states.shape == (2, 1, 4, 4)
    assert plan.state_len == 3
    assert meta.prefill_query_start_loc is not None
    assert meta.prefill_query_start_loc.tolist() == [0, 100, 199]


def test_plan_flashinfer_checkpoints_selects_the_state_at_each_offset():
    """Each checkpoint row maps to the state FlashInfer emits at its offset.

    The leading decode row is not in the prefill kernel and never checkpoints;
    the 50-token prefill is shorter than the stride and emits no states.
    """
    every_n_tokens, cu_starts, rows = plan_flashinfer_checkpoints(
        offsets=[0, 128, 0, 192], query_lens=[200, 50, 300]
    )

    assert every_n_tokens == 64
    assert cu_starts == [0, 3, 3, 7]
    # Row 1: state after 128 tokens of the first prefill. Row 3: after 192
    # tokens of the third prefill, whose states start at index 3.
    assert rows == [0, 1, 0, 5]


@pytest.mark.parametrize("backend", ["flashinfer", "triton"])
@pytest.mark.parametrize(
    "seq_lens,query_lens,expected_starts",
    [
        ([10, 20], [1, 1], None),
        ([9, 15], [9, 7], [0, 9, 16]),
        ([10, 20, 9, 15], [1, 1, 9, 7], [0, 9, 16]),
    ],
)
def test_prefill_metadata_matches_backend_requirements(
    backend, seq_lens, query_lens, expected_starts, monkeypatch
):
    """Reuse FlashInfer offsets; retain FLA chunk indices on the Triton path."""
    builder = _create_gdn_builder()
    builder.gdn_prefill_backend = backend
    if backend == "flashinfer":

        def unexpected_chunk_metadata(*args, **kwargs):
            pytest.fail("FlashInfer must not build unused FLA chunk metadata")

        monkeypatch.setattr(builder, "_build_chunk_metadata", unexpected_chunk_metadata)
    meta = _build(builder, BatchSpec(seq_lens=seq_lens, query_lens=query_lens))
    if expected_starts is None:
        assert meta.prefill_query_start_loc is None
        assert meta.chunk_indices is None and meta.chunk_offsets is None
        return
    starts = meta.prefill_query_start_loc
    assert starts is not None and starts.tolist() == expected_starts
    if backend == "flashinfer":
        assert starts.dtype == torch.int64
        assert starts.to(torch.int64).data_ptr() == starts.data_ptr()
        assert meta.chunk_indices is None and meta.chunk_offsets is None
    else:
        assert starts.dtype == torch.int32
        assert meta.chunk_indices is not None and meta.chunk_offsets is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("block_size", [16, 320, 560])
@pytest.mark.parametrize("num_requests", [0, 1, 4, 16, 64, 65, 256])
@pytest.mark.parametrize("num_speculative_blocks", [0, 2])
@pytest.mark.parametrize("strided", [False, True])
def test_aligned_state_indices_match_cpu_and_replay(
    block_size, num_requests, num_speculative_blocks, strided
):
    """Preserve padded rows, block boundaries, strides and graph input updates."""
    from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

    spec = MambaSpec(
        block_size=block_size,
        shapes=((16, 128),),
        dtypes=(torch.bfloat16,),
        num_speculative_blocks=num_speculative_blocks,
    )
    lengths = torch.tensor(
        [0, 1, block_size - 1, block_size, block_size + 1, 2 * block_size],
        device="cuda",
        dtype=torch.int32,
    ).repeat((2 * num_requests + 5) // 6)[: 2 * num_requests]
    lengths = lengths[::2] if strided else lengths[:num_requests]
    table = torch.arange(
        (num_requests + 3) * 128, device="cuda", dtype=torch.int32
    ).reshape(num_requests + 3, 128)
    if strided:
        table = table[:, ::2]

    def select(table, lengths):
        return mamba_get_block_table_tensor(table, lengths, spec, "align")

    torch.testing.assert_close(
        select(table, lengths).cpu(),
        select(table.cpu(), lengths.cpu()),
        rtol=0,
        atol=0,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = select(table, lengths)
    for increment in (1, block_size):
        lengths.add_(increment)
        graph.replay()
        torch.testing.assert_close(
            result.cpu(), select(table.cpu(), lengths.cpu()), rtol=0, atol=0
        )
    for mode in ("all", "none"):
        assert mamba_get_block_table_tensor(table, lengths, spec, mode) is table
