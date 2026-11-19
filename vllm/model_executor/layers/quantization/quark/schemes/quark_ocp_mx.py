# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from fractions import Fraction

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import (
    MxFp4LinearKernel,
    MxFp6LinearKernel,
    Mxfp8LinearKernel,
    init_mxfp4_linear_kernel,
    init_mxfp6_linear_kernel,
    init_mxfp8_linear_kernel,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    expose_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.mxfp6_sm120_utils import (
    is_mxfp6_sm120_available,
    mxfp6_sm120_gemm,
    mxfp6_sm120_quantize_mxfp8_packed,
    pack_mxfp6_sm120_scales,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    _ACTIVATION_QUANT_KEY_MAP,
    _WEIGHT_QUANT_KEY_MAP,
    OCP_MX_BLOCK_SIZE,
    OCP_MX_UNPACKED_DTYPES,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp6E2M3Static,
    kMxfp6E3M2Static,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    ModelWeightParameter,
    PackedvLLMParameter,
)
from vllm.platforms import current_platform

from .quark_scheme import QuarkScheme

logger = init_logger(__name__)


class QuarkOCP_MX(QuarkScheme):
    ocp_mx_linear: MxFp6LinearKernel | MxFp4LinearKernel | Mxfp8LinearKernel
    supported_activation_quant_keys = [*_ACTIVATION_QUANT_KEY_MAP.values(), None]
    supported_weight_quant_keys = [*_WEIGHT_QUANT_KEY_MAP.values()]

    def __init__(
        self,
        weight_quant_key: QuantKey,
        activation_quant_key: QuantKey | None,
        scale_block_rows: int = 1,
    ):
        super().__init__(weight_quant_key, activation_quant_key)
        self.scale_block_rows = scale_block_rows
        self.weight_dtype = next(
            dtype
            for dtype, quant_key in _WEIGHT_QUANT_KEY_MAP.items()
            if quant_key == weight_quant_key
        )
        self.input_dtype = (
            next(
                dtype
                for dtype, quant_key in _ACTIVATION_QUANT_KEY_MAP.items()
                if quant_key == activation_quant_key
            )
            if activation_quant_key is not None
            else None
        )

        self.use_mxfp6_sm120 = False
        self.is_unpacked = self.weight_dtype in OCP_MX_UNPACKED_DTYPES

        if self.is_unpacked:
            self.packed_factor: int | Fraction = 1
        elif self.weight_dtype == "mxfp4":
            self.packed_factor = 2
        else:
            self.packed_factor = Fraction(numerator=8, denominator=6)

        if self.is_unpacked:
            # MXFP8 runs on the shared kernel abstraction, which picks a native
            # backend where one exists and emulates otherwise. The MXFP4/MXFP6
            # warnings below do not apply.
            return

        # This exact Quark configuration is the W6A8 format implemented by
        # the optional SM120 backend.  It must be selected before creating
        # the generic MXFP6 emulation kernel; otherwise every dense layer is
        # dequantized to a high-precision temporary during profiling.
        is_mxfp6_sm120_config = self._is_mxfp6_sm120_config()
        self.use_mxfp6_sm120 = is_mxfp6_sm120_config and is_mxfp6_sm120_available()
        self.output_size_per_partition: int | None = None
        self.input_size_per_partition: int | None = None
        self.padded_input_size_per_partition: int | None = None
        self.emulate = not self.use_mxfp6_sm120 and (
            not current_platform.supports_mx()
            or self.input_dtype != "mxfp4"
            or self.weight_dtype != "mxfp4"
        )

        if self.use_mxfp6_sm120:
            logger.info_once(
                "Using the mxfp6-sm120 native W6A8 kernel for Quark "
                "E3M2 weights and dynamic E4M3 activations."
            )
        elif (
            is_mxfp6_sm120_config
            and current_platform.is_cuda()
            and current_platform.is_device_capability(120)
        ):
            logger.warning_once(
                "The Quark W6A8 checkpoint is compatible with the native "
                "SM120 kernel, but mxfp6-sm120 could not be loaded. "
                "Falling back to MXFP6 emulation."
            )
        elif not current_platform.supports_mx():
            logger.warning_once(
                "The current platform does not support native MXFP4/MXFP6 "
                "computation. Simulated weight dequantization and activation "
                "QDQ (quantize and dequantize) will be used, with the linear "
                "layers computed in high precision."
            )

        if (
            not self.use_mxfp6_sm120
            and current_platform.supports_mx()
            and (self.input_dtype != "mxfp4" or self.weight_dtype != "mxfp4")
        ):
            logger.warning_once(
                "The current platform supports native MXFP4/MXFP6 "
                f"computation, but kernels for input_dtype={self.input_dtype} "
                f"and weight_dtype={self.weight_dtype} are not yet integrated "
                "in vLLM. Simulated weight dequantization and activation "
                "QDQ (quantize and dequantize) will be used, with the linear "
                "layers computed in high precision."
            )

    def _is_mxfp6_sm120_config(self) -> bool:
        return (
            self.weight_quant_key == kMxfp6E3M2Static
            and self.activation_quant_key == kMxfp8Dynamic
            and self.scale_block_rows == 1
        )

    @staticmethod
    def _is_mxfp6_sm120_problem_supported(
        output_features: int, input_features: int
    ) -> bool:
        return output_features % 8 == 0 and input_features % 128 == 0

    def get_packed_dim(self, dim: int, quant_dtype: str):
        if quant_dtype in OCP_MX_UNPACKED_DTYPES:
            return dim
        elif quant_dtype == "mxfp4":
            assert dim % 2 == 0
            return dim // 2
        elif quant_dtype in {"mxfp6_e3m2", "mxfp6_e2m3"}:
            # FP6 packs 4 * 6 = 24 bits on 3 bytes.
            assert (dim * 3) % 4 == 0
            return (dim * 3) // 4
        else:
            raise NotImplementedError(
                "Unsupported quant_dtype in QuarkOCP_MX.get_packed_dim, "
                f"got quant_dtype={quant_dtype}. Something is wrong, please "
                "open an issue."
            )

    def _expanding_scale_loader(self, weight_loader: Callable) -> Callable:
        """Expand a 2-D block scale to one row per weight row.

        A ``block_size=[R, 32]`` export carries one e8m0 value per R weight
        rows; the kernels want one per row. At ``R == 1`` the layouts already
        coincide, so the loader is passed through untouched.
        """
        if self.scale_block_rows == 1:
            return weight_loader

        rows = self.scale_block_rows

        def expanding_loader(param, loaded_weight, *args, **kwargs):
            loaded_weight = loaded_weight.view(torch.uint8).repeat_interleave(
                rows, dim=0
            )
            return weight_loader(param, loaded_weight, *args, **kwargs)

        return expanding_loader

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.use_mxfp6_sm120:
            assert self.input_size_per_partition is not None
            assert self.padded_input_size_per_partition is not None
            if self.padded_input_size_per_partition != self.input_size_per_partition:
                packed_features = self.padded_input_size_per_partition * 3 // 4
                padded_weight = torch.zeros(
                    (layer.weight.shape[0], packed_features),
                    dtype=layer.weight.dtype,
                    device=layer.weight.device,
                )
                padded_weight[:, : layer.weight.shape[1]] = layer.weight.data
                layer.weight = torch.nn.Parameter(padded_weight, requires_grad=False)

                padded_scale = torch.full(
                    (
                        layer.weight_scale.shape[0],
                        self.padded_input_size_per_partition // OCP_MX_BLOCK_SIZE,
                    ),
                    127,
                    dtype=layer.weight_scale.dtype,
                    device=layer.weight_scale.device,
                )
                padded_scale[:, : layer.weight_scale.shape[1]] = layer.weight_scale.data
                layer.weight_scale = torch.nn.Parameter(
                    padded_scale, requires_grad=False
                )

            layer.weight_scale = torch.nn.Parameter(
                pack_mxfp6_sm120_scales(layer.weight_scale.data),
                requires_grad=False,
            )
            return

        self.ocp_mx_linear.process_weights_after_loading(layer)

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        if input_size_per_partition % OCP_MX_BLOCK_SIZE != 0:
            layer_name = getattr(layer, "prefix", "") or type(layer).__name__
            raise ValueError(
                f"OCP MX linear layer {layer_name!r} has an input size per "
                f"partition of {input_size_per_partition}, which must be "
                f"divisible by the OCP MX group size {OCP_MX_BLOCK_SIZE}. "
                "Choose a compatible tensor-parallel size or avoid "
                "tensor-parallel sharding for this layer."
            )

        if self.is_unpacked:
            output_size_per_partition = sum(output_partition_sizes)
            layer.logical_widths = output_partition_sizes
            layer.input_size_per_partition = input_size_per_partition
            layer.output_size_per_partition = output_size_per_partition
            layer.params_dtype = params_dtype

            weight = ModelWeightParameter(
                data=torch.empty(
                    output_size_per_partition,
                    input_size_per_partition,
                    dtype=MXFP8_VALUE_DTYPE,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("weight", weight)

            weight_scale = GroupQuantScaleParameter(
                data=torch.empty(
                    output_size_per_partition,
                    input_size_per_partition // OCP_MX_BLOCK_SIZE,
                    dtype=MXFP8_SCALE_DTYPE,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=self._expanding_scale_loader(weight_loader),
            )
            layer.register_parameter("weight_scale", weight_scale)
            layer.weight_block_size = [1, OCP_MX_BLOCK_SIZE]
        else:
            output_size_per_partition = sum(output_partition_sizes)
            layer.logical_widths = output_partition_sizes
            self.output_size_per_partition = output_size_per_partition
            self.input_size_per_partition = input_size_per_partition
            self.padded_input_size_per_partition = input_size_per_partition

            if self.use_mxfp6_sm120 and not self._is_mxfp6_sm120_problem_supported(
                output_size_per_partition, input_size_per_partition
            ):
                if (
                    output_size_per_partition % 8 == 0
                    and input_size_per_partition % OCP_MX_BLOCK_SIZE == 0
                ):
                    self.padded_input_size_per_partition = (
                        (input_size_per_partition + 127) // 128 * 128
                    )
                    logger.info_once(
                        "Padding an mxfp6-sm120 dense partition from K=%d "
                        "to K=%d for native W6A8 execution.",
                        input_size_per_partition,
                        self.padded_input_size_per_partition,
                    )
                else:
                    self.use_mxfp6_sm120 = False
                    self.emulate = True
                    logger.warning_once(
                        "mxfp6-sm120 requires N to be divisible by 8 and K "
                        "to be divisible by 32, but a partition has N=%d and "
                        "K=%d. Falling back to MXFP6 emulation for that layer.",
                        output_size_per_partition,
                        input_size_per_partition,
                    )

            # WEIGHT
            weight = PackedvLLMParameter(
                data=torch.empty(
                    output_size_per_partition,
                    self.get_packed_dim(input_size_per_partition, self.weight_dtype),
                    dtype=torch.uint8,
                ),
                input_dim=1,
                output_dim=0,
                packed_dim=1,
                packed_factor=self.packed_factor,
                weight_loader=weight_loader,
            )
            layer.register_parameter("weight", weight)

            # WEIGHT SCALE
            weight_scale = GroupQuantScaleParameter(
                data=torch.empty(
                    output_size_per_partition,
                    input_size_per_partition // OCP_MX_BLOCK_SIZE,
                    dtype=torch.uint8,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("weight_scale", weight_scale)

        # The SM120 W6A8 path is implemented directly in apply_weights.  Do
        # not construct the generic MXFP6 kernel here: it is an emulation
        # fallback and its selection log would incorrectly suggest that the
        # native path is being used through that kernel.
        if self.use_mxfp6_sm120:
            return

        if self.weight_quant_key == kMxfp4Static:
            self.ocp_mx_linear = init_mxfp4_linear_kernel(
                activation_quant_key=self.activation_quant_key,
            )
        elif self.weight_quant_key in [kMxfp6E2M3Static, kMxfp6E3M2Static]:
            self.ocp_mx_linear = init_mxfp6_linear_kernel(
                weight_quant_key=self.weight_quant_key,
                activation_quant_key=self.activation_quant_key,
            )
        elif self.weight_quant_key == kMxfp8Static:
            self.ocp_mx_linear = init_mxfp8_linear_kernel(
                weight_shape=layer.weight.shape
            )
            if current_platform.is_rocm():
                expose_input_quant_key(layer, self.ocp_mx_linear)
        else:
            raise NotImplementedError(
                "No OCP MX linear kernel for weight_quant_key="
                f"{self.weight_quant_key}. Something is wrong, please open an "
                "issue."
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_mxfp6_sm120:
            assert self.output_size_per_partition is not None
            assert self.input_size_per_partition is not None
            assert self.padded_input_size_per_partition is not None
            output_shape = (*x.shape[:-1], self.output_size_per_partition)
            x_2d = x.reshape(-1, x.shape[-1]).contiguous()
            if self.padded_input_size_per_partition != self.input_size_per_partition:
                x_2d = F.pad(
                    x_2d,
                    (
                        0,
                        self.padded_input_size_per_partition
                        - self.input_size_per_partition,
                    ),
                )
            quantized_x, input_scale = mxfp6_sm120_quantize_mxfp8_packed(x_2d)
            y = mxfp6_sm120_gemm(
                quantized_x,
                input_scale,
                layer.weight,
                layer.weight_scale,
                self.output_size_per_partition,
                x.dtype,
            ).reshape(output_shape)
            if bias is not None:
                y = y + bias
            return y

        return self.ocp_mx_linear.apply_weights(layer, x, bias)
