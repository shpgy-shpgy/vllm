# Precompiled persistent GDN

Build from this checkout using the host Python environment:

```bash
cd native/mach/gdn
env -u CPATH CUDA_VISIBLE_DEVICES=4 MAX_JOBS=2 \
  python3 setup.py build --build-base /tmp/mach-gdn-build \
  bdist_wheel --dist-dir /tmp/mach-gdn-wheel
```

Requires Python 3.12, CUDA toolkit 13.0, apache-tvm-ffi 0.1.11, and one of
the PyTorch/FlashInfer pairs 2.13.0+cu130/0.6.18 or 2.14.0+cu130/0.7.3.
Do not put other CUDA runtime headers ahead of toolkit headers using CPATH.

The wheel includes five geometry-specific SM120 modules: Dense27B and
MoE35B with FP16 or FP32 recurrent state, plus Dense27B with BF16 recurrent
state. Batch size remains dynamic. The BF16 specialization leaves the legacy
FP16/FP32 source and its binary contract unchanged. The manifest records
geometry, flags, source digests, compiler version, binary digests and runtime
ABI. It contains no build intermediates.

The matching Dense27B BF16 wheel permits the existing validated Dense auto
bundle to enable persistent GDN at physical M1/2/4/8, BA overlap at M16/24/32,
and the fused GDN output quantization path. Model, GPU and execution-mode
admission requirements still apply. If the BF16 wheel is absent or does not
match the current source, Dense BF16 keeps the previously supported partial
auto bundle. The BF16 specialization does not add a MoE path.

The runtime loader prefers this wheel and never silently recompiles an
incompatible binary. Set `VLLM_MACH_GDN_REQUIRE_PRECOMPILED=1` to also reject
a missing wheel for an explicitly enabled GDN route. Other Triton, CuTe and
FlashInfer kernels may still compile at runtime.
