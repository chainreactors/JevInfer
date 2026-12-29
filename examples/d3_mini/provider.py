"""GB10 CUTLASS projections with a paired-only MLP and two dense routes."""

import torch

from fissile.config import require_gpu
from fissile.kernels.fp4_gemm import CutlassFP4Gemm
from fissile.kernels.paired_glu import RegisterPairedGLU, pair_weights
from fissile.providers.gb10_cutlass import GB10CutlassProvider


class Provider(GB10CutlassProvider):
    def __init__(self, config):
        # D3 has a dense FP32 code readout, so there is no TensorFold vocabulary head.
        require_gpu(config.provider.capability)
        self.fp4_gemm = CutlassFP4Gemm(config.resources["fp4_gemm_library"].path)
        self.paired_kernel = RegisterPairedGLU(capability=config.provider.capability)
        self.paired_max_rows = config.provider.paired_mlp_max_rows

    @staticmethod
    def matrix(x):
        # Graph replay is exact-length. No padded rows or engine-owned row counter.
        if not x.is_cuda or x.dtype != torch.bfloat16:
            raise ValueError("Expected CUDA BF16 input")
        return x.reshape(-1, x.shape[-1]).contiguous()

    def projection(self, route, weight, packed):
        if route == "fp32":
            return lambda x: x.float() @ weight.T
        if route == "bf16":
            return lambda x: torch.nn.functional.linear(x, weight)
        return super().projection(route, weight, packed)

    def mlp(self, packs, *, long_silu):
        # The supported context fits the paired kernel. Release the two
        # source layouts after interleaving instead of retaining a long-input path.
        gate, up, down = packs
        paired = pair_weights(gate, up)

        def apply(x):
            rows = len(x)
            if not 1 <= rows <= self.paired_max_rows:
                raise ValueError("D3 input exceeds paired MLP limit")
            fn, _ = self.paired_kernel.prepare(self._activation("fp4", x), paired)
            hidden = fn()[:rows].contiguous()
            # Both GEMMs round the number of rows up to a multiple of 16.
            return self._fp4_matmul(*self._activation("fp4", hidden), *down)[:rows]

        return apply
