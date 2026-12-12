from importlib import import_module
from typing import Any, cast

from ._kernels import _build

cuda = cast("Any", import_module("numba_cuda_mlir.cuda"))

_fill_rs_cuda, _fill_trans_cuda = _build(cuda.jit(device=True, fastmath=False))


@cuda.jit(fastmath=False, cache=True)
def rs_batch_cuda(
    kr: Any,
    theta: Any,
    phi: Any,
    is_singular: bool,
    n_end: int,
    radial_buf: Any,
    out: Any,
) -> None:
    row = cuda.grid(1)
    if row < kr.shape[0]:
        _fill_rs_cuda(kr[row], theta[row], phi[row], is_singular, n_end, radial_buf[row], out[row])


@cuda.jit(fastmath=False, cache=True)
def trans_batch_cuda(
    kr: Any,
    theta: Any,
    phi: Any,
    same: bool,
    n_end: int,
    radial_buf: Any,
    ret: Any,
) -> None:
    row = cuda.grid(1)
    if row < kr.shape[0]:
        _fill_trans_cuda(kr[row], theta[row], phi[row], same, n_end, radial_buf[row], ret[row])
