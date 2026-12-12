from importlib import import_module
from math import prod
from typing import Any, Literal, cast, overload

import numpy as np
from array_api._2024_12 import Array, ArrayNamespace
from array_api_compat import array_namespace
from array_api_negative_index import arange_asymmetric
from numba import njit, prange
from numba_bessel import hankel1_all, jv_all

from ._kernels import _SQRT_4PI, _build

_CUDA_THREADS = 128

_fill_rs_cpu, _fill_trans_cpu = _build(njit(fastmath=False))


@njit(fastmath=False, parallel=True, cache=True)
def _rs_batch_cpu(
    kr: Any,
    theta: Any,
    phi: Any,
    is_singular: bool,
    n_end: int,
    radial_buf: Any,
    out: Any,
) -> None:
    for row in prange(kr.shape[0]):
        _fill_rs_cpu(kr[row], theta[row], phi[row], is_singular, n_end, radial_buf[row], out[row])


@njit(fastmath=False, parallel=True, cache=True)
def _trans_batch_cpu(
    kr: Any,
    theta: Any,
    phi: Any,
    same: bool,
    n_end: int,
    radial_buf: Any,
    ret: Any,
) -> None:
    for row in prange(kr.shape[0]):
        _fill_trans_cpu(kr[row], theta[row], phi[row], same, n_end, radial_buf[row], ret[row])


def _get_cuda_mod() -> Any:
    return cast("Any", import_module("._cuda", __package__))


def idx_i(n: int, m: int, /) -> int:
    """Index for the coefficients."""
    return n**2 + (m % (2 * n + 1))


def idx(n: Array, m: Array, /) -> Array:
    """Index for the coefficients."""
    xp = array_namespace(n, m)
    return xp.where(xp.abs(m) > n, -1, n**2 + (m % (2 * n + 1)))


def ndim_harm(n_end: int, /) -> int:
    """Number of spherical harmonics which degree is less than n_end."""
    return n_end**2


def idx_all(n_end: int, /, xp: ArrayNamespace, dtype: Any, device: Any) -> tuple[Array, Array]:
    """Get all quantum numbers (n, m) where n < n_end.

    Examples
    --------
    >>> from array_api_compat import numpy as np
    >>> n, m = idx_all(3, xp=np, dtype=np.int32, device=None)
    >>> n
    array([0, 1, 1, 1, 2, 2, 2, 2, 2], dtype=int32)
    >>> m
    array([ 0,  0,  1, -1,  0,  1,  2, -2, -1], dtype=int32)
    """
    dtype = dtype or xp.int32
    n = xp.arange(n_end, dtype=dtype, device=device)[:, None]
    m = arange_asymmetric(n_end, xp=xp, dtype=dtype, device=device)[None, :]
    n, m = xp.broadcast_arrays(n, m)
    mask = n >= xp.abs(m)
    return n[mask], m[mask]


@overload
def minus_1_power(x: Array, /) -> Array: ...
@overload
def minus_1_power(x: int, /) -> int: ...  # type: ignore[overload-cannot-match]


def minus_1_power(x: Array | int, /) -> Array | int:
    return 1 - 2 * (x % 2)


def _contiguous_1d(xp: Any, arr: Any, dtype: Any) -> Any:
    arr = xp.reshape(arr, (-1,))
    if arr.dtype != dtype:
        arr = xp.astype(arr, dtype)
    if hasattr(arr, "contiguous"):
        return arr.contiguous()
    if not getattr(arr, "flags", None) or not arr.flags.c_contiguous:
        return xp.asarray(arr, copy=True)
    return arr


def _prepare_inputs(
    kr: Array, theta: Array, phi: Array
) -> tuple[Any, tuple[int, ...], Any, Any, Any, Any, Any, Any]:
    xp = array_namespace(kr, theta, phi)
    kr, theta, phi = xp.broadcast_arrays(kr, theta, phi)
    shape = kr.shape
    device = kr.device
    base_dtype = xp.result_type(kr, theta, phi, xp.float32)
    out_dtype = xp.result_type(base_dtype, xp.complex64)
    real_dtype = xp.float32 if out_dtype == xp.complex64 else xp.float64
    kr_1d = _contiguous_1d(xp, kr, out_dtype)
    theta_1d = _contiguous_1d(xp, theta, real_dtype)
    phi_1d = _contiguous_1d(xp, phi, real_dtype)
    return xp, shape, device, out_dtype, real_dtype, kr_1d, theta_1d, phi_1d


def _radial_all(xp: Any, kr_1d: Any, is_singular: bool, n_end: int) -> Any:
    kr64 = xp.astype(kr_1d, xp.complex128)
    return (hankel1_all if is_singular else jv_all)(0.5, kr64, n_end=n_end)


def RS_all(
    kr: Array, theta: Array, phi: Array, *, n_end: int, type: Literal["regular", "singular"]
) -> Array:
    r"""Regular / Singular elementary solution of 3D Helmholtz equation."""
    xp, shape, device, out_dtype, _, kr_1d, theta_1d, phi_1d = _prepare_inputs(kr, theta, phi)
    batch_size = prod(shape)
    out = xp.empty((batch_size, ndim_harm(n_end)), dtype=out_dtype, device=device)
    is_singular = type == "singular"
    if batch_size > 0 and n_end > 0:
        radial_buf = _radial_all(xp, kr_1d, is_singular, n_end)
        if "cuda" in str(device).lower():
            cm = _get_cuda_mod()
            cuda = cm.cuda
            blocks = (batch_size + _CUDA_THREADS - 1) // _CUDA_THREADS
            cm.rs_batch_cuda[blocks, _CUDA_THREADS](
                cuda.as_cuda_array(kr_1d),
                cuda.as_cuda_array(theta_1d),
                cuda.as_cuda_array(phi_1d),
                is_singular,
                np.int64(n_end),
                cuda.as_cuda_array(radial_buf),
                cuda.as_cuda_array(out),
            )
            cuda.synchronize()
        else:
            _rs_batch_cpu(
                np.asarray(kr_1d),
                np.asarray(theta_1d),
                np.asarray(phi_1d),
                is_singular,
                n_end,
                np.asarray(radial_buf),
                np.asarray(out),
            )
    return xp.reshape(out, (*shape, ndim_harm(n_end)))


def translational_coefficients_sectorial_init(
    kr: Array, theta: Array, phi: Array, same: bool, n_end: int, /
) -> Array:
    """Initial values of sectorial translational coefficients (E|F)^{m',0}_{n', 0}."""
    xp = array_namespace(kr, theta, phi)
    n, m = idx_all(2 * n_end - 1, xp=xp, dtype=xp.int32, device=kr.device)
    rs = RS_all(kr, theta, phi, n_end=2 * n_end - 1, type="regular" if same else "singular")
    return minus_1_power(n) * _SQRT_4PI * rs[..., idx(n, -m)]


def translational_coefficients(
    kr: Array, theta: Array, phi: Array, *, same: bool, n_end: int
) -> Array:
    r"""Translational coefficients (E|F)^{m',m}_{n',n}."""
    xp, shape, device, out_dtype, _, kr_1d, theta_1d, phi_1d = _prepare_inputs(kr, theta, phi)
    batch_size = prod(shape)
    n_full = max(0, 2 * n_end - 1)
    nh_full = ndim_harm(n_full)
    ret = xp.zeros((batch_size, nh_full, nh_full), dtype=out_dtype, device=device)
    if batch_size > 0 and n_end > 0:
        radial_buf = _radial_all(xp, kr_1d, not same, n_full)
        if "cuda" in str(device).lower():
            cm = _get_cuda_mod()
            cuda = cm.cuda
            blocks = (batch_size + _CUDA_THREADS - 1) // _CUDA_THREADS
            cm.trans_batch_cuda[blocks, _CUDA_THREADS](
                cuda.as_cuda_array(kr_1d),
                cuda.as_cuda_array(theta_1d),
                cuda.as_cuda_array(phi_1d),
                same,
                np.int64(n_end),
                cuda.as_cuda_array(radial_buf),
                cuda.as_cuda_array(ret),
            )
            cuda.synchronize()
        else:
            _trans_batch_cpu(
                np.asarray(kr_1d),
                np.asarray(theta_1d),
                np.asarray(phi_1d),
                same,
                n_end,
                np.asarray(radial_buf),
                np.asarray(ret),
            )
    nh = ndim_harm(n_end)
    return xp.reshape(ret[:, :nh, :nh], (*shape, nh, nh))
