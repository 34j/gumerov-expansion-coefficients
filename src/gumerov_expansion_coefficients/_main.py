# https://github.com/search?q=gumerov+translation+language%3APython&type=code&l=Python
from importlib import import_module
from math import prod, sqrt
from typing import Any, cast

import numba
import numpy as np
from array_api._2024_12 import Array
from array_api_compat import array_namespace
from numba import complex64, complex128, float32, float64, jit, prange

from gumerov_expansion_coefficients._elementary_solutions import RS_all, idx_all, minus_1_power

_CUDA_THREADS = 128
_CUDA_CACHE: list[tuple[Any, Any, Any]] = []

# Gumerov's notation
# E^m_n = sum_{m'n'} (E|F)^{m' m}_{n' n} F^{m'}_{n'}
# (E|F)^{m' m}_{n'} := (E|F)^{m' m}_{n' |m|}
# (E|F)^{m' m}_{,n} := (E|F)^{m' m}_{|m'| n}


@jit()
def idx_i(n: int, m: int, /) -> int:
    """Index for the coefficients."""
    # (0, 0) -> 0
    # (1, -1) -> 1
    # (1, 0) -> 2
    return n**2 + (m % (2 * n + 1))


def idx(n: Array, m: Array, /) -> Array:
    """Index for the coefficients."""
    # (0, 0) -> 0
    # (1, -1) -> 1
    # (1, 0) -> 2
    xp = array_namespace(n, m)
    m_abs = xp.abs(m)
    return xp.where(m_abs > n, -1, n**2 + (m % (2 * n + 1)))


@jit(inline="always")
def ndim_harm(n_end: int, /) -> int:
    """Number of spherical harmonics which degree is less than n_end."""
    return n_end**2


minus_1_power_jit = jit(inline="always")(minus_1_power)


def translational_coefficients_sectorial_init(
    kr: Array, theta: Array, phi: Array, same: bool, n_end: int, /
) -> Array:
    """Initial values of sectorial translational coefficients (E|F)^{m',0}_{n', 0}

    Parameters
    ----------
    kr : Array
        k * r of shape (...,)
    theta : Array
        polar angle of shape (...,)
    phi : Array
        azimuthal angle of shape (...,)
    same : bool
        If True, return (R|R) = (S|S).
        If False, return (S|R).
    n_end : int
        Maximum degree of spherical harmonics.

    Returns
    -------
    Array
        Initial sectorial translational coefficients of shape (..., ndim_harm(n_end),)
    """
    xp = array_namespace(kr, theta, phi)
    n, m = idx_all(2 * n_end - 1, xp=xp, dtype=xp.int32, device=kr.device)
    # 4.43 / 4.58
    # (E|F)^{m' 0}_{n' 0} = (E|F)^{m' 0}_{n'}
    return (
        minus_1_power(n)
        * xp.sqrt(xp.asarray(4.0, dtype=kr.dtype, device=kr.device) * xp.pi)
        * RS_all(kr, theta, phi, n_end=2 * n_end - 1, type="regular" if same else "singular")[
            ..., idx(n, -m)
        ]
    )


@jit(inline="always")
def _set_coef(a: Array, nd: int, md: int, n: int, m: int, value: float, swap: bool = False) -> None:
    if swap:
        a[idx_i(n, m), idx_i(nd, md)] = value
    else:
        a[idx_i(nd, md), idx_i(n, m)] = value


@jit(inline="always")
def _get_coef(a: Array, nd: int, md: int, n: int, m: int, swap: bool = False) -> float:
    if swap:
        return a[idx_i(n, m), idx_i(nd, md)]
    else:
        return a[idx_i(nd, md), idx_i(n, m)]


def _translational_coefficients_all(
    translational_coefficients_sectorial_init: Array, ret: Array, _: Array, /
) -> None:
    """Translational coefficients (E|F)^{m',m}_{n',n}

    Parameters
    ----------
    translational_coefficients_sectorial_init : Array
        Initial sectorial translational coefficients (E|F)^{m',0}_{n', 0}
        of shape (..., ndim_harm(2 * n_end - 1),)
    ret : Array
        Empty array to store the result of shape (..., ndim_harm(n_end), ndim_harm(n_end))
    _ : Array
        Dummy return array for numba guvectorize

    """
    n_end = (int(sqrt(ret.shape[-1])) + 1) // 2
    for nd in prange(2 * n_end - 1):
        for md in prange(-nd, nd + 1):
            _set_coef(ret, nd, md, 0, 0, translational_coefficients_sectorial_init[idx_i(nd, md)])

    for m in range(2 * n_end - 2):
        n = abs(m)
        for nd in prange(2 * n_end - n - 2):
            for md in prange(-nd, nd + 1):
                tmp = -b(nd + 1, md - 1) * _get_coef(ret, nd + 1, md - 1, n, m)  # 3rd term
                if abs(md - 1) <= nd - 1:
                    tmp += b(nd, -md) * _get_coef(ret, nd - 1, md - 1, n, m)  # 4th term
                tmp /= b(n + 1, -m - 1)
                _set_coef(ret, nd, md, n + 1, m + 1, tmp)  # 2nd term

    for m in range(2 * n_end - 2):
        m = -m
        n = abs(m)
        for nd in prange(2 * n_end - n - 2):
            for md in prange(-nd, nd + 1):
                tmp = b(nd, md) * _get_coef(ret, nd - 1, md + 1, n, m)  # 1st term
                if abs(md + 1) <= nd + 1:
                    tmp -= b(nd + 1, -md - 1) * _get_coef(ret, nd + 1, md + 1, n, m)  # 2nd term
                tmp /= b(n + 1, m - 1)
                _set_coef(ret, nd, md, n + 1, m - 1, tmp)  # 3rd term

    for m in prange(-2 * n_end + 2, 2 * n_end - 1):
        n = abs(m)
        for nd in prange(2 * n_end - 1):
            for md in prange(-nd, nd + 1):
                _set_coef(
                    ret,
                    nd,
                    md,
                    n,
                    m,
                    float32(minus_1_power_jit(n + nd)) * _get_coef(ret, nd, -md, n, -m),
                    swap=True,
                )

    for m in prange(-n_end + 1, n_end):
        for md in prange(-n_end + 1, n_end):
            mabs, mdabs = abs(m), abs(md)
            mlarger = max(mabs, mdabs)
            n_iter = n_end - mlarger - 1

            for m1_is_md, m1, m2 in ((True, md, m), (False, m, md)):
                # del m, md
                m1abs = abs(m1)
                m2abs = abs(m2)
                for i in range(n_iter):
                    n2 = i + m2abs  # n
                    for n1 in prange(m1abs + i + 1, 2 * n_end - mlarger - i - 2):  # nd
                        tmp = (
                            -a(n1, m1) * _get_coef(ret, n1 + 1, m1, n2, m2, swap=m1_is_md)  # 3rd
                            + a(n1 - 1, m1)
                            * _get_coef(ret, n1 - 1, m1, n2, m2, swap=m1_is_md)  # 4th
                        )
                        if i > 0:
                            tmp += (
                                a(n2 - 1, m2)
                                * _get_coef(ret, n1, m1, n2 - 1, m2, swap=m1_is_md)  # 1st
                            )  # 1st
                        _set_coef(ret, n1, m1, n2 + 1, m2, tmp / a(n2, m2), swap=m1_is_md)  # 2nd


_translational_coefficients_all_impl = {}

for dtype_f, dtype_c in ((float32, complex64), (float64, complex128)):

    @jit()
    def a(n: int, m: int, /) -> float:
        m_abs = abs(m)
        if m_abs > n:
            return dtype_f(0)  # noqa: B023
        return sqrt(dtype_f((n + m_abs + 1) * (n - m_abs + 1)) / dtype_f((2 * n + 1) * (2 * n + 3)))  # noqa: B023

    @jit()
    def b(n: int, m: int, /) -> float:
        m_abs = abs(m)
        if m_abs > n:
            return dtype_f(0)  # noqa: B023
        tmp = sqrt(dtype_f((n - m - 1) * (n - m)) / dtype_f((2 * n - 1) * (2 * n + 1)))  # noqa: B023
        if m >= 0:
            return tmp
        else:
            return -tmp

    _numba_args: tuple[list[Any], str] = (
        [(dtype_c[:], dtype_c[:, :], dtype_c)],
        "(n),(n,n)->()",
    )
    _translational_coefficients_all_impl[("parallel", dtype_c)] = numba.guvectorize(
        *_numba_args, target="parallel", cache=True
    )(_translational_coefficients_all)


def _build_cuda_kernel(cuda: Any, dtype_f: Any) -> Any:
    @cuda.jit(device=True)
    def idx_d(n: int, m: int) -> int:
        r = m % (2 * n + 1)
        if r < 0:
            r += 2 * n + 1
        return n * n + r

    @cuda.jit(device=True)
    def m1pow_d(x: int) -> int:
        return 1 if (x & 1) == 0 else -1

    @cuda.jit(device=True)
    def a_d(n: int, m: int) -> Any:
        m_abs = -m if m < 0 else m
        if m_abs > n:
            return dtype_f(0)
        return sqrt(dtype_f((n + m_abs + 1) * (n - m_abs + 1)) / dtype_f((2 * n + 1) * (2 * n + 3)))

    @cuda.jit(device=True)
    def b_d(n: int, m: int) -> Any:
        m_abs = -m if m < 0 else m
        if m_abs > n:
            return dtype_f(0)
        tmp = sqrt(dtype_f((n - m - 1) * (n - m)) / dtype_f((2 * n - 1) * (2 * n + 1)))
        return tmp if m >= 0 else -tmp

    @cuda.jit(device=True)
    def fill_recurrence(
        ret: Any,
        row: int,
        n_end: int,
        m1: int,
        m2: int,
        mlarger: int,
        n_iter: int,
        swap: bool,
    ) -> None:
        m1abs = -m1 if m1 < 0 else m1
        m2abs = -m2 if m2 < 0 else m2
        for i in range(n_iter):
            n2 = i + m2abs
            a_n2_m2 = a_d(n2, m2)
            a_n2m1_m2 = a_d(n2 - 1, m2) if i > 0 else dtype_f(0)
            for n1 in range(m1abs + i + 1, 2 * n_end - mlarger - i - 2):
                i_n1 = idx_d(n1, m1)
                i_n1p = idx_d(n1 + 1, m1)
                i_n1m = idx_d(n1 - 1, m1)
                i_n2 = idx_d(n2, m2)
                i_n2p = idx_d(n2 + 1, m2)
                if swap:
                    tmp = (
                        -a_d(n1, m1) * ret[row, i_n2, i_n1p]
                        + a_d(n1 - 1, m1) * ret[row, i_n2, i_n1m]
                    )
                    if i > 0:
                        tmp += a_n2m1_m2 * ret[row, idx_d(n2 - 1, m2), i_n1]
                    ret[row, i_n2p, i_n1] = tmp / a_n2_m2
                else:
                    tmp = (
                        -a_d(n1, m1) * ret[row, i_n1p, i_n2]
                        + a_d(n1 - 1, m1) * ret[row, i_n1m, i_n2]
                    )
                    if i > 0:
                        tmp += a_n2m1_m2 * ret[row, i_n1, idx_d(n2 - 1, m2)]
                    ret[row, i_n1, i_n2p] = tmp / a_n2_m2

    @cuda.jit
    def kernel(init: Any, ret: Any, n_end: int) -> None:
        row = cuda.grid(1)
        if row >= init.shape[0]:
            return
        for nd in range(2 * n_end - 1):
            for md in range(-nd, nd + 1):
                ret[row, idx_d(nd, md), 0] = init[row, idx_d(nd, md)]

        for m in range(2 * n_end - 2):
            n = -m if m < 0 else m
            i_nm = idx_d(n, m)
            i_np_mp = idx_d(n + 1, m + 1)
            denom = b_d(n + 1, -m - 1)
            for nd in range(2 * n_end - n - 2):
                for md in range(-nd, nd + 1):
                    tmp = -b_d(nd + 1, md - 1) * ret[row, idx_d(nd + 1, md - 1), i_nm]
                    if abs(md - 1) <= nd - 1:
                        tmp += b_d(nd, -md) * ret[row, idx_d(nd - 1, md - 1), i_nm]
                    ret[row, idx_d(nd, md), i_np_mp] = tmp / denom

        for m_pos in range(2 * n_end - 2):
            m = -m_pos
            n = m_pos
            i_nm = idx_d(n, m)
            i_np_mm = idx_d(n + 1, m - 1)
            denom = b_d(n + 1, m - 1)
            for nd in range(2 * n_end - n - 2):
                for md in range(-nd, nd + 1):
                    tmp = b_d(nd, md) * ret[row, idx_d(nd - 1, md + 1), i_nm]
                    if abs(md + 1) <= nd + 1:
                        tmp -= b_d(nd + 1, -md - 1) * ret[row, idx_d(nd + 1, md + 1), i_nm]
                    ret[row, idx_d(nd, md), i_np_mm] = tmp / denom

        for m in range(-2 * n_end + 2, 2 * n_end - 1):
            n = -m if m < 0 else m
            i_nm = idx_d(n, m)
            i_n_mm = idx_d(n, -m)
            for nd in range(2 * n_end - 1):
                sign = dtype_f(m1pow_d(n + nd))
                for md in range(-nd, nd + 1):
                    ret[row, i_nm, idx_d(nd, md)] = sign * ret[row, idx_d(nd, -md), i_n_mm]

        for m in range(-n_end + 1, n_end):
            mabs = -m if m < 0 else m
            for md in range(-n_end + 1, n_end):
                mdabs = -md if md < 0 else md
                mlarger = mabs if mabs > mdabs else mdabs
                n_iter = n_end - mlarger - 1
                fill_recurrence(ret, row, n_end, md, m, mlarger, n_iter, True)
                fill_recurrence(ret, row, n_end, m, md, mlarger, n_iter, False)

    return kernel


def _get_cuda() -> tuple[Any, Any, Any]:
    if _CUDA_CACHE:
        return _CUDA_CACHE[0]
    cuda = cast("Any", import_module("numba_cuda_mlir.cuda"))
    _CUDA_CACHE.append(
        (cuda, _build_cuda_kernel(cuda, np.float32), _build_cuda_kernel(cuda, np.float64))
    )
    return _CUDA_CACHE[0]


def translational_coefficients_all(
    *,
    n_end: int,
    translational_coefficients_sectorial_init: Array,
) -> Array:
    """Translational coefficients (E|F)^{m',m}_{n',n}

    Parameters
    ----------
    translational_coefficients_sectorial_init : Array
        Initial sectorial translational coefficients (E|F)^{m',0}_{n', 0}
        of shape (..., ndim_harm(n_end),)

    Returns
    -------
    Array
        Translational coefficients [(m',n'),(m,n)] of shape (ndim_harm(n_end), ndim_harm(n_end))
    """
    xp = array_namespace(translational_coefficients_sectorial_init)
    dtype = translational_coefficients_sectorial_init.dtype
    device = translational_coefficients_sectorial_init.device
    shape = translational_coefficients_sectorial_init.shape[:-1]
    ret = xp.zeros(
        (prod(shape), ndim_harm(2 * n_end - 1), ndim_harm(2 * n_end - 1)),
        dtype=dtype,
        device=device,
    )
    init_2d = xp.reshape(translational_coefficients_sectorial_init, (prod(shape), -1))
    if "cuda" in str(device).lower():
        if hasattr(init_2d, "contiguous"):
            init_2d = init_2d.contiguous()
        cuda, kernel_c64, kernel_c128 = _get_cuda()
        kernel = kernel_c128 if dtype == xp.complex128 else kernel_c64
        batch_size = init_2d.shape[0]
        if batch_size > 0:
            blocks = (batch_size + _CUDA_THREADS - 1) // _CUDA_THREADS
            kernel[blocks, _CUDA_THREADS](
                cuda.as_cuda_array(init_2d), cuda.as_cuda_array(ret), np.int64(n_end)
            )
            cuda.synchronize()
    else:
        _translational_coefficients_all_impl[
            (
                "parallel",
                complex128 if dtype == xp.complex128 else complex64,
            )
        ](
            init_2d,
            ret,
        )
    ret = xp.asarray(
        ret,
        dtype=dtype,
        device=device,
    )[..., : ndim_harm(n_end), : ndim_harm(n_end)]
    ret = xp.reshape(ret, (*shape, *ret.shape[-2:]))
    return ret


def translational_coefficients(
    kr: Array, theta: Array, phi: Array, *, same: bool, n_end: int
) -> Array:
    r"""Translational coefficients (E|F)^{m',m}_{n',n}.

    .. math::
        Y_n^m (\theta, \phi) &:=
        (-1)^m \sqrt{\frac{(2n+1)(n-\left|m\right|)!}{4 \pi (n+\left|m\right|)!}}
        P_n^{\left|m\right|} (\cos \theta) e^{i m \phi}

        R_n^m (kr, \theta, \phi) &:= j_n(kr) Y_n^m (\theta, \phi)

        S_n^m (kr, \theta, \phi) &:= h_n^{(1)}(kr) Y_n^m (\theta, \phi)

    Parameters
    ----------
    kr : Array
        k * r of shape (...,)
    theta : Array
        polar angle of shape (...,)
    phi : Array
        azimuthal angle of shape (...,)
    same : bool
        If True, return (R|R) = (S|S).
        If False, return (S|R).
    n_end : int
        Maximum degree of spherical harmonics.

    Returns
    -------
    Array
        Initial sectorial translational coefficients of shape (..., n_end**2)
    """
    translational_coefficients_sectorial_init_ = translational_coefficients_sectorial_init(
        kr, theta, phi, same, n_end
    )
    return translational_coefficients_all(
        n_end=n_end,
        translational_coefficients_sectorial_init=translational_coefficients_sectorial_init_,
    )
