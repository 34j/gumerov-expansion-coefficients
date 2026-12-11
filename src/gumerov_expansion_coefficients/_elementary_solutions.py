# These functions are not JIT-compatible, thus we use array_api_compat.
# (2.14)
from typing import Any, Literal, overload

from array_api._2024_12 import Array, ArrayNamespace
from array_api_compat import array_namespace, to_device
from array_api_compat import numpy as np
from array_api_negative_index import arange_asymmetric
from numba_bessel import hankel1_all, jv_all
from scipy.special import sph_harm_y_all


def idx_all(n_end: int, /, xp: ArrayNamespace, dtype: Any, device: Any) -> tuple[Array, Array]:
    """Get all quantum numbers (n, m) where n < n_end.

    Parameters
    ----------
    n_end : int
        Maximum degree of spherical harmonics.
    xp : ArrayNamespace
        The array namespace.
    dtype : Any
        The data type of the output arrays.
    device : Any
        The device of the output arrays.

    Returns
    -------
    tuple[Array, Array]
        Arrays of quantum numbers n and m of shape (n_end**2,).

    Examples
    --------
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


def RS_all(
    kr: Array, theta: Array, phi: Array, *, n_end: int, type: Literal["regular", "singular"]
) -> Array:
    r"""Regular / Singular elementary solution of 3D Helmholtz equation.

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
    n_end : int
        Maximum degree of spherical harmonics.

    Returns
    -------
    Array
        Regular / Singular elementary solution of
        3D Helmholtz equation of shape (..., n_end**2)
    """
    xp = array_namespace(kr, theta, phi)
    device = kr.device
    dtype = kr.dtype
    if dtype == xp.float32:
        dtype = xp.complex64
    elif dtype == xp.float64:
        dtype = xp.complex128
    n, m = idx_all(n_end, xp=xp, dtype=xp.int32, device="cpu")
    kr64 = xp.astype(kr, xp.result_type(kr, xp.float64))
    scale = xp.sqrt(xp.pi / (2 * kr64))[..., None]
    radial = (
        hankel1_all(0.5, kr64, n_end=n_end)
        if type == "singular"
        else jv_all(0.5, kr64, n_end=n_end)
    )
    radial = scale * radial
    if type == "regular":
        zero_val = xp.asarray([1] + [0] * (n_end - 1), dtype=radial.dtype, device=device)
        radial = xp.where(kr64[..., None] == 0, zero_val, radial)
    radial = to_device(radial, "cpu")[..., n]
    theta = to_device(theta, "cpu")
    phi = to_device(phi, "cpu")
    return xp.asarray(
        minus_1_power((xp.abs(m) - m) // 2)
        * radial
        * np.moveaxis(sph_harm_y_all(n_end - 1, n_end - 1, theta, phi)[n, m, ...], 0, -1),
        dtype=dtype,
        device=device,
    )
