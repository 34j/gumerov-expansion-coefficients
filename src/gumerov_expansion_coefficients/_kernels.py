import cmath
import math
from typing import Any

_INV_SQRT_4PI = 0.28209479177387814
_SQRT_4PI = 3.5449077018110318


def _build(compile_fn: Any) -> tuple[Any, Any]:
    """Bind Gumerov elementary solutions and translation recurrence to CPU or CUDA."""

    @compile_fn
    def idx_i(n: int, m: int) -> int:
        r = m % (2 * n + 1)
        if r < 0:
            r += 2 * n + 1
        return n * n + r

    @compile_fn
    def m1pow(x: int) -> float:
        return 1.0 if (x & 1) == 0 else -1.0

    @compile_fn
    def a(n: int, m: int) -> float:
        m_abs = -m if m < 0 else m
        if m_abs > n:
            return 0.0
        return math.sqrt(
            float((n + m_abs + 1) * (n - m_abs + 1)) / float((2 * n + 1) * (2 * n + 3))
        )

    @compile_fn
    def b(n: int, m: int) -> float:
        m_abs = -m if m < 0 else m
        if m_abs > n:
            return 0.0
        tmp = math.sqrt(float((n - m - 1) * (n - m)) / float((2 * n - 1) * (2 * n + 1)))
        return tmp if m >= 0 else -tmp

    @compile_fn
    def fill_rs(
        kr: Any,
        theta: Any,
        phi: Any,
        is_singular: bool,
        n_end: int,
        radial_buf: Any,
        out_rs: Any,
    ) -> None:
        if n_end <= 0:
            return
        kr64 = complex(float(kr.real), float(kr.imag))
        if kr64.real == 0.0 and kr64.imag == 0.0:
            if is_singular:
                for n in range(n_end):
                    radial_buf[n] = complex(math.nan, math.nan)
            else:
                radial_buf[0] = 1.0 + 0.0j
                for n in range(1, n_end):
                    radial_buf[n] = 0.0j
        else:
            scale = cmath.sqrt((0.5 * math.pi) / kr64)
            for n in range(n_end):
                radial_buf[n] *= scale

        x = math.cos(float(theta))
        s = abs(math.sin(float(theta)))
        e_iphi = complex(math.cos(float(phi)), math.sin(float(phi)))
        pmm = _INV_SQRT_4PI
        ep = 1.0 + 0.0j
        for m in range(n_end):
            if m > 0:
                pmm = -math.sqrt(float(2 * m + 1) / float(2 * m)) * s * pmm
                ep *= e_iphi
            em = complex(ep.real, -ep.imag)
            v = radial_buf[m] * pmm
            out_rs[idx_i(m, m)] = v * ep
            if m > 0:
                out_rs[idx_i(m, -m)] = v * em
            if m + 1 >= n_end:
                continue
            pm1 = math.sqrt(float(2 * m + 3)) * x * pmm
            v = radial_buf[m + 1] * pm1
            out_rs[idx_i(m + 1, m)] = v * ep
            if m > 0:
                out_rs[idx_i(m + 1, -m)] = v * em
            p_prev2 = pmm
            p_prev1 = pm1
            for n in range(m + 2, n_end):
                nm2 = float(n * n - m * m)
                c1 = math.sqrt(float(4 * n * n - 1) / nm2)
                c2 = math.sqrt(
                    float((2 * n + 1) * ((n - 1) * (n - 1) - m * m)) / (float(2 * n - 3) * nm2)
                )
                p_cur = c1 * x * p_prev1 - c2 * p_prev2
                v = radial_buf[n] * p_cur
                out_rs[idx_i(n, m)] = v * ep
                if m > 0:
                    out_rs[idx_i(n, -m)] = v * em
                p_prev2 = p_prev1
                p_prev1 = p_cur

    @compile_fn
    def fill_recurrence(
        ret: Any,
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
            a_n2_m2 = a(n2, m2)
            a_n2m1_m2 = a(n2 - 1, m2) if i > 0 else 0.0
            for n1 in range(m1abs + i + 1, 2 * n_end - mlarger - i - 2):
                i_n1 = idx_i(n1, m1)
                i_n1p = idx_i(n1 + 1, m1)
                i_n1m = idx_i(n1 - 1, m1)
                i_n2 = idx_i(n2, m2)
                i_n2p = idx_i(n2 + 1, m2)
                if swap:
                    tmp = -a(n1, m1) * ret[i_n2, i_n1p] + a(n1 - 1, m1) * ret[i_n2, i_n1m]
                    if i > 0:
                        tmp += a_n2m1_m2 * ret[idx_i(n2 - 1, m2), i_n1]
                    ret[i_n2p, i_n1] = tmp / a_n2_m2
                else:
                    tmp = -a(n1, m1) * ret[i_n1p, i_n2] + a(n1 - 1, m1) * ret[i_n1m, i_n2]
                    if i > 0:
                        tmp += a_n2m1_m2 * ret[i_n1, idx_i(n2 - 1, m2)]
                    ret[i_n1, i_n2p] = tmp / a_n2_m2

    @compile_fn
    def fill_translation(
        kr: Any,
        theta: Any,
        phi: Any,
        same: bool,
        n_end: int,
        radial_buf: Any,
        ret: Any,
    ) -> None:
        n_full = 2 * n_end - 1
        # Stage RS_all into contiguous row 0, then scatter sectorial init into col 0
        fill_rs(kr, theta, phi, not same, n_full, radial_buf, ret[0])
        for nd in range(n_full):
            pref = m1pow(nd) * _SQRT_4PI
            for md in range(-nd, nd + 1):
                ret[idx_i(nd, md), 0] = pref * ret[0, idx_i(nd, -md)]
        for col in range(1, ret.shape[1]):
            ret[0, col] = 0.0j

        for m in range(2 * n_end - 2):
            n = m
            i_nm = idx_i(n, m)
            i_np_mp = idx_i(n + 1, m + 1)
            denom = b(n + 1, -m - 1)
            for nd in range(2 * n_end - n - 2):
                for md in range(-nd, nd + 1):
                    tmp = -b(nd + 1, md - 1) * ret[idx_i(nd + 1, md - 1), i_nm]
                    if abs(md - 1) <= nd - 1:
                        tmp += b(nd, -md) * ret[idx_i(nd - 1, md - 1), i_nm]
                    ret[idx_i(nd, md), i_np_mp] = tmp / denom

        for m_pos in range(2 * n_end - 2):
            m = -m_pos
            n = m_pos
            i_nm = idx_i(n, m)
            i_np_mm = idx_i(n + 1, m - 1)
            denom = b(n + 1, m - 1)
            for nd in range(2 * n_end - n - 2):
                for md in range(-nd, nd + 1):
                    tmp = -b(nd + 1, -md - 1) * ret[idx_i(nd + 1, md + 1), i_nm]
                    if abs(md + 1) <= nd - 1:
                        tmp += b(nd, md) * ret[idx_i(nd - 1, md + 1), i_nm]
                    ret[idx_i(nd, md), i_np_mm] = tmp / denom

        for m in range(-2 * n_end + 2, 2 * n_end - 1):
            n = -m if m < 0 else m
            i_nm = idx_i(n, m)
            i_n_mm = idx_i(n, -m)
            for nd in range(n_full):
                sign = m1pow(n + nd)
                for md in range(-nd, nd + 1):
                    ret[i_nm, idx_i(nd, md)] = sign * ret[idx_i(nd, -md), i_n_mm]

        for m in range(-n_end + 1, n_end):
            mabs = -m if m < 0 else m
            for md in range(-n_end + 1, n_end):
                mdabs = -md if md < 0 else md
                mlarger = mabs if mabs > mdabs else mdabs
                n_iter = n_end - mlarger - 1
                fill_recurrence(ret, n_end, md, m, mlarger, n_iter, True)
                fill_recurrence(ret, n_end, m, md, mlarger, n_iter, False)

    return fill_rs, fill_translation
