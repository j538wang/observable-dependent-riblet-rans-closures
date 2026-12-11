"""Finite-difference cell solvers for Luchini & Chung (JFM, 2026).

The implementation is an independent Python/SciPy translation of the authors'
public CPL programs.  It retains their staggered-grid Poisson/Stokes systems,
immersed-boundary diagonal correction and coefficient definitions.  Solid momentum
rows retain their pressure-gradient coupling and use a large negative diagonal
penalty.  The CPL code uses ``-1E20``; ``-1E12`` is numerically equivalent at the
present resolutions but avoids loss of precision in SuperLU equilibration.

Coordinates are nondimensionalised by the riblet period, so every coefficient
returned here is nondimensional.  In dimensional boundary conditions an order
``n`` coefficient is multiplied by ``s**n``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import atan, atan2, cos, pi, sin, sqrt, tan
from typing import Callable, Iterable

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csc_matrix, lil_matrix
from scipy.sparse.linalg import splu


P, V, W = 0, 1, 2
CONT, VMOM, WMOM = 0, 1, 2


coefficient_names = (
    "h1", "a1",
    "h2", "h2_px", "h2_vxz", "a2", "b2", "c2", "f2", "g2",
    "h3", "h3_uzt", "h3_nl", "h3_vxyz", "h3_pxy", "h3_uxxz",
    "a3", "b3", "c3", "d3", "e3_vzt", "e3_nl",
    "f3_uxyz", "f3_pxx", "f3_vxxz",
    "g3_uxyz", "g3_pxx", "g3_vxxz",
)

coefficient_order = {
    **{name: 1 for name in ("h1", "a1")},
    **{
        name: 2
        for name in ("h2", "h2_px", "h2_vxz", "a2", "b2", "c2", "f2", "g2")
    },
    **{
        name: 3
        for name in coefficient_names
        if name
        not in (
            "h1",
            "a1",
            "h2",
            "h2_px",
            "h2_vxz",
            "a2",
            "b2",
            "c2",
            "f2",
            "g2",
        )
    },
}


def physical_dimension(name: str) -> str:
    """Return the dimensional multiplier for a coefficient in the EBC.

    Cell coefficients are computed using the riblet period as unit length.
    Restoring dimensions therefore multiplies an order-n coefficient by
    ``s**n``.
    """

    try:
        return f"length^{coefficient_order[name]}"
    except KeyError as exc:
        raise ValueError(f"Unknown coefficient {name!r}") from exc


@dataclass(frozen=True)
class Geometry:
    """One period of a two-dimensional riblet profile."""

    name: str

    @staticmethod
    def supported() -> tuple[str, ...]:
        return (
            "triangular30",
            "triangular60",
            "triangular90",
            "trapezoidal30",
            "sawtooth",
            "kit_dr_1a",
            "kit_dr_1b",
            "kit_dr_2",
        )

    def parameters(self, dz: float) -> dict[str, float]:
        if self.name in {"triangular30", "triangular60", "triangular90"}:
            tip_angles = {
                "triangular30": pi / 6,
                "triangular60": pi / 3,
                "triangular90": pi / 2,
            }
            vertangle = tip_angles[self.name]
            vertdelta = 0.0
            verty = 0.5
            vertz = 0.5 * tan((pi - vertangle) / 2) + 1.0e-8
            tanvert = tan((pi - vertangle) / 2)
        elif self.name == "trapezoidal30":
            vertangle = pi / 6
            vertdelta = 0.0
            verty = 0.5
            vertz = 0.500000001
            tanvert = tan((pi - vertangle) / 2)
        elif self.name == "sawtooth":
            verty = 0.5
            vertz = 0.500000001
            tanvert = 2.0
            vertangle = atan(tanvert)
            vertdelta = vertangle / 2
        elif self.name in {"kit_dr_1a", "kit_dr_1b", "kit_dr_2"}:
            # Idealised nominal profiles from table 2 of von Deyn, Gatti &
            # Frohnapfel (JFM 951, A16, 2022). The source reports local foil
            # imperfections; measured microgeometry is not supplied per run.
            # ``s_over_sr`` is the period to
            # ridge-base-width ratio.  Hence the half base width is
            # 1/(2*s_over_sr) and the side slope is 2*(h/s)*s_over_sr.
            # The 1e-9 shift follows the original CPL geometry convention and
            # prevents a grid point from lying exactly on the vertex.
            public_geometry = {
                "kit_dr_1a": {"h_over_s": 0.090 / 0.086, "s_over_sr": 1.0},
                "kit_dr_1b": {"h_over_s": 0.180 / 0.170, "s_over_sr": 1.0},
                "kit_dr_2": {"h_over_s": 0.294 / 0.614, "s_over_sr": 2.07},
            }[self.name]
            verty = 0.5
            vertz = public_geometry["h_over_s"] + 1.0e-9
            tanvert = (
                2.0
                * public_geometry["h_over_s"]
                * public_geometry["s_over_sr"]
            )
            vertangle = pi - 2.0 * atan(tanvert)
            vertdelta = 0.0
        else:
            raise ValueError(f"Unsupported geometry {self.name!r}")
        return {
            "vertangle": vertangle,
            "vertdelta": vertdelta,
            "verty": verty,
            "vertz": vertz,
            "tanvert": tanvert,
            "dz": dz,
        }


class CoefficientSolver:
    """Compute all coefficients in the third-order equivalent boundary condition."""

    def __init__(self, geometry: str, ny: int = 40, height_periods: float = 3.0):
        if ny < 12 or ny % 2:
            raise ValueError("ny must be an even integer >= 12")
        self.geometry = Geometry(geometry)
        self.ny = int(ny)
        self.nz = int(round(height_periods * ny))
        self.dy = 1.0 / self.ny
        self.dz = self.dy
        self.par = self.geometry.parameters(self.dz)
        self.verty = self.par["verty"]
        self.vertz = self.par["vertz"]
        self.ztop = self.nz * self.dz - self.vertz
        self.ztopm = self.ztop - self.dz / 2
        self._poisson_lu: splu | None = None
        self._stokes_lu: splu | None = None
        self.solid_penalty = -1.0e12

    # ------------------------------------------------------------------ geometry
    def in_body(self, y: float, z: float) -> bool:
        p = self.par
        if self.geometry.name in {
            "triangular30",
            "triangular60",
            "triangular90",
            "trapezoidal30",
            "kit_dr_1a",
            "kit_dr_1b",
            "kit_dr_2",
        }:
            return z <= p["vertz"] - abs(y - p["verty"]) * p["tanvert"]
        if y <= p["verty"]:
            return z <= p["vertz"] + (y - p["verty"]) / p["tanvert"]
        return z <= p["vertz"] + (y - 1.0 - p["verty"]) / p["tanvert"]

    def _bisect_interface(self, f: Callable[[float], bool], s1: float, s2: float) -> float:
        f1, f2 = f(s1), f(s2)
        if f1 == f2:
            raise RuntimeError(f"Interface is not bracketed by ({s1}, {s2})")
        for _ in range(50):
            mid = 0.5 * (s1 + s2)
            if abs(s2 - s1) < 1.0e-10:
                return mid
            if f(mid) == f1:
                s1 = mid
            else:
                s2 = mid
        return 0.5 * (s1 + s2)

    # ---------------------------------------------------------- singular functions
    @cached_property
    def extangle(self) -> float:
        return 2 * pi - self.par["vertangle"]

    def _theta_r2(self, y: float, z: float) -> tuple[float, float]:
        r2 = (y - self.verty) ** 2 + (z - self.vertz) ** 2
        theta = atan2(y - self.verty, z - self.vertz) - self.par["vertdelta"]
        if theta < -pi:
            theta += 2 * pi
        return theta, r2

    def laplace_even(self, y: float, z: float) -> float:
        theta, r2 = self._theta_r2(y, z)
        exponent = pi / self.extangle
        return r2 ** (exponent / 2) * cos(exponent * theta)

    @cached_property
    def stokes_exponent(self) -> float:
        fun = lambda x: sin(x * self.extangle) + x * sin(self.extangle)
        lo = 0.49
        hi = 1.01 - (self.extangle - pi) / (2 * pi)
        return float(brentq(fun, lo, hi))

    @cached_property
    def stokes_b(self) -> float:
        e = self.stokes_exponent
        return -cos((e + 1) * self.extangle / 2) / cos((e - 1) * self.extangle / 2)

    def stokes_psi(self, y: float, z: float) -> float:
        theta, r2 = self._theta_r2(y, z)
        e = self.stokes_exponent
        return r2 ** ((e + 1) / 2) * (
            cos((e + 1) * theta) + self.stokes_b * cos((e - 1) * theta)
        )

    def stokes_v(self, y: float, z: float) -> float:
        return (self.stokes_psi(y, z + self.dz / 2) - self.stokes_psi(y, z - self.dz / 2)) / self.dz

    def stokes_w(self, y: float, z: float) -> float:
        return (self.stokes_psi(y - self.dy / 2, z) - self.stokes_psi(y + self.dy / 2, z)) / self.dy

    def stokes_p(self, y: float, z: float) -> float:
        theta, r2 = self._theta_r2(y, z)
        if r2 < self.dz**2:
            return 0.0
        e = self.stokes_exponent
        return self.stokes_b * 4 * e * r2 ** ((e - 1) / 2) * sin((e - 1) * theta)

    @staticmethod
    def _one(_y: float, _z: float) -> float:
        return 1.0

    # ------------------------------------------------------------- matrix helpers
    def _cell(self, iz: int, iy: int) -> int:
        return iz * self.ny + (iy % self.ny)

    def _sid(self, iz: int, iy: int, variable: int) -> int:
        return 3 * self._cell(iz, iy) + variable

    def _immersed_diagonal_correction(
        self,
        mat: lil_matrix,
        row_index: Callable[[int, int], int],
        dispy: float,
        dispz: float,
        local_solution: Callable[[float, float], float],
        local_pressure: Callable[[float, float], float],
        preserve_imaginary: bool = False,
    ) -> None:
        """Translate ``calcimbc`` from the public CPL implementation."""

        dy, dz = self.dy, self.dz
        for iz in range(1, self.nz):
            for iy in range(self.ny):
                y, z = iy * dy + dispy, iz * dz + dispz
                row = row_index(iz, iy)
                loc = local_solution(y, z)
                if self.in_body(y, z):
                    old = mat[row, row]
                    mat[row, row] = self.solid_penalty + (1j * old.imag if preserve_imaginary else 0)
                    continue
                if abs(loc) <= 1.0e-6:
                    continue
                correction = (2 / dy**2 + 2 / dz**2) * loc
                correction += (local_pressure(y + dispy, z) - local_pressure(y - dispy, z)) / dy
                correction += (local_pressure(y, z + dispz) - local_pressure(y, z - dispz)) / dz

                neighbours = (
                    (y - dy, z, dy, lambda s: self.in_body(s, z)),
                    (y + dy, z, dy, lambda s: self.in_body(s, z)),
                    (y, z - dz, dz, lambda s: self.in_body(y, s)),
                    (y, z + dz, dz, lambda s: self.in_body(y, s)),
                )
                for yn, zn, step, body_on_axis in neighbours:
                    if self.in_body(yn, zn):
                        if yn != y:
                            boundary = self._bisect_interface(body_on_axis, min(y, yn), max(y, yn))
                            dist = abs(boundary - y)
                            value = local_solution(boundary, z)
                        else:
                            boundary = self._bisect_interface(body_on_axis, min(z, zn), max(z, zn))
                            dist = abs(boundary - z)
                            value = local_solution(y, boundary)
                        if dist == 0:
                            old = mat[row, row]
                            mat[row, row] = self.solid_penalty + (1j * old.imag if preserve_imaginary else 0)
                            break
                        correction -= value / (dist * step)
                    else:
                        correction -= local_solution(yn, zn) / step**2
                else:
                    mat[row, row] = mat[row, row] + correction / loc

    # --------------------------------------------------------------- Poisson block
    def _build_poisson(self) -> csc_matrix:
        n = (self.nz + 1) * self.ny
        a = lil_matrix((n, n), dtype=float)
        # Default boundary rows are homogeneous Dirichlet; top is overwritten.
        a.setdiag(np.full(n, 1 / self.dz))
        dy2, dz2 = self.dy**2, self.dz**2
        for iz in range(1, self.nz):
            for iy in range(self.ny):
                row = self._cell(iz, iy)
                a.rows[row] = []
                a.data[row] = []
                a[row, self._cell(iz, iy - 1)] = 1 / dy2
                a[row, self._cell(iz, iy + 1)] = 1 / dy2
                a[row, self._cell(iz - 1, iy)] = 1 / dz2
                a[row, self._cell(iz + 1, iy)] = 1 / dz2
                a[row, row] = -2 / dy2 - 2 / dz2
                if self.in_body(iy * self.dy, iz * self.dz):
                    a[row, row] = self.solid_penalty
        for iy in range(self.ny):
            row = self._cell(self.nz, iy)
            a.rows[row] = []
            a.data[row] = []
            a[row, row] = 1 / self.dz
            a[row, self._cell(self.nz - 1, iy)] = -1 / self.dz
        self._immersed_diagonal_correction(
            a, self._cell, 0.0, 0.0, self.laplace_even, self._one
        )
        return a.tocsc()

    @property
    def poisson_lu(self) -> splu:
        if self._poisson_lu is None:
            self._poisson_lu = splu(self._build_poisson())
        return self._poisson_lu

    def _solve_poisson(self, rhs: np.ndarray) -> np.ndarray:
        sol = self.poisson_lu.solve(rhs.reshape(-1))
        return sol.reshape((self.nz + 1, self.ny))

    # ---------------------------------------------------------------- Stokes block
    def _build_stokes(self) -> csc_matrix:
        n = 3 * (self.nz + 1) * self.ny
        a = lil_matrix((n, n), dtype=float)
        a.setdiag(np.full(n, 1 / self.dz))
        dy, dz = self.dy, self.dz
        dy2, dz2 = dy**2, dz**2
        for iz in range(1, self.nz):
            for iy in range(self.ny):
                # Continuity: (v_i-v_{i-1})/dy + (w_i-w_{k-1})/dz = 0.
                row = self._sid(iz, iy, CONT)
                a.rows[row] = []
                a.data[row] = []
                a[row, self._sid(iz, iy, V)] = 1 / dy
                a[row, self._sid(iz, iy - 1, V)] = -1 / dy
                a[row, self._sid(iz, iy, W)] = 1 / dz
                a[row, self._sid(iz - 1, iy, W)] = -1 / dz

                # Spanwise momentum: Lap(v) - p_y = rhs.
                row = self._sid(iz, iy, VMOM)
                a.rows[row] = []
                a.data[row] = []
                a[row, self._sid(iz, iy - 1, V)] = 1 / dy2
                a[row, self._sid(iz, iy + 1, V)] = 1 / dy2
                a[row, self._sid(iz - 1, iy, V)] = 1 / dz2
                a[row, self._sid(iz + 1, iy, V)] = 1 / dz2
                a[row, self._sid(iz, iy, V)] = -2 / dy2 - 2 / dz2
                a[row, self._sid(iz, iy, P)] = 1 / dy
                a[row, self._sid(iz, iy + 1, P)] = -1 / dy
                if self.in_body((iy + 0.5) * dy, iz * dz):
                    a[row, self._sid(iz, iy, V)] = self.solid_penalty

                # Wall-normal momentum: Lap(w) - p_z = rhs.
                row = self._sid(iz, iy, WMOM)
                a.rows[row] = []
                a.data[row] = []
                a[row, self._sid(iz, iy - 1, W)] = 1 / dy2
                a[row, self._sid(iz, iy + 1, W)] = 1 / dy2
                a[row, self._sid(iz - 1, iy, W)] = 1 / dz2
                a[row, self._sid(iz + 1, iy, W)] = 1 / dz2
                a[row, self._sid(iz, iy, W)] = -2 / dy2 - 2 / dz2
                a[row, self._sid(iz, iy, P)] = 1 / dz
                a[row, self._sid(iz + 1, iy, P)] = -1 / dz
                if self.in_body(iy * dy, (iz + 0.5) * dz):
                    a[row, self._sid(iz, iy, W)] = self.solid_penalty

        for iy in range(self.ny):
            # Top: p=given, v_z=given and w_z+v_y=0.
            row = self._sid(self.nz, iy, CONT)
            a.rows[row], a.data[row] = [self._sid(self.nz, iy, P)], [1.0]
            row = self._sid(self.nz, iy, VMOM)
            a.rows[row] = []
            a.data[row] = []
            a[row, self._sid(self.nz, iy, V)] = 1 / dz
            a[row, self._sid(self.nz - 1, iy, V)] = -1 / dz
            row = self._sid(self.nz, iy, WMOM)
            a.rows[row] = []
            a.data[row] = []
            a[row, self._sid(self.nz, iy, W)] = 1 / dz
            a[row, self._sid(self.nz - 1, iy, W)] = -1 / dz
            a[row, self._sid(self.nz, iy, V)] = 1 / dy
            a[row, self._sid(self.nz, iy - 1, V)] = -1 / dy

            # Bottom pressure Neumann; v=w=0 remain default rows.
            row = self._sid(0, iy, CONT)
            a.rows[row] = []
            a.data[row] = []
            a[row, self._sid(0, iy, P)] = 1 / dz
            a[row, self._sid(1, iy, P)] = -1 / dz

        self._immersed_diagonal_correction(
            a,
            lambda iz, iy: self._sid(iz, iy, VMOM),
            dy / 2,
            0.0,
            self.stokes_v,
            self.stokes_p,
        )
        self._immersed_diagonal_correction(
            a,
            lambda iz, iy: self._sid(iz, iy, WMOM),
            0.0,
            dz / 2,
            self.stokes_w,
            self.stokes_p,
        )
        return a.tocsc()

    @property
    def stokes_lu(self) -> splu:
        if self._stokes_lu is None:
            self._stokes_lu = splu(self._build_stokes())
        return self._stokes_lu

    def _solve_stokes(self, rhs: np.ndarray) -> np.ndarray:
        sol = self.stokes_lu.solve(rhs.reshape(-1))
        return sol.reshape((self.nz + 1, self.ny, 3))

    # -------------------------------------------------------------- coefficient run
    def compute(self) -> dict[str, float]:
        """Compute the full first-, second- and third-order coefficient table."""

        nz, ny, dz, dy = self.nz, self.ny, self.dz, self.dy
        zt, ztm = self.ztop, self.ztopm
        result: dict[str, float] = {}

        # ----------------------------- scalar/Laplace hierarchy
        rhs = np.zeros((nz + 1, ny))
        rhs[nz, :] = 1.0
        phi1 = self._solve_poisson(rhs)
        h1 = float(phi1[nz].mean() - zt)
        result["h1"] = h1

        rhs.fill(0)
        rhs[1:nz] = (np.roll(phi1[1:nz], 1, axis=1) - np.roll(phi1[1:nz], -1, axis=1)) / dy
        phi21 = self._solve_poisson(rhs)
        h2 = float(phi21[nz].mean())
        result["h2"] = h2

        rhs.fill(0)
        rhs[1:nz] = 1.0
        rhs[nz] = (zt**2 - (zt - dz) ** 2) / (2 * dz)
        u22 = self._solve_poisson(rhs)
        h2_px = float(u22[nz].mean() - zt**2 / 2)
        result["h2_px"] = h2_px

        rhs.fill(0)
        rhs[1:nz] = (
            (np.roll(phi21[1:nz], 1, axis=1) - np.roll(phi21[1:nz], -1, axis=1)) / dy
            - phi1[1:nz]
        )
        rhs[nz] = -(zt**3 - (zt - dz) ** 3) / (6 * dz) - h1 * (zt**2 - (zt - dz) ** 2) / (2 * dz)
        phi31 = self._solve_poisson(rhs)
        h3 = float(phi31[nz].mean() + zt**3 / 6 + h1 * zt**2 / 2)
        result["h3"] = h3

        rhs.fill(0)
        rhs[1:nz] = phi1[1:nz]
        rhs[nz] = (zt**3 - (zt - dz) ** 3) / (6 * dz) + h1 * (zt**2 - (zt - dz) ** 2) / (2 * dz)
        u33 = self._solve_poisson(rhs)
        result["h3_uzt"] = float(u33[nz].mean() - zt**3 / 6 - h1 * zt**2 / 2)

        # ----------------------------- transverse Stokes hierarchy
        srhs = np.zeros((nz + 1, ny, 3))
        srhs[nz, :, VMOM] = 1.0
        var1 = self._solve_stokes(srhs)
        a1 = float(var1[nz, :, V].mean() - zt)
        c2 = float(var1[1:nz, :, V].sum() * dz / ny - ztm**2 / 2 - a1 * ztm)
        result["a1"], result["c2"] = a1, c2

        srhs.fill(0)
        pavg = 0.5 * (var1[:, :, P] + np.roll(var1[:, :, P], -1, axis=1))
        dvd_y2 = (np.roll(var1[:, :, V], 1, axis=1) - np.roll(var1[:, :, V], -1, axis=1)) / dy
        dwd_y2 = (np.roll(var1[:, :, W], 1, axis=1) - np.roll(var1[:, :, W], -1, axis=1)) / dy
        srhs[1:nz, :, VMOM] = pavg[1:nz] + dvd_y2[1:nz]
        srhs[1:nz, :, WMOM] = dwd_y2[1:nz]
        srhs[1:nz, :, CONT] = -0.5 * (np.roll(var1[1:nz, :, V], 1, axis=1) + var1[1:nz, :, V])
        srhs[nz, :, CONT] = -zt
        srhs[nz, :, WMOM] = -0.5 * (np.roll(var1[nz, :, V], 1) + var1[nz, :, V])
        var21 = self._solve_stokes(srhs)
        a2 = float(var21[nz, :, V].mean())
        c3 = float(var21[1:nz, :, V].sum() * dz / ny - a2 * ztm)
        result["a2"], result["c3"] = a2, c3

        srhs.fill(0)
        srhs[1:nz, :, VMOM] = 1.0
        srhs[nz, :, VMOM] = (zt**2 - (zt - dz) ** 2) / (2 * dz)
        var22 = self._solve_stokes(srhs)
        b2 = float(var22[nz, :, V].mean() - zt**2 / 2)
        d3 = float(
            var22[1:nz, :, V].sum() * dz / ny
            - (ztm**3 - dz**2 * ztm / 4) / 6
            - b2 * ztm
        )
        result["b2"], result["d3"] = b2, d3

        srhs.fill(0)
        v21 = var21[:, :, V]
        w21 = var21[:, :, W]
        p21 = var21[:, :, P]
        srhs[1:nz, :, VMOM] = (
            (np.roll(v21[1:nz], 1, axis=1) - np.roll(v21[1:nz], -1, axis=1)) / dy
            - var1[1:nz, :, V]
            + 0.5 * (p21[1:nz] + np.roll(p21[1:nz], -1, axis=1))
        )
        srhs[1:nz, :, WMOM] = (
            (np.roll(w21[1:nz], 1, axis=1) - np.roll(w21[1:nz], -1, axis=1)) / dy
            - var1[1:nz, :, W]
        )
        srhs[1:nz, :, CONT] = -0.5 * (np.roll(v21[1:nz], 1, axis=1) + v21[1:nz])
        srhs[nz, :, VMOM] = -(zt**3 - (zt - dz) ** 3) / (3 * dz) - a1 * (zt**2 - (zt - dz) ** 2) / (2 * dz)
        srhs[nz, :, WMOM] = -0.5 * (np.roll(v21[nz], 1) + v21[nz])
        var31 = self._solve_stokes(srhs)
        a3 = float(var31[nz, :, V].mean() + zt**3 / 3 + a1 * zt**2 / 2)
        result["a3"] = a3

        srhs.fill(0)
        v22 = var22[:, :, V]
        w22 = var22[:, :, W]
        p22 = var22[:, :, P]
        srhs[1:nz, :, VMOM] = (
            (np.roll(v22[1:nz], 1, axis=1) - np.roll(v22[1:nz], -1, axis=1)) / dy
            + 0.5 * (p22[1:nz] + np.roll(p22[1:nz], -1, axis=1))
        )
        srhs[1:nz, :, WMOM] = (np.roll(w22[1:nz], 1, axis=1) - np.roll(w22[1:nz], -1, axis=1)) / dy
        srhs[1:nz, :, CONT] = -0.5 * (np.roll(v22[1:nz], 1, axis=1) + v22[1:nz])
        srhs[nz, :, WMOM] = -0.5 * (np.roll(v22[nz], 1) + v22[nz])
        srhs[nz, :, CONT] = -zt**2 / 2
        var32 = self._solve_stokes(srhs)
        b3 = float(var32[nz, :, V].mean())
        result["b3"] = b3

        srhs.fill(0)
        srhs[1:nz, :, VMOM] = var1[1:nz, :, VMOM]
        srhs[1:nz, :, WMOM] = var1[1:nz, :, WMOM]
        srhs[nz, :, VMOM] = (zt**3 - (zt - dz) ** 3) / (6 * dz) + a1 * (zt**2 - (zt - dz) ** 2) / (2 * dz)
        var33 = self._solve_stokes(srhs)
        result["e3_vzt"] = float(var33[nz, :, V].mean() - zt**3 / 6 - a1 * zt**2 / 2)

        srhs.fill(0)
        v1, w1 = var1[:, :, V], var1[:, :, W]
        vp = np.roll(v1, -1, axis=1)
        vm = np.roll(v1, 1, axis=1)
        wp = np.roll(w1, -1, axis=1)
        wm = np.roll(w1, 1, axis=1)
        srhs[1:nz, :, VMOM] = (
            ((vp[1:nz] + v1[1:nz]) ** 2 - (vm[1:nz] + v1[1:nz]) ** 2) / (4 * dy)
            + ((w1[1:nz] + wp[1:nz]) * (v1[1:nz] + v1[2:nz + 1])
               - (w1[0:nz - 1] + wp[0:nz - 1]) * (v1[1:nz] + v1[0:nz - 1])) / (4 * dz)
        )
        srhs[1:nz, :, WMOM] = (
            ((v1[1:nz] + v1[2:nz + 1]) * (w1[1:nz] + wp[1:nz])
             - (vm[1:nz] + np.roll(v1[2:nz + 1], 1, axis=1)) * (wm[1:nz] + w1[1:nz])) / (4 * dy)
            + ((w1[1:nz] + w1[2:nz + 1]) ** 2 - (w1[0:nz - 1] + w1[1:nz]) ** 2) / (4 * dz)
        )
        var34 = self._solve_stokes(srhs)
        result["e3_nl"] = float(var34[nz, :, V].mean())

        # ----------------------------- 3-D coupling hierarchy
        rhs.fill(0)
        rhs[1:nz] = var1[1:nz, :, P]
        u23 = self._solve_poisson(rhs)
        h2_vxz = float(u23[nz].mean())
        result["h2_vxz"] = h2_vxz

        srhs.fill(0)
        srhs[1:nz, :, CONT] = -phi1[1:nz]
        srhs[nz, :, WMOM] = -phi1[nz]
        srhs[nz, :, CONT] = -zt
        var23 = self._solve_stokes(srhs)
        f2 = float(var23[nz, :, V].mean())
        g2 = float(var23[nz - 1, :, W].mean() + ztm**2 / 2 + h1 * ztm)
        result["f2"], result["g2"] = f2, g2

        rhs.fill(0)
        flux_y = (
            var1[1:nz, :, V] * (phi1[1:nz] + np.roll(phi1[1:nz], -1, axis=1))
            - np.roll(var1[1:nz, :, V], 1, axis=1) * (phi1[1:nz] + np.roll(phi1[1:nz], 1, axis=1))
        ) / (2 * dy)
        flux_z = (
            var1[1:nz, :, W] * (phi1[1:nz] + phi1[2:nz + 1])
            - var1[0:nz - 1, :, W] * (phi1[1:nz] + phi1[0:nz - 1])
        ) / (2 * dz)
        rhs[1:nz] = flux_y + flux_z
        u34 = self._solve_poisson(rhs)
        result["h3_nl"] = float(u34[nz].mean())

        rhs.fill(0)
        rhs[1:nz] = var21[1:nz, :, P] - (np.roll(u23[1:nz], -1, axis=1) - np.roll(u23[1:nz], 1, axis=1)) / dy
        rhs[nz] = ((zt - dz) ** 3 - zt**3) / (6 * dz)
        u35 = self._solve_poisson(rhs)
        result["h3_vxyz"] = float(u35[nz].mean() + zt**3 / 6)

        rhs.fill(0)
        rhs[1:nz] = var22[1:nz, :, P] - (np.roll(u22[1:nz], -1, axis=1) - np.roll(u22[1:nz], 1, axis=1)) / dy
        u36 = self._solve_poisson(rhs)
        result["h3_pxy"] = float(u36[nz].mean())

        rhs.fill(0)
        rhs[1:nz] = var23[1:nz, :, P]
        rhs[nz] = ((zt - dz) ** 3 - zt**3) / (6 * dz)
        u37 = self._solve_poisson(rhs)
        result["h3_uxxz"] = float(u37[nz].mean() + zt**3 / 6)

        srhs.fill(0)
        srhs[1:nz, :, VMOM] = 0.5 * (var23[1:nz, :, P] + np.roll(var23[1:nz, :, P], -1, axis=1)) - (np.roll(var23[1:nz, :, V], -1, axis=1) - np.roll(var23[1:nz, :, V], 1, axis=1)) / dy
        srhs[1:nz, :, WMOM] = -(np.roll(var23[1:nz, :, W], -1, axis=1) - np.roll(var23[1:nz, :, W], 1, axis=1)) / dy
        srhs[1:nz, :, CONT] = -phi21[1:nz] - 0.5 * (var23[1:nz, :, V] + np.roll(var23[1:nz, :, V], 1, axis=1))
        srhs[nz, :, VMOM] = -(zt**3 - (zt - dz) ** 3) / (6 * dz)
        srhs[nz, :, WMOM] = -phi21[nz] - 0.5 * (var23[nz, :, V] + np.roll(var23[nz, :, V], 1))
        var35 = self._solve_stokes(srhs)
        f3_uxyz = float(var35[nz, :, V].mean() + zt**3 / 6)
        g3_uxyz = float(var35[nz - 1, :, W].mean() + (h2 + f2) * ztm)
        result["f3_uxyz"], result["g3_uxyz"] = f3_uxyz, g3_uxyz

        srhs.fill(0)
        srhs[1:nz, :, CONT] = -u22[1:nz]
        srhs[nz, :, WMOM] = -u22[nz]
        srhs[nz, :, CONT] = -zt**2 / 2
        var36 = self._solve_stokes(srhs)
        f3_pxx = float(var36[nz, :, V].mean())
        g3_pxx = float(var36[nz - 1, :, W].mean() + (ztm**3 - dz**2 * ztm / 4) / 6 + h2_px * ztm)
        result["f3_pxx"], result["g3_pxx"] = f3_pxx, g3_pxx

        srhs.fill(0)
        srhs[1:nz, :, CONT] = -u23[1:nz]
        srhs[nz, :, WMOM] = -u23[nz]
        var37 = self._solve_stokes(srhs)
        f3_vxxz = float(var37[nz, :, V].mean())
        g3_vxxz = float(var37[nz - 1, :, W].mean() + h2_vxz * ztm)
        result["f3_vxxz"], result["g3_vxxz"] = f3_vxxz, g3_vxxz

        # Coefficients whose analytic/numerical definitions already give zero.
        result.setdefault("h3_nl", 0.0)
        return {name: float(result[name]) for name in coefficient_names}


def identity_residuals(coefficients: dict[str, float]) -> dict[str, float]:
    """Return residuals of the exact coefficient identities in Appendix A."""

    c = coefficients
    return {
        "b2_plus_c2": c["b2"] + c["c2"],
        "g2_minus_h2_px": c["g2"] - c["h2_px"],
        "f2_plus_h2_vxz": c["f2"] + c["h2_vxz"],
        "b3_minus_c3": c["b3"] - c["c3"],
        "h3_pxy_plus_g3_uxyz": c["h3_pxy"] + c["g3_uxyz"],
        "f3_pxx_plus_g3_vxxz": c["f3_pxx"] + c["g3_vxxz"],
    }


def discrete_identity_residuals(coefficients: dict[str, float], dz: float) -> dict[str, float]:
    """Identity residuals after the two known ``dz**2/8`` corrections.

    The comments in ``ns3d.cpl`` and ``vwp.cpl`` expose the finite-volume
    half-cell correction.  It vanishes quadratically and is visible in the
    final six-digit table as the two-unit last-digit mismatch.
    """

    residuals = identity_residuals(coefficients)
    residuals["b2_plus_c2"] += dz**2 / 8
    residuals["g2_minus_h2_px"] -= dz**2 / 8
    return residuals


def symmetry_forbidden_names() -> tuple[str, ...]:
    """Coefficients greyed in equation (7.1) for left-right symmetry."""

    return (
        "h2", "h2_vxz", "a2", "f2", "h3_nl", "h3_pxy",
        "b3", "c3", "e3_nl", "f3_pxx", "g3_uxyz", "g3_vxxz",
    )
