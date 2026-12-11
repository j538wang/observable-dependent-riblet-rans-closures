"""Harmonic Stokes test for first/second/third-order EBC truncations.

This is a Python/SciPy translation of Appendix C and ``test.cpl`` from
Luchini & Chung (JFM, 2026).  A quasi-periodic, unsteady 3-D Stokes problem is
solved over the explicit riblet.  Its outer velocity is compared with the
velocity produced by each truncation of equation (7.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import splu

from .solver import CoefficientSolver


P, V, W, U = 0, 1, 2, 3
CONT, VMOM, WMOM, UMOM = 0, 1, 2, 3


@dataclass(frozen=True)
class HarmonicForcing:
    uz0: complex = 0.480125 - 0.754587j
    vz0: complex = 0.268092 - 1.27046j
    p0: complex = 0.592799 - 0.367651j
    alpha_outer: float = 0.835223
    beta_outer: float = 0.777775
    omega_outer: float = 1.26823


class TruncationTester:
    def __init__(self, cell: CoefficientSolver, coefficients: dict[str, float]):
        self.cell = cell
        self.c = coefficients
        self.ny, self.nz = cell.ny, cell.nz
        self.dy, self.dz = cell.dy, cell.dz

    def _id(self, iz: int, iy: int, variable: int) -> int:
        return 4 * (iz * self.ny + (iy % self.ny)) + variable

    def _build_exact_matrix(self, alpha: float, beta: float, omega: float):
        n = 4 * (self.nz + 1) * self.ny
        a = lil_matrix((n, n), dtype=complex)
        a.setdiag(np.full(n, 1 / self.dz, dtype=complex))
        dy, dz = self.dy, self.dz
        dy2, dz2 = dy**2, dz**2
        center = -2 / dy2 - 2 / dz2 - alpha**2 - beta**2 - 1j * omega
        for iz in range(1, self.nz):
            for iy in range(self.ny):
                # Streamwise momentum.
                row = self._id(iz, iy, UMOM)
                a.rows[row], a.data[row] = [], []
                a[row, self._id(iz, iy + 1, U)] = 1 / dy2 - 1j * beta / dy
                a[row, self._id(iz, iy - 1, U)] = 1 / dy2 + 1j * beta / dy
                a[row, self._id(iz + 1, iy, U)] = 1 / dz2
                a[row, self._id(iz - 1, iy, U)] = 1 / dz2
                a[row, self._id(iz, iy, U)] = center
                a[row, self._id(iz, iy, P)] = 1j * alpha

                # Spanwise momentum.
                row = self._id(iz, iy, VMOM)
                a.rows[row], a.data[row] = [], []
                a[row, self._id(iz, iy + 1, V)] = 1 / dy2 - 1j * beta / dy
                a[row, self._id(iz, iy - 1, V)] = 1 / dy2 + 1j * beta / dy
                a[row, self._id(iz + 1, iy, V)] = 1 / dz2
                a[row, self._id(iz - 1, iy, V)] = 1 / dz2
                a[row, self._id(iz, iy, V)] = center
                a[row, self._id(iz, iy + 1, P)] = 1j * beta / 2 - 1 / dy
                a[row, self._id(iz, iy, P)] = 1j * beta / 2 + 1 / dy

                # Wall-normal momentum.
                row = self._id(iz, iy, WMOM)
                a.rows[row], a.data[row] = [], []
                a[row, self._id(iz, iy + 1, W)] = 1 / dy2 - 1j * beta / dy
                a[row, self._id(iz, iy - 1, W)] = 1 / dy2 + 1j * beta / dy
                a[row, self._id(iz + 1, iy, W)] = 1 / dz2
                a[row, self._id(iz - 1, iy, W)] = 1 / dz2
                a[row, self._id(iz, iy, W)] = center
                a[row, self._id(iz + 1, iy, P)] = -1 / dz
                a[row, self._id(iz, iy, P)] = 1 / dz

                # Continuity, using the sign convention of test.cpl.
                row = self._id(iz, iy, CONT)
                a.rows[row], a.data[row] = [], []
                a[row, self._id(iz, iy, U)] = -1j * alpha
                a[row, self._id(iz, iy - 1, V)] = -1j * beta / 2 - 1 / dy
                a[row, self._id(iz, iy, V)] = -1j * beta / 2 + 1 / dy
                a[row, self._id(iz - 1, iy, W)] = -1 / dz
                a[row, self._id(iz, iy, W)] = 1 / dz

        for iy in range(self.ny):
            # Upper plane: p, u_z and v_z are imposed.  The last row enforces
            # the discrete continuity relation for w_z.
            row = self._id(self.nz, iy, CONT)
            a.rows[row], a.data[row] = [self._id(self.nz, iy, P)], [1.0 + 0j]
            row = self._id(self.nz, iy, UMOM)
            a.rows[row], a.data[row] = [], []
            a[row, self._id(self.nz, iy, U)] = 1 / dz
            a[row, self._id(self.nz - 1, iy, U)] = -1 / dz
            row = self._id(self.nz, iy, VMOM)
            a.rows[row], a.data[row] = [], []
            a[row, self._id(self.nz, iy, V)] = 1 / dz
            a[row, self._id(self.nz - 1, iy, V)] = -1 / dz
            row = self._id(self.nz, iy, WMOM)
            a.rows[row], a.data[row] = [], []
            a[row, self._id(self.nz, iy, W)] = 1 / dz
            a[row, self._id(self.nz - 1, iy, W)] = -1 / dz
            a[row, self._id(self.nz, iy, U)] = -1j * alpha
            a[row, self._id(self.nz, iy - 1, V)] = -1j * beta / 2 - 1 / dy
            a[row, self._id(self.nz, iy, V)] = -1j * beta / 2 + 1 / dy

            # Lower pressure Neumann row; velocity rows retain zero Dirichlet.
            row = self._id(0, iy, CONT)
            a.rows[row], a.data[row] = [], []
            a[row, self._id(0, iy, P)] = 1 / dz
            a[row, self._id(1, iy, P)] = -1 / dz

        self.cell._immersed_diagonal_correction(
            a,
            lambda iz, iy: self._id(iz, iy, UMOM),
            0.0,
            0.0,
            self.cell.laplace_even,
            self.cell._one,
            preserve_imaginary=True,
        )
        self.cell._immersed_diagonal_correction(
            a,
            lambda iz, iy: self._id(iz, iy, VMOM),
            dy / 2,
            0.0,
            self.cell.stokes_v,
            self.cell.stokes_p,
            preserve_imaginary=True,
        )
        self.cell._immersed_diagonal_correction(
            a,
            lambda iz, iy: self._id(iz, iy, WMOM),
            0.0,
            dz / 2,
            self.cell.stokes_w,
            self.cell.stokes_p,
            preserve_imaginary=True,
        )
        return a.tocsc()

    def _wall_values(
        self,
        order: int,
        alpha: float,
        beta: float,
        omega: float,
        forcing: HarmonicForcing,
    ) -> tuple[complex, complex, complex]:
        c = self.c
        uz, vz, p = forcing.uz0, forcing.vz0, forcing.p0
        u0 = c["h1"] * uz
        v0 = c["a1"] * vz
        w0 = 0j
        if order >= 2:
            u0 += -1j * beta * c["h2"] * uz - 1j * alpha * c["h2_px"] * p - 1j * alpha * c["h2_vxz"] * vz
            v0 += -1j * beta * c["a2"] * vz - 1j * beta * c["b2"] * p - 1j * alpha * c["f2"] * uz
            w0 += 1j * beta * c["c2"] * vz - 1j * alpha * c["g2"] * uz
        if order >= 3:
            u0 += (
                -beta**2 * c["h3"] * uz
                - alpha * beta * c["h3_pxy"] * p
                + c["h3_uzt"] * (alpha**2 + 1j * omega) * uz
                - c["h3_vxyz"] * alpha * beta * vz
                - c["h3_uxxz"] * alpha**2 * uz
            )
            v0 += (
                -c["a3"] * beta**2 * vz
                - beta**2 * c["b3"] * p
                + c["e3_vzt"] * (alpha**2 + 1j * omega) * vz
                - c["f3_uxyz"] * alpha * beta * uz
                - alpha**2 * c["f3_pxx"] * p
                - c["f3_vxxz"] * alpha**2 * vz
            )
            w0 += (
                beta**2 * c["c3"] * vz
                + c["d3"] * beta**2 * p
                - alpha * beta * c["g3_uxyz"] * uz
                - c["g3_pxx"] * alpha**2 * p
                - alpha**2 * c["g3_vxxz"] * vz
            )
        return u0, v0, w0

    def activation_diagnostics(
        self,
        epsilon: float,
        forcing: HarmonicForcing | None = None,
    ) -> dict[str, float | bool]:
        """Audit that the harmonic test exercises every required mechanism.

        ``alpha``, ``beta`` and ``omega`` are expressed in inner variables, as
        in Appendix C of the source paper.  The returned term magnitudes are
        complex-amplitude norms before the common physical velocity factor
        ``epsilon`` is restored.
        """

        forcing = forcing or HarmonicForcing()
        alpha = forcing.alpha_outer * epsilon
        beta = forcing.beta_outer * epsilon
        omega = forcing.omega_outer * epsilon**2
        c = self.c
        u1, v1, w1 = self._wall_values(1, alpha, beta, omega, forcing)
        u2, v2, w2 = self._wall_values(2, alpha, beta, omega, forcing)
        u3, v3, w3 = self._wall_values(3, alpha, beta, omega, forcing)
        pressure_x = -1j * alpha * c["h2_px"] * forcing.p0
        pressure_y = -1j * beta * c["b2"] * forcing.p0
        time_u = 1j * omega * c["h3_uzt"] * forcing.uz0
        time_v = 1j * omega * c["e3_vzt"] * forcing.vz0
        tangential_x = max(
            abs(alpha * forcing.uz0),
            abs(alpha * forcing.vz0),
            abs(alpha * forcing.p0),
        )
        tangential_y = max(
            abs(beta * forcing.uz0),
            abs(beta * forcing.vz0),
            abs(beta * forcing.p0),
        )
        second_order_transpiration = w2 - w1
        return {
            "epsilon": float(epsilon),
            "alpha": float(alpha),
            "beta": float(beta),
            "omega": float(omega),
            "streamwise_wavenumber_active": bool(alpha != 0),
            "spanwise_wavenumber_active": bool(beta != 0),
            "streamwise_tangential_derivative_amplitude": float(tangential_x),
            "spanwise_tangential_derivative_amplitude": float(tangential_y),
            "pressure_gradient_x_contribution": float(abs(pressure_x)),
            "pressure_gradient_y_contribution": float(abs(pressure_y)),
            "time_derivative_u_contribution": float(abs(time_u)),
            "time_derivative_v_contribution": float(abs(time_v)),
            "order1_transpiration_amplitude": float(abs(w1)),
            "order2_transpiration_increment_amplitude": float(abs(second_order_transpiration)),
            "order2_transpiration_amplitude": float(abs(w2)),
            "order3_transpiration_increment_amplitude": float(abs(w3 - w2)),
            "all_required_terms_active": bool(
                alpha != 0
                and beta != 0
                and omega != 0
                and tangential_x > 0
                and tangential_y > 0
                and abs(pressure_x) > 0
                and abs(pressure_y) > 0
                and abs(time_u) > 0
                and abs(time_v) > 0
                and abs(second_order_transpiration) > 0
            ),
        }

    def _outer_solution(
        self,
        order: int,
        alpha: float,
        beta: float,
        omega: float,
        forcing: HarmonicForcing,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nz, dz = self.nz, self.dz
        u0, v0, w0 = self._wall_values(order, alpha, beta, omega, forcing)
        uz, vz, p0 = forcing.uz0, forcing.vz0, forcing.p0
        sz = int(np.floor(nz - self.cell.ztop / dz))
        dsz = sz * dz - (nz * dz - self.cell.ztop)
        su = np.zeros(nz + 1, complex)
        sv = np.zeros(nz + 1, complex)
        sw = np.zeros(nz + 1, complex)
        sp = np.zeros(nz + 1, complex)
        k2t = alpha**2 + beta**2 + 1j * omega
        su[sz] = u0 + uz * dsz + (-1j * alpha * p0 + k2t * u0) * dsz**2 / 2 + (alpha * (alpha * uz + beta * vz) + k2t * uz) * dsz**3 / 6
        sv[sz] = v0 + vz * dsz + (-1j * beta * p0 + k2t * v0) * dsz**2 / 2 + (beta * (alpha * uz + beta * vz) + k2t * vz) * dsz**3 / 6
        sw[sz] = w0 + (1j * alpha * u0 + 1j * beta * v0) * (dsz + dz / 2) + (1j * alpha * uz + 1j * beta * vz) * (dsz + dz / 2) ** 2 / 2 + (alpha**2 + beta**2) * p0 * ((dsz + dz / 2) ** 3 - dz**2 * (dsz + dz / 2) / 4) / 6
        sp[sz + 1] = p0 + ((1j * alpha * uz + 1j * beta * vz) - k2t * w0) * (dsz + dz) + (alpha**2 + beta**2) * p0 * (dsz + dz) ** 2 / 2
        su[sz + 1] = u0 + uz * (dsz + dz) + (-1j * alpha * p0 + k2t * u0) * (dsz + dz) ** 2 / 2 + (alpha * (alpha * uz + beta * vz) + k2t * uz) * (dsz + dz) ** 3 / 6
        sv[sz + 1] = v0 + vz * (dsz + dz) + (-1j * beta * p0 + k2t * v0) * (dsz + dz) ** 2 / 2 + (beta * (alpha * uz + beta * vz) + k2t * vz) * (dsz + dz) ** 3 / 6
        sw[sz + 1] = sw[sz] + dz * (1j * alpha * su[sz + 1] + 1j * beta * sv[sz + 1])
        for n in range(sz + 1, nz):
            su[n + 1] = 2 * su[n] - su[n - 1] + dz**2 * (k2t * su[n] - 1j * alpha * sp[n])
            sv[n + 1] = 2 * sv[n] - sv[n - 1] + dz**2 * (k2t * sv[n] - 1j * beta * sp[n])
            sw[n + 1] = sw[n] + dz * (1j * alpha * su[n + 1] + 1j * beta * sv[n + 1])
            sp[n + 1] = sp[n] + dz * ((sw[n + 1] - 2 * sw[n] + sw[n - 1]) / dz**2 - k2t * sw[n])
        return su, sv, sw, sp

    def _outer_rhs(
        self,
        su: np.ndarray,
        sv: np.ndarray,
        sp: np.ndarray,
    ) -> np.ndarray:
        rhs = np.zeros(4 * (self.nz + 1) * self.ny, complex)
        for iy in range(self.ny):
            rhs[self._id(self.nz, iy, CONT)] = sp[self.nz]
            rhs[self._id(self.nz, iy, UMOM)] = (
                su[self.nz] - su[self.nz - 1]
            ) / self.dz
            rhs[self._id(self.nz, iy, VMOM)] = (
                sv[self.nz] - sv[self.nz - 1]
            ) / self.dz
        return rhs

    def _mass_diagnostics(
        self,
        q: np.ndarray,
        alpha: float,
        beta: float,
    ) -> dict[str, float]:
        """Return residuals of the exact staggered-grid continuity stencil."""

        u = q[1 : self.nz, :, U]
        v = q[1 : self.nz, :, V]
        w_here = q[1 : self.nz, :, W]
        w_below = q[0 : self.nz - 1, :, W]
        v_left = np.roll(v, 1, axis=1)
        term_u = -1j * alpha * u
        term_v_left = (-1j * beta / 2 - 1 / self.dy) * v_left
        term_v_here = (-1j * beta / 2 + 1 / self.dy) * v
        term_w = (w_here - w_below) / self.dz
        divergence = term_u + term_v_left + term_v_here + term_w
        scale = np.max(
            np.abs(term_u)
            + np.abs(term_v_left)
            + np.abs(term_v_here)
            + np.abs(term_w)
        )

        # Summing the staggered stencil over the periodic cell eliminates the
        # Y-difference exactly; this is the plane-integrated mass balance.
        plane_balance = (
            -1j * alpha * u.mean(axis=1)
            - 1j * beta * v.mean(axis=1)
            + (w_here.mean(axis=1) - w_below.mean(axis=1)) / self.dz
        )

        v_top = q[self.nz, :, V]
        top_balance = (
            (q[self.nz, :, W] - q[self.nz - 1, :, W]) / self.dz
            - 1j * alpha * q[self.nz, :, U]
            + (-1j * beta / 2 - 1 / self.dy) * np.roll(v_top, 1)
            + (-1j * beta / 2 + 1 / self.dy) * v_top
        )
        return {
            "max_abs_discrete_divergence": float(np.max(np.abs(divergence))),
            "rms_discrete_divergence": float(
                np.sqrt(np.mean(np.abs(divergence) ** 2))
            ),
            "max_relative_discrete_divergence": float(
                np.max(np.abs(divergence)) / max(float(scale), np.finfo(float).tiny)
            ),
            "max_abs_plane_integrated_mass_residual": float(
                np.max(np.abs(plane_balance))
            ),
            "max_abs_top_boundary_mass_residual": float(
                np.max(np.abs(top_balance))
            ),
        }

    @staticmethod
    def macro_mean_harmonic_flux(amplitude: complex, points: int = 64) -> float:
        """Numerically average one non-zero (x,y) Fourier mode over its periods."""

        if points < 4:
            raise ValueError("points must be at least 4")
        phase = 2 * np.pi * np.arange(points) / points
        field = np.real(
            amplitude
            * np.exp(-1j * (phase[:, np.newaxis] + phase[np.newaxis, :]))
        )
        return float(field.mean())

    def evaluate_epsilon(
        self,
        epsilon: float,
        orders: Iterable[int] = (1, 2, 3),
        forcing: HarmonicForcing | None = None,
    ) -> list[dict[str, float]]:
        """Evaluate several EBC orders while reusing one exact Stokes factorisation."""

        forcing = forcing or HarmonicForcing()
        requested = tuple(orders)
        if not requested or any(order not in (1, 2, 3) for order in requested):
            raise ValueError("orders must be a non-empty subset of (1, 2, 3)")
        alpha = forcing.alpha_outer * epsilon
        beta = forcing.beta_outer * epsilon
        omega = forcing.omega_outer * epsilon**2
        lu = splu(self._build_exact_matrix(alpha, beta, omega))

        outer_solutions = {
            order: self._outer_solution(order, alpha, beta, omega, forcing)
            for order in requested
        }
        rhs_matrix = np.column_stack(
            [self._outer_rhs(*outer_solutions[order][:2], outer_solutions[order][3]) for order in requested]
        )
        exact_solutions = lu.solve(rhs_matrix)
        rows = []
        for column, order in enumerate(requested):
            su, sv, sw, _sp = outer_solutions[order]
            q = exact_solutions[:, column].reshape((self.nz + 1, self.ny, 4))
            exact_velocity = np.array(
                [
                    q[self.nz, :, U].mean(),
                    q[self.nz, :, V].mean(),
                    q[self.nz - 1, :, W].mean(),
                ]
            )
            homogenised_velocity = np.array(
                [su[self.nz], sv[self.nz], sw[self.nz - 1]]
            )
            component_error = np.abs(exact_velocity - homogenised_velocity)
            inner_error = float(np.linalg.norm(component_error))
            reference_norm = float(np.linalg.norm(exact_velocity))
            mass = self._mass_diagnostics(q, alpha, beta)
            wall_w = self._wall_values(order, alpha, beta, omega, forcing)[2]
            rows.append(
                {
                    "epsilon": float(epsilon),
                    "order": order,
                    "err_u": float(component_error[0]),
                    "err_v": float(component_error[1]),
                    "err_w": float(component_error[2]),
                    # Backward-compatible name: this is the error in inner
                    # velocity amplitude used in the paper's convergence plot.
                    "error": inner_error,
                    "inner_amplitude_error": inner_error,
                    "relative_error": inner_error
                    / max(reference_norm, np.finfo(float).tiny),
                    "physical_absolute_error": float(epsilon * inner_error),
                    "exact_velocity_norm": reference_norm,
                    "wall_transpiration_amplitude": float(abs(wall_w)),
                    "macro_mean_wall_transpiration": self.macro_mean_harmonic_flux(
                        wall_w
                    ),
                    **mass,
                }
            )
        return rows

    def error(self, epsilon: float, order: int, forcing: HarmonicForcing | None = None) -> dict[str, float]:
        return self.evaluate_epsilon(epsilon, orders=(order,), forcing=forcing)[0]


def fitted_slope(
    rows: list[dict[str, float]],
    lower: float = 1e-12,
    upper: float = 3e-3,
    max_epsilon: float = 0.1,
    value_key: str = "error",
    selection_key: str = "error",
) -> float:
    selected = [
        r for r in rows
        if lower <= r[selection_key] <= upper and r["epsilon"] <= max_epsilon
    ]
    if len(selected) < 3:
        selected = rows[1:-1]
    x = np.log10([r["epsilon"] for r in selected])
    y = np.log10([r[value_key] for r in selected])
    return float(np.polyfit(x, y, 1)[0])
