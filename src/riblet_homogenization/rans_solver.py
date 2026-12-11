"""Manufactured and equilibrium wall-normal solvers for shifted RANS closures.

The equilibrium stress-layer solver is intentionally one-dimensional.  It
solves the published SST-2003m or standard-SA transport equations in the wall
normal direction under a prescribed total-shear gradient.  It is a solver-level
closure test, not a substitute for spatially developing 2-D/3-D RANS.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_bvp
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from .turbulence_bc import (
    SAConstants,
    SST2003Constants,
    sa_local_terms,
    sst_2003m_local_terms,
    sst_k_wall_exponent,
)


def _manufactured_profile(
    y: np.ndarray,
    l_t: float,
    exponent: float,
    curvature: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distance = y + l_t
    factor = 1.0 + curvature * y**2
    value = distance**exponent * factor
    first = (
        exponent * distance ** (exponent - 1.0) * factor
        + 2.0 * curvature * y * distance**exponent
    )
    second = (
        exponent
        * (exponent - 1.0)
        * distance ** (exponent - 2.0)
        * factor
        + 4.0
        * curvature
        * exponent
        * y
        * distance ** (exponent - 1.0)
        + 2.0 * curvature * distance**exponent
    )
    return value, first, second


def solve_manufactured_shifted_wall(
    intervals: int,
    l_t: float,
    exponent: float,
    bottom_condition: str = "robin",
    length: float = 1.0,
) -> dict[str, float | int | str]:
    """Solve a variable-coefficient manufactured scalar boundary problem.

    The equation is ``-(a q_y)_y + c q = f`` with an exact shifted-wall
    profile.  ``bottom_condition='robin'`` applies the exponent-aware boundary
    condition with a second-order one-sided derivative.  ``'dirichlet'`` is
    used for the finite EBC value of singular variables such as omega.
    """

    if intervals < 8:
        raise ValueError("at least eight intervals are required")
    if l_t <= 0 or exponent == 0 or length <= 0:
        raise ValueError("l_t and length must be positive; exponent non-zero")
    if bottom_condition not in ("robin", "dirichlet"):
        raise ValueError("bottom_condition must be robin or dirichlet")
    y = np.linspace(0.0, length, intervals + 1)
    spacing = length / intervals
    exact, exact_y, exact_yy = _manufactured_profile(y, l_t, exponent)
    diffusion = 1.0 + 0.2 * y
    reaction = 0.3 + 0.1 * y
    source = -(0.2 * exact_y + diffusion * exact_yy) + reaction * exact

    count = intervals + 1
    matrix = lil_matrix((count, count), dtype=float)
    rhs = source.copy()
    if bottom_condition == "robin":
        # q(0) - l_T/m q_y(0) = 0 with a second-order one-sided derivative.
        factor = l_t / (2.0 * spacing * exponent)
        matrix[0, 0] = 1.0 + 3.0 * factor
        matrix[0, 1] = -4.0 * factor
        matrix[0, 2] = factor
        rhs[0] = 0.0
    else:
        matrix[0, 0] = 1.0
        rhs[0] = exact[0]

    for index in range(1, intervals):
        a_minus = 1.0 + 0.2 * (y[index] - spacing / 2.0)
        a_plus = 1.0 + 0.2 * (y[index] + spacing / 2.0)
        matrix[index, index - 1] = -a_minus / spacing**2
        matrix[index, index] = (
            (a_minus + a_plus) / spacing**2 + reaction[index]
        )
        matrix[index, index + 1] = -a_plus / spacing**2
    matrix[-1, -1] = 1.0
    rhs[-1] = exact[-1]

    numerical = spsolve(matrix.tocsc(), rhs)
    error = numerical - exact
    if bottom_condition == "robin":
        derivative0 = (-3.0 * numerical[0] + 4.0 * numerical[1] - numerical[2]) / (
            2.0 * spacing
        )
        boundary_residual = numerical[0] - l_t * derivative0 / exponent
    else:
        boundary_residual = numerical[0] - exact[0]
    return {
        "intervals": int(intervals),
        "spacing": float(spacing),
        "l_T": float(l_t),
        "exponent": float(exponent),
        "bottom_condition": bottom_condition,
        "l2_error": float(np.sqrt(np.mean(error**2))),
        "linf_error": float(np.max(np.abs(error))),
        "bottom_value_error": float(abs(error[0])),
        "boundary_residual": float(abs(boundary_residual)),
    }


@dataclass(frozen=True)
class StressLayerCase:
    """Configuration for a one-dimensional equilibrium RANS stress layer."""

    model: str
    l_u: float
    l_t: float
    pressure_gradient: float = 0.0
    height: float = 80.0
    molecular_nu: float = 1.0
    k_exponent: float | None = None
    outer_k: float = 0.1
    outer_omega: float = 0.02
    outer_nu_tilde: float = 3.0
    points: int = 181
    tolerance: float = 2.0e-4
    max_nodes: int = 12000
    include_sa_ft2: bool = True

    def __post_init__(self) -> None:
        if self.model not in ("sst", "sa"):
            raise ValueError("model must be sst or sa")
        if self.l_t <= 0 or self.height <= 0 or self.molecular_nu <= 0:
            raise ValueError("l_t, height and molecular_nu must be positive")
        if min(1.0, 1.0 + self.pressure_gradient * self.height) <= 0:
            raise ValueError("the prescribed total shear must stay positive")


class EquilibriumStressLayerSolver:
    """Solve SST or SA transport in an imposed total-shear layer."""

    def __init__(self, case: StressLayerCase):
        self.case = case
        self.sst_constants = SST2003Constants()
        self.sa_constants = SAConstants()
        self.k_exponent = (
            sst_k_wall_exponent(self.sst_constants)
            if case.k_exponent is None
            else float(case.k_exponent)
        )
        self._source_scale = 1.0

    def total_shear(self, y: np.ndarray) -> np.ndarray:
        return 1.0 + self.case.pressure_gradient * y

    def _sst_point_closure(
        self,
        y: np.ndarray,
        k: np.ndarray,
        omega: np.ndarray,
        flux_k: np.ndarray,
        flux_omega: np.ndarray,
    ) -> dict[str, np.ndarray]:
        size = y.size
        # Collocation Newton steps can briefly propose infinite transport
        # fluxes.  Bounding only these trial values prevents a Python-level
        # exception while leaving the converged fluxes (orders of magnitude
        # smaller) unchanged.
        flux_k = np.nan_to_num(
            np.clip(flux_k, -1.0e12, 1.0e12),
            nan=0.0,
            posinf=1.0e12,
            neginf=-1.0e12,
        )
        flux_omega = np.nan_to_num(
            np.clip(flux_omega, -1.0e12, 1.0e12),
            nan=0.0,
            posinf=1.0e12,
            neginf=-1.0e12,
        )
        nu_t = np.maximum(k / omega, 1.0e-14)
        f1 = np.ones(size)
        terms: list[dict[str, float]] = []
        for _ in range(5):
            sigma_k = f1 * 0.85 + (1.0 - f1) * 1.0
            sigma_omega = (
                f1 * self.sst_constants.sigma_omega1
                + (1.0 - f1) * self.sst_constants.sigma_omega2
            )
            diffusivity_k = self.case.molecular_nu + sigma_k * nu_t
            diffusivity_omega = self.case.molecular_nu + sigma_omega * nu_t
            gradient_k = flux_k / diffusivity_k
            gradient_omega = flux_omega / diffusivity_omega
            strain = self.total_shear(y) / (self.case.molecular_nu + nu_t)
            terms = [
                sst_2003m_local_terms(
                    float(k[index]),
                    float(omega[index]),
                    float(abs(strain[index])),
                    float(y[index] + self.case.l_t),
                    molecular_nu=self.case.molecular_nu,
                    grad_k_dot_grad_omega=float(
                        np.clip(
                            gradient_k[index] * gradient_omega[index],
                            -1.0e20,
                            1.0e20,
                        )
                    ),
                    constants=self.sst_constants,
                )
                for index in range(size)
            ]
            nu_t = np.asarray([item["nu_t"] for item in terms])
            f1 = np.asarray([item["F1"] for item in terms])

        sigma_k = f1 * 0.85 + (1.0 - f1) * 1.0
        sigma_omega = (
            f1 * self.sst_constants.sigma_omega1
            + (1.0 - f1) * self.sst_constants.sigma_omega2
        )
        diffusivity_k = self.case.molecular_nu + sigma_k * nu_t
        diffusivity_omega = self.case.molecular_nu + sigma_omega * nu_t
        return {
            "nu_t": nu_t,
            "gradient_k": flux_k / diffusivity_k,
            "gradient_omega": flux_omega / diffusivity_omega,
            "production_k": np.asarray([item["production_k"] for item in terms]),
            "destruction_k": np.asarray([item["destruction_k"] for item in terms]),
            "production_omega": np.asarray(
                [item["production_omega"] for item in terms]
            ),
            "destruction_omega": np.asarray(
                [item["destruction_omega"] for item in terms]
            ),
            "cross_diffusion": np.asarray(
                [item["cross_diffusion"] for item in terms]
            ),
        }

    def _sst_ode(self, y: np.ndarray, state: np.ndarray) -> np.ndarray:
        log_k = np.clip(state[1], -45.0, 30.0)
        log_omega = np.clip(state[2], -45.0, 30.0)
        k = np.exp(log_k)
        omega = np.exp(log_omega)
        closure = self._sst_point_closure(y, k, omega, state[3], state[4])
        velocity_gradient = self.total_shear(y) / (
            self.case.molecular_nu + closure["nu_t"]
        )
        return np.vstack(
            (
                velocity_gradient,
                closure["gradient_k"] / k,
                closure["gradient_omega"] / omega,
                self._source_scale
                * (closure["destruction_k"] - closure["production_k"]),
                self._source_scale
                * (
                    closure["destruction_omega"]
                    - closure["production_omega"]
                    - closure["cross_diffusion"]
                ),
            )
        )

    def _sst_initial_guess(self, y: np.ndarray) -> np.ndarray:
        # The zero-source member of the continuation sequence has constant
        # transport fluxes.  A linear positive profile is therefore a much
        # better starting point than extending the near-wall powers across the
        # complete layer (the latter gives a nearly singular first Newton
        # system at practical outer heights).
        omega_boundary = (
            6.0
            * self.case.molecular_nu
            / (self.sst_constants.beta1 * self.case.l_t**2)
        )
        flux_k_value = self.case.outer_k / (
            self.case.height + self.case.l_t / self.k_exponent
        )
        k = flux_k_value * (y + self.case.l_t / self.k_exponent)
        flux_omega_value = (
            self.case.outer_omega - omega_boundary
        ) / self.case.height
        omega = omega_boundary + flux_omega_value * y
        approximate_nu_t = np.maximum(k / omega, 1.0e-14)
        flux_k = np.full_like(y, flux_k_value)
        flux_omega = np.full_like(y, flux_omega_value)
        velocity_gradient = self.total_shear(y) / (
            self.case.molecular_nu + approximate_nu_t
        )
        velocity = cumulative_trapezoid(velocity_gradient, y, initial=0.0)
        velocity += self.case.l_u * velocity_gradient[0]
        return np.vstack((velocity, np.log(k), np.log(omega), flux_k, flux_omega))

    def _sst_bc(self, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        derivative = self._sst_ode(np.asarray([0.0]), lower[:, None])[:, 0]
        omega_boundary = (
            6.0
            * self.case.molecular_nu
            / (self.sst_constants.beta1 * self.case.l_t**2)
        )
        return np.asarray(
            [
                lower[0] - self.case.l_u * derivative[0],
                derivative[1] - self.k_exponent / self.case.l_t,
                lower[2] - np.log(omega_boundary),
                upper[1] - np.log(self.case.outer_k),
                upper[2] - np.log(self.case.outer_omega),
            ]
        )

    def _sa_closure(
        self,
        y: np.ndarray,
        nu_tilde: np.ndarray,
    ) -> list[dict[str, float]]:
        nu_t = np.asarray(
            [
                sa_local_terms(
                    float(nu_tilde[index]),
                    1.0,
                    float(y[index] + self.case.l_t),
                    molecular_nu=self.case.molecular_nu,
                    include_ft2=self.case.include_sa_ft2,
                    constants=self.sa_constants,
                )["nu_t"]
                for index in range(y.size)
            ]
        )
        strain = self.total_shear(y) / (self.case.molecular_nu + nu_t)
        return [
            sa_local_terms(
                float(nu_tilde[index]),
                float(abs(strain[index])),
                float(y[index] + self.case.l_t),
                molecular_nu=self.case.molecular_nu,
                include_ft2=self.case.include_sa_ft2,
                constants=self.sa_constants,
            )
            for index in range(y.size)
        ]

    def _sa_ode(self, y: np.ndarray, state: np.ndarray) -> np.ndarray:
        log_nu_tilde = np.clip(state[1], -45.0, 30.0)
        nu_tilde = np.exp(log_nu_tilde)
        closure = self._sa_closure(y, nu_tilde)
        nu_t = np.asarray([item["nu_t"] for item in closure])
        gradient = state[2] / (self.case.molecular_nu + nu_tilde)
        velocity_gradient = self.total_shear(y) / (
            self.case.molecular_nu + nu_t
        )
        production = np.asarray([item["production"] for item in closure])
        destruction = np.asarray([item["destruction"] for item in closure])
        flux_derivative = self._source_scale * (
            self.sa_constants.sigma * (destruction - production)
            - self.sa_constants.cb2 * gradient**2
        )
        return np.vstack(
            (
                velocity_gradient,
                gradient / nu_tilde,
                flux_derivative,
            )
        )

    def _sa_initial_guess(self, y: np.ndarray) -> np.ndarray:
        distance = y + self.case.l_t
        nu_tilde = self.case.outer_nu_tilde * distance / (
            self.case.height + self.case.l_t
        )
        gradient = nu_tilde / distance
        flux = (self.case.molecular_nu + nu_tilde) * gradient
        closure = self._sa_closure(y, nu_tilde)
        nu_t = np.asarray([item["nu_t"] for item in closure])
        velocity_gradient = self.total_shear(y) / (
            self.case.molecular_nu + nu_t
        )
        velocity = cumulative_trapezoid(velocity_gradient, y, initial=0.0)
        velocity += self.case.l_u * velocity_gradient[0]
        return np.vstack((velocity, np.log(nu_tilde), flux))

    def _sa_bc(self, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        derivative = self._sa_ode(np.asarray([0.0]), lower[:, None])[:, 0]
        return np.asarray(
            [
                lower[0] - self.case.l_u * derivative[0],
                derivative[1] - 1.0 / self.case.l_t,
                upper[1] - np.log(self.case.outer_nu_tilde),
            ]
        )

    def solve(self) -> dict[str, object]:
        coordinate = self.case.height * np.linspace(0.0, 1.0, self.case.points) ** 1.5
        if self.case.model == "sst":
            initial = self._sst_initial_guess(coordinate)
            ode, boundary = self._sst_ode, self._sst_bc
        else:
            initial = self._sa_initial_guess(coordinate)
            ode, boundary = self._sa_ode, self._sa_bc

        solution = None
        last_successful = None
        continuation_history: list[dict[str, object]] = []
        continuation_scales = (
            0.0,
            5.0e-4,
            2.0e-3,
            5.0e-3,
            1.0e-2,
            2.0e-2,
            4.0e-2,
            8.0e-2,
            9.0e-2,
            1.0e-1,
            1.1e-1,
            1.2e-1,
            1.4e-1,
            1.6e-1,
            1.8e-1,
            2.0e-1,
            2.5e-1,
            3.0e-1,
            3.75e-1,
            4.5e-1,
            5.25e-1,
            6.0e-1,
            7.0e-1,
            8.0e-1,
            9.0e-1,
            1.0,
        )
        for scale in continuation_scales:
            self._source_scale = scale
            solution = solve_bvp(
                ode,
                boundary,
                coordinate,
                initial,
                tol=self.case.tolerance,
                bc_tol=min(self.case.tolerance, 1.0e-7),
                max_nodes=self.case.max_nodes,
                verbose=0,
            )
            continuation_history.append(
                {
                    "source_scale": float(scale),
                    "success": bool(solution.success),
                    "status": int(solution.status),
                    "iterations": int(solution.niter),
                    "nodes": int(solution.x.size),
                    "max_rms_residual": float(np.max(solution.rms_residuals)),
                }
            )
            if not solution.success:
                break
            last_successful = solution
            coordinate, initial = solution.x, solution.y
        assert solution is not None
        evaluation_solution = (
            last_successful if last_successful is not None else solution
        )
        completed_source_scale = (
            float(continuation_history[-1]["source_scale"])
            if last_successful is solution
            else float(
                max(
                    (
                        item["source_scale"]
                        for item in continuation_history
                        if item["success"]
                    ),
                    default=-1.0,
                )
            )
        )
        completed = bool(solution.success and completed_source_scale == 1.0)
        self._source_scale = 1.0

        if self.case.model == "sst":
            evaluate = np.linspace(0.0, self.case.height, 401)
            state = evaluation_solution.sol(evaluate)
            k = np.exp(np.clip(state[1], -45.0, 30.0))
            omega = np.exp(np.clip(state[2], -45.0, 30.0))
            closure = self._sst_point_closure(
                evaluate, k, omega, state[3], state[4]
            )
            transported = {"k": k, "omega": omega}
            nu_t = closure["nu_t"]
            bc_residual = self._sst_bc(state[:, 0], state[:, -1])
        else:
            evaluate = np.linspace(0.0, self.case.height, 401)
            state = evaluation_solution.sol(evaluate)
            nu_tilde = np.exp(np.clip(state[1], -45.0, 30.0))
            closure = self._sa_closure(evaluate, nu_tilde)
            transported = {"nu_tilde": nu_tilde}
            nu_t = np.asarray([item["nu_t"] for item in closure])
            bc_residual = self._sa_bc(state[:, 0], state[:, -1])

        velocity = state[0]
        shear = self.total_shear(evaluate)
        velocity_gradient = shear / (self.case.molecular_nu + nu_t)
        return {
            "success": completed,
            "status": int(solution.status),
            "message": str(solution.message),
            "iterations": int(evaluation_solution.niter),
            "nodes": int(evaluation_solution.x.size),
            "max_rms_residual": float(
                np.max(evaluation_solution.rms_residuals)
            ),
            "max_boundary_residual": float(np.max(np.abs(bc_residual))),
            "completed_source_scale": completed_source_scale,
            "continuation_history": continuation_history,
            "coordinate": evaluate,
            "velocity": velocity,
            "velocity_gradient": velocity_gradient,
            "nu_t": nu_t,
            "total_shear": shear,
            "transported": transported,
            "outer_velocity": float(velocity[-1]),
            "bulk_velocity": float(np.trapezoid(velocity, evaluate) / self.case.height),
            "wall_velocity": float(velocity[0]),
            "wall_velocity_gradient": float(velocity_gradient[0]),
        }
