"""Position-consistent RANS closures on a riblet EBC plane.

The equivalent boundary-condition (EBC) plane is ``y=0`` and the turbulence
virtual wall is ``y=-l_T``.  All wall-distance-dependent model functions must
therefore use ``d_T = y + l_T``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class SST2003Constants:
    """Constants for the NASA-TMR SST-2003/SST-2003m definition."""

    beta_star: float = 0.09
    beta1: float = 0.075
    beta2: float = 0.0828
    sigma_omega1: float = 0.5
    sigma_omega2: float = 0.856
    gamma1: float = 5.0 / 9.0
    gamma2: float = 0.44
    a1: float = 0.31
    production_limiter: float = 10.0
    cd_floor: float = 1.0e-10


@dataclass(frozen=True)
class SAConstants:
    """Constants for the NASA-TMR standard Spalart--Allmaras model."""

    cb1: float = 0.1355
    sigma: float = 2.0 / 3.0
    cb2: float = 0.622
    kappa: float = 0.41
    cw2: float = 0.3
    cw3: float = 2.0
    cv1: float = 7.1
    cv2: float = 0.7
    cv3: float = 0.9
    ct3: float = 1.2
    ct4: float = 0.5

    @property
    def cw1(self) -> float:
        return self.cb1 / self.kappa**2 + (1.0 + self.cb2) / self.sigma


def shifted_wall_distance(
    normal_coordinate: float | np.ndarray,
    l_t: float,
) -> float | np.ndarray:
    """Distance to the turbulence virtual wall, ``d_T = y + l_T``."""

    if not np.isfinite(l_t) or l_t <= 0:
        raise ValueError("l_t must be finite and positive")
    coordinate = np.asarray(normal_coordinate, dtype=float)
    distance = coordinate + l_t
    if np.any(distance <= 0):
        raise ValueError("all evaluation points must lie above the virtual wall")
    return float(distance) if np.ndim(normal_coordinate) == 0 else distance


def virtual_wall_taylor_residual(
    value: float,
    derivatives: Iterable[float],
    l_t: float,
    wall_value: float = 0.0,
) -> float:
    """Truncated Taylor residual for a condition at ``y=-l_T``.

    ``derivatives`` contains first, second, ... derivatives evaluated on the
    EBC plane.  A zero residual represents
    ``q(0)-l_T*q_y(0)+l_T**2*q_yy(0)/2-... = q(-l_T)``.
    """

    if l_t <= 0:
        raise ValueError("l_t must be positive")
    residual = float(value - wall_value)
    for order, derivative in enumerate(derivatives, start=1):
        residual += (-l_t) ** order * float(derivative) / factorial(order)
    return residual


def power_law_robin_residual(
    value: float,
    derivative: float,
    l_t: float,
    exponent: float,
) -> float:
    """Residual of ``q=(l_T/m)q_y`` for ``q~(y+l_T)^m``."""

    if l_t <= 0:
        raise ValueError("l_t must be positive")
    if exponent == 0:
        raise ValueError("the power-law exponent must be non-zero")
    return float(value - l_t * derivative / exponent)


def sst_k_wall_exponent(
    constants: SST2003Constants | None = None,
) -> float:
    """Canonical SST near-wall exponent from k diffusion/destruction balance.

    With ``omega ~ 6*nu/(beta1*d_T**2)``, the leading k equation gives
    ``m*(m-1)=6*beta_star/beta1``.
    """

    constants = constants or SST2003Constants()
    return float(
        0.5
        * (
            1.0
            + np.sqrt(
                1.0 + 24.0 * constants.beta_star / constants.beta1
            )
        )
    )


def sst_shifted_boundary_state(
    l_t: float,
    molecular_nu: float = 1.0,
    k_coefficient: float = 1.0,
    k_exponent: float | None = None,
    constants: SST2003Constants | None = None,
) -> dict[str, float]:
    """Leading smooth-wall SST asymptotics evaluated on the EBC plane.

    ``k = A_k d_T**m_k`` and ``omega = 6*nu/(beta1*d_T**2)``.  By default,
    ``m_k`` is the canonical SST exponent implied by the model equations, not
    the physical-fluctuation exponent 2.  The arbitrary positive coefficient
    ``A_k`` is not calibrated here: the boundary condition for k is Robin, not
    a prescribed Dirichlet magnitude.
    """

    constants = constants or SST2003Constants()
    if molecular_nu <= 0 or k_coefficient <= 0:
        raise ValueError("molecular_nu and k_coefficient must be positive")
    exponent = (
        sst_k_wall_exponent(constants) if k_exponent is None else k_exponent
    )
    if exponent <= 1:
        raise ValueError("k_exponent must exceed one")
    distance = float(shifted_wall_distance(0.0, l_t))
    k = k_coefficient * distance**exponent
    k_y = exponent * k_coefficient * distance ** (exponent - 1.0)
    k_yy = (
        exponent
        * (exponent - 1.0)
        * k_coefficient
        * distance ** (exponent - 2.0)
    )
    omega = 6.0 * molecular_nu / (constants.beta1 * distance**2)
    omega_y = -2.0 * omega / distance
    omega_yy = 6.0 * omega / distance**2
    omega_inverse_sqrt = omega ** (-0.5)
    omega_inverse_sqrt_y = omega_inverse_sqrt / distance
    return {
        "d_T": distance,
        "k_wall_exponent": float(exponent),
        "k": k,
        "k_y": k_y,
        "k_yy": k_yy,
        "omega": omega,
        "omega_y": omega_y,
        "omega_yy": omega_yy,
        "omega_inverse_sqrt": omega_inverse_sqrt,
        "omega_inverse_sqrt_y": omega_inverse_sqrt_y,
        "k_taylor2_residual": virtual_wall_taylor_residual(
            k, (k_y, k_yy), l_t
        ),
        "k_robin_residual": power_law_robin_residual(
            k, k_y, l_t, exponent
        ),
        "omega_robin_residual": power_law_robin_residual(
            omega, omega_y, l_t, -2.0
        ),
        "omega_inverse_sqrt_robin_residual": virtual_wall_taylor_residual(
            omega_inverse_sqrt, (omega_inverse_sqrt_y,), l_t
        ),
        "omega_finite_value_invariant": (
            omega * constants.beta1 * distance**2 / (6.0 * molecular_nu)
        ),
    }


def sst_2003m_local_terms(
    k: float,
    omega: float,
    strain_magnitude: float,
    wall_distance: float,
    molecular_nu: float = 1.0,
    density: float = 1.0,
    grad_k_dot_grad_omega: float = 0.0,
    constants: SST2003Constants | None = None,
) -> dict[str, float]:
    """Evaluate the wall-distance-dependent SST-2003m local closure terms."""

    constants = constants or SST2003Constants()
    values = (k, omega, strain_magnitude, wall_distance, molecular_nu, density)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("all local SST inputs must be finite")
    if k < 0 or omega <= 0 or strain_magnitude < 0:
        raise ValueError("SST requires k>=0, omega>0 and nonnegative strain")
    if wall_distance <= 0 or molecular_nu <= 0 or density <= 0:
        raise ValueError("distance, molecular_nu and density must be positive")

    cd_kw = max(
        2.0
        * density
        * constants.sigma_omega2
        * grad_k_dot_grad_omega
        / omega,
        constants.cd_floor,
    )
    arg1_a = np.sqrt(k) / (
        constants.beta_star * omega * wall_distance
    )
    arg1_b = 500.0 * molecular_nu / (wall_distance**2 * omega)
    arg1_c = (
        4.0
        * density
        * constants.sigma_omega2
        * k
        / (cd_kw * wall_distance**2)
    )
    arg1 = min(max(arg1_a, arg1_b), arg1_c)
    f1 = float(np.tanh(arg1**4))
    arg2 = max(2.0 * arg1_a, arg1_b)
    f2 = float(np.tanh(arg2**2))

    beta = f1 * constants.beta1 + (1.0 - f1) * constants.beta2
    gamma = f1 * constants.gamma1 + (1.0 - f1) * constants.gamma2
    sigma_omega = (
        f1 * constants.sigma_omega1
        + (1.0 - f1) * constants.sigma_omega2
    )
    denominator = max(
        constants.a1 * omega,
        strain_magnitude * f2,
        np.finfo(float).tiny,
    )
    nu_t = constants.a1 * k / denominator
    production_k_raw = density * nu_t * strain_magnitude**2
    production_k_limit = (
        constants.production_limiter
        * constants.beta_star
        * density
        * omega
        * k
    )
    production_k = min(production_k_raw, production_k_limit)
    destruction_k = constants.beta_star * density * omega * k
    production_omega = (
        gamma * production_k / nu_t if nu_t > np.finfo(float).tiny else 0.0
    )
    destruction_omega = beta * density * omega**2
    cross_diffusion = (
        2.0
        * (1.0 - f1)
        * density
        * constants.sigma_omega2
        * grad_k_dot_grad_omega
        / omega
    )
    return {
        "d_T": float(wall_distance),
        "F1": f1,
        "F2": f2,
        "beta": float(beta),
        "gamma": float(gamma),
        "sigma_omega": float(sigma_omega),
        "nu_t": float(nu_t),
        "production_k_raw": float(production_k_raw),
        "production_k_limit": float(production_k_limit),
        "production_k": float(production_k),
        "destruction_k": float(destruction_k),
        "production_omega": float(production_omega),
        "destruction_omega": float(destruction_omega),
        "cross_diffusion": float(cross_diffusion),
    }


def sa_shifted_boundary_state(
    l_t: float,
    wall_slope: float = 1.0,
    wall_curvature: float = 0.0,
) -> dict[str, float]:
    """Evaluate a local SA expansion on the EBC plane.

    The expansion is ``nu_tilde=A*d_T+B*d_T**2/2``.  The first-order Robin
    condition retains the leading linear term, while the second-order Taylor
    condition also retains curvature.
    """

    if wall_slope <= 0:
        raise ValueError("wall_slope must be positive")
    distance = float(shifted_wall_distance(0.0, l_t))
    nu_tilde = wall_slope * distance + 0.5 * wall_curvature * distance**2
    nu_tilde_y = wall_slope + wall_curvature * distance
    nu_tilde_yy = wall_curvature
    return {
        "d_T": distance,
        "nu_tilde": nu_tilde,
        "nu_tilde_y": nu_tilde_y,
        "nu_tilde_yy": nu_tilde_yy,
        "robin_residual": power_law_robin_residual(
            nu_tilde, nu_tilde_y, l_t, 1.0
        ),
        "taylor2_residual": virtual_wall_taylor_residual(
            nu_tilde, (nu_tilde_y, nu_tilde_yy), l_t
        ),
    }


def sa_local_terms(
    nu_tilde: float,
    vorticity_magnitude: float,
    wall_distance: float,
    molecular_nu: float = 1.0,
    include_ft2: bool = True,
    constants: SAConstants | None = None,
) -> dict[str, float]:
    """Evaluate standard-SA production, destruction and eddy viscosity."""

    constants = constants or SAConstants()
    values = (nu_tilde, vorticity_magnitude, wall_distance, molecular_nu)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("all local SA inputs must be finite")
    if nu_tilde < 0 or vorticity_magnitude < 0:
        raise ValueError("SA inputs must be nonnegative")
    if wall_distance <= 0 or molecular_nu <= 0:
        raise ValueError("distance and molecular_nu must be positive")

    chi = nu_tilde / molecular_nu
    fv1 = chi**3 / (chi**3 + constants.cv1**3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)
    ft2 = constants.ct3 * np.exp(-constants.ct4 * chi**2) if include_ft2 else 0.0
    bar_s = nu_tilde * fv2 / (constants.kappa**2 * wall_distance**2)
    # Standard-SA's negative-bar-S branch is important during nonlinear
    # iterations: fv2 can make bar_s negative even though nu_tilde and Omega
    # are both nonnegative.  The branch preserves a finite positive modified
    # vorticity instead of rejecting an otherwise admissible Newton iterate.
    if bar_s >= -constants.cv2 * vorticity_magnitude:
        s_tilde = vorticity_magnitude + bar_s
    else:
        numerator = vorticity_magnitude * (
            constants.cv2**2 * vorticity_magnitude + constants.cv3 * bar_s
        )
        denominator = (
            (constants.cv3 - 2.0 * constants.cv2) * vorticity_magnitude
            - bar_s
        )
        s_tilde = vorticity_magnitude + numerator / denominator
    if s_tilde <= np.finfo(float).tiny:
        r = 10.0
    else:
        r = min(
            nu_tilde
            / (s_tilde * constants.kappa**2 * wall_distance**2),
            10.0,
        )
    g = r + constants.cw2 * (r**6 - r)
    fw = g * ((1.0 + constants.cw3**6) / (g**6 + constants.cw3**6)) ** (
        1.0 / 6.0
    )
    nu_t = nu_tilde * fv1
    production = constants.cb1 * (1.0 - ft2) * s_tilde * nu_tilde
    destruction_coefficient = (
        constants.cw1 * fw
        - constants.cb1 * ft2 / constants.kappa**2
    )
    destruction = destruction_coefficient * (nu_tilde / wall_distance) ** 2
    return {
        "d_T": float(wall_distance),
        "chi": float(chi),
        "fv1": float(fv1),
        "fv2": float(fv2),
        "bar_S": float(bar_s),
        "ft2": float(ft2),
        "S_tilde": float(s_tilde),
        "r": float(r),
        "fw": float(fw),
        "nu_t": float(nu_t),
        "production": float(production),
        "destruction": float(destruction),
        "destruction_coefficient": float(destruction_coefficient),
    }
