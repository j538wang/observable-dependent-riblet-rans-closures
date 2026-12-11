"""Physical third-order EBC operators and Reynolds-averaging diagnostics."""

from __future__ import annotations

import numpy as np

from .turbulence_bc import sst_k_wall_exponent


def physical_wall_values(
    coefficients: dict[str, float],
    order: int,
    period: float,
    alpha: float,
    beta: float,
    omega: float,
    stresses: np.ndarray,
    nu: float = 1.0,
) -> np.ndarray:
    """Map ``[u_n, v_n, p]`` to ``[u, v, w]`` at the EBC plane.

    The Fourier convention is ``exp(i*(omega*t-alpha*x-beta*y))``.  Pressure
    is kinematic and ``omega`` is an inverse time; dimensional EBC terms use
    ``p/nu`` and ``omega/nu``.  The default ``nu=1`` recovers viscous units.
    All inputs must use consistent units; order-n terms carry ``period**n``.
    """

    if order not in (1, 2, 3):
        raise ValueError("order must be 1, 2 or 3")
    if period <= 0:
        raise ValueError("period must be positive")
    if not np.isfinite(nu) or nu <= 0:
        raise ValueError("nu must be finite and strictly positive")
    uz, vz, pressure = np.asarray(stresses, dtype=complex)
    pressure /= nu
    scaled_omega = omega / nu
    c = coefficients
    s = period

    u = s * c["h1"] * uz
    v = s * c["a1"] * vz
    w = 0j
    if order >= 2:
        u += s**2 * (
            -1j * beta * c["h2"] * uz
            - 1j * alpha * c["h2_px"] * pressure
            - 1j * alpha * c["h2_vxz"] * vz
        )
        v += s**2 * (
            -1j * beta * c["a2"] * vz
            - 1j * beta * c["b2"] * pressure
            - 1j * alpha * c["f2"] * uz
        )
        w += s**2 * (
            1j * beta * c["c2"] * vz
            - 1j * alpha * c["g2"] * uz
        )
    if order >= 3:
        u += s**3 * (
            -beta**2 * c["h3"] * uz
            - alpha * beta * c["h3_pxy"] * pressure
            + c["h3_uzt"] * (alpha**2 + 1j * scaled_omega) * uz
            - c["h3_vxyz"] * alpha * beta * vz
            - c["h3_uxxz"] * alpha**2 * uz
        )
        v += s**3 * (
            -c["a3"] * beta**2 * vz
            - beta**2 * c["b3"] * pressure
            + c["e3_vzt"] * (alpha**2 + 1j * scaled_omega) * vz
            - c["f3_uxyz"] * alpha * beta * uz
            - alpha**2 * c["f3_pxx"] * pressure
            - c["f3_vxxz"] * alpha**2 * vz
        )
        w += s**3 * (
            beta**2 * c["c3"] * vz
            + c["d3"] * beta**2 * pressure
            - alpha * beta * c["g3_uxyz"] * uz
            - alpha**2 * c["g3_pxx"] * pressure
            - alpha**2 * c["g3_vxxz"] * vz
        )
    return np.asarray([u, v, w], dtype=complex)


def physical_harmonic_boundary_matrix(
    coefficients: dict[str, float],
    order: int,
    period: float,
    alpha: float,
    beta: float,
    omega: float,
    nu: float = 1.0,
) -> np.ndarray:
    """Return the dimensional map ``[u,v,w] = M [u_n,v_n,p]`` at viscosity nu."""

    return np.column_stack(
        [
            physical_wall_values(
                coefficients,
                order,
                period,
                alpha,
                beta,
                omega,
                basis,
                nu,
            )
            for basis in np.eye(3, dtype=complex)
        ]
    )


def mean_streamwise_virtual_origin(
    coefficients: dict[str, float],
    period: float,
    wall_shear: float = 1.0,
    pressure_gradient: float = 0.0,
    nu: float = 1.0,
) -> float:
    """Local ``l_U`` for a steady, parallel mean flow.

    For this specialisation of the full mean EBC,
    ``U_B = s*h1*U_n + s**2*h2_px*p_x/nu`` and ``l_U = U_B/U_n``.
    ``pressure_gradient`` is the derivative of kinematic pressure in the
    streamwise direction, not a pressure gradient already divided by ``nu``.
    Inputs must use consistent units; viscous-unit inputs have ``nu=1``.
    """

    if nu <= 0:
        raise ValueError("nu must be strictly positive")
    if wall_shear == 0:
        raise ValueError("wall_shear must be non-zero")
    return float(
        period * coefficients["h1"]
        + period**2
        * coefficients["h2_px"]
        * pressure_gradient
        / (nu * wall_shear)
    )


def steady_2d_third_order_wall_values(
    coefficients: dict[str, float],
    period: float,
    nu: float,
    *,
    u_n: complex,
    v_n: complex,
    u_xn: complex,
    v_xn: complex,
    u_xxn: complex,
    v_xxn: complex,
    p_x: complex,
    p_xx: complex,
) -> np.ndarray:
    """Steady, spanwise-uniform third-order EBC in physical derivatives.

    Coordinates follow the paper: ``x`` streamwise, ``y`` spanwise and ``n``
    wall-normal into the fluid.  Pressure is kinematic.  The returned vector is
    ``[u, v, w]`` at the EBC plane.  This is the analytic reference used by the
    flat, axis-aligned OpenFOAM boundary condition; it is not a general 3-D or
    unsteady reduction.
    """

    if period <= 0 or nu <= 0:
        raise ValueError("period and nu must be strictly positive")
    required = (
        "h1",
        "a1",
        "h2_px",
        "h2_vxz",
        "f2",
        "g2",
        "h3_uzt",
        "h3_uxxz",
        "e3_vzt",
        "f3_pxx",
        "f3_vxxz",
        "g3_pxx",
        "g3_vxxz",
    )
    missing = [name for name in required if name not in coefficients]
    if missing:
        raise KeyError(f"missing third-order EBC coefficients: {missing}")
    c = coefficients
    s = period
    u = (
        s * c["h1"] * u_n
        + s**2 * (c["h2_px"] * p_x / nu + c["h2_vxz"] * v_xn)
        + s**3 * (c["h3_uxxz"] - c["h3_uzt"]) * u_xxn
    )
    v = (
        s * c["a1"] * v_n
        + s**2 * c["f2"] * u_xn
        + s**3
        * (
            c["f3_pxx"] * p_xx / nu
            + (c["f3_vxxz"] - c["e3_vzt"]) * v_xxn
        )
    )
    w = s**2 * c["g2"] * u_xn + s**3 * (
        c["g3_pxx"] * p_xx / nu + c["g3_vxxz"] * v_xxn
    )
    return np.asarray([u, v, w], dtype=complex)


def steady_2d_cartesian_derivatives(
    *,
    streamwise_direction: np.ndarray,
    spanwise_direction: np.ndarray,
    wall_normal_direction: np.ndarray,
    velocity_gradient: np.ndarray,
    velocity_hessian: np.ndarray,
    velocity_third_derivative: np.ndarray,
    pressure_gradient: np.ndarray,
    pressure_hessian: np.ndarray,
) -> dict[str, complex]:
    """Project exact global derivative tensors into the signed local frame.

    This is a manufactured-field oracle, not a discrete OpenFOAM gradient.
    Velocity tensors use the velocity-component index first, then derivative
    indices, e.g. ``velocity_hessian[i,j,k] = d_j d_k U_i``. All indices are
    in the global frame. Directions must form a signed Cartesian unit basis;
    output keys are the derivative arguments of
    :func:`steady_2d_third_order_wall_values`. Complex Fourier jets are allowed.

    The contraction projects both the vector component and derivative axes.
    Merely multiplying derivatives by direction signs misses the component
    projection when the streamwise or spanwise direction is negative.
    """
    directions = [np.asarray(direction, dtype=float) for direction in (
        streamwise_direction, spanwise_direction, wall_normal_direction,
    )]
    if any(direction.shape != (3,) or not np.all(np.isfinite(direction))
           for direction in directions):
        raise ValueError("directions must be finite three-component unit vectors")
    basis = np.column_stack(directions)
    if (not np.allclose(basis.T @ basis, np.eye(3), rtol=0, atol=1e-10)
            or not np.allclose(np.max(np.abs(basis), axis=0), 1, rtol=0, atol=1e-10)):
        raise ValueError("directions must form an axis-aligned orthonormal unit basis")
    tensors = [np.asarray(tensor) for tensor in (
        velocity_gradient, velocity_hessian, velocity_third_derivative,
        pressure_gradient, pressure_hessian,
    )]
    shapes = ((3, 3), (3, 3, 3), (3, 3, 3, 3), (3,), (3, 3))
    if any(tensor.shape != shape or not np.all(np.isfinite(tensor))
           for tensor, shape in zip(tensors, shapes)):
        raise ValueError("derivative tensors must have the declared shapes and finite entries")
    ex, ey, en = directions
    grad_u, hess_u, third_u, grad_p, hess_p = tensors
    return {
        "u_n": complex(np.einsum("i,j,ij", ex, en, grad_u)),
        "v_n": complex(np.einsum("i,j,ij", ey, en, grad_u)),
        "u_xn": complex(np.einsum("i,j,k,ijk", ex, ex, en, hess_u)),
        "v_xn": complex(np.einsum("i,j,k,ijk", ey, ex, en, hess_u)),
        "u_xxn": complex(np.einsum("i,j,k,l,ijkl", ex, ex, ex, en, third_u)),
        "v_xxn": complex(np.einsum("i,j,k,l,ijkl", ey, ex, ex, en, third_u)),
        "p_x": complex(np.einsum("i,i", ex, grad_p)),
        "p_xx": complex(np.einsum("i,j,ij", ex, ex, hess_p)),
    }


def reynolds_commutation_audit(
    matrix: np.ndarray,
    samples: int = 4096,
    seed: int = 217,
) -> dict[str, float]:
    """Numerically demonstrate linear commutation and a nonlinear counterexample."""

    rng = np.random.default_rng(seed)
    uz = rng.normal(size=samples)
    vz = 0.65 * uz + 0.35 * rng.normal(size=samples)
    pressure = 0.3 * uz - 0.2 * vz + 0.4 * rng.normal(size=samples)
    stresses = np.vstack((uz, vz, pressure)).astype(complex)
    velocities = matrix @ stresses
    mean_then_operator = matrix @ stresses.mean(axis=1)
    operator_then_mean = velocities.mean(axis=1)
    linear_residual = float(
        np.linalg.norm(operator_then_mean - mean_then_operator)
    )

    fluctuations = velocities - velocities.mean(axis=1, keepdims=True)
    boundary_tke_proxy = float(0.5 * np.mean(np.sum(np.abs(fluctuations) ** 2, axis=0)))
    wall_normal_rms = float(np.sqrt(np.mean(np.abs(fluctuations[2]) ** 2)))

    # A representative product term that would occur in a nonlinear EBC.
    nonlinear_mean = np.mean(uz * vz)
    nonlinear_of_means = np.mean(uz) * np.mean(vz)
    nonlinear_covariance_gap = float(abs(nonlinear_mean - nonlinear_of_means))
    return {
        "linear_commutation_residual": linear_residual,
        "nonlinear_covariance_gap": nonlinear_covariance_gap,
        "boundary_tke_proxy": boundary_tke_proxy,
        "wall_normal_rms": wall_normal_rms,
    }


def shifted_turbulence_robin_relations(l_t: float) -> dict[str, str | float]:
    """Near-wall relations at the EBC plane for a turbulence origin at ``-l_t``."""

    if l_t <= 0:
        raise ValueError("l_t must be positive")
    k_exponent = sst_k_wall_exponent()
    return {
        "l_T": float(l_t),
        "shifted_distance_at_ebc": float(l_t),
        "sst_k_wall_exponent": k_exponent,
        "k_relation": "k = (l_T/m_k) * d(k)/dn",
        "sa_relation": "nu_tilde = l_T * d(nu_tilde)/dn",
        "omega_finite_relation": "omega = 6*nu/(beta1*l_T^2)",
        "omega_relation": "d(omega)/dn = -2 * omega/l_T",
        "distance_rule": "replace crest distance n by turbulence distance d_T=n+l_T",
    }
