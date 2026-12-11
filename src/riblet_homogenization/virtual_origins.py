"""Non-empirical two-virtual-origin closure from a representative vortex mode."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize_scalar

from .ebc import mean_streamwise_virtual_origin, physical_harmonic_boundary_matrix


@dataclass(frozen=True)
class VortexMode:
    """Smooth-wall cross-flow mode following Wong et al. (JFM 978, 2024)."""

    wavelength: float = 50.0
    height: float = 12.0
    wall_normal_amplitude: float = 1.0
    spanwise_to_wall_normal_ratio: float = 1.4
    phase: float = 0.31 * np.pi

    @property
    def beta(self) -> float:
        return 2 * np.pi / self.wavelength

    @property
    def top_velocity(self) -> np.ndarray:
        # Re(q_hat exp(-i beta y)): -A sin(beta*y) and
        # -B sin(beta*y+phase), respectively.
        a = self.wall_normal_amplitude
        b = self.spanwise_to_wall_normal_ratio * a
        spanwise = -b * (np.sin(self.phase) + 1j * np.cos(self.phase))
        wall_normal = -1j * a
        return np.asarray([spanwise, wall_normal], dtype=complex)


def _crossflow_generator(beta: float) -> np.ndarray:
    """Stokes generator for [spanwise v, wall-normal w, dv/dn, p].

    The spanwise Fourier convention is exp(-i*beta*z) in the manuscript;
    this module's local normal coordinate is ``n``.  Incompressibility gives
    dw/dn=i*beta*v, fixing the component order and Fourier sign.
    """

    generator = np.zeros((4, 4), dtype=complex)
    generator[0, 2] = 1
    generator[1, 0] = 1j * beta
    generator[2, 0] = beta**2
    generator[2, 3] = -1j * beta
    generator[3, 1] = -beta**2
    generator[3, 2] = 1j * beta
    return generator


def shift_crossflow_boundary_matrix(
    matrix: np.ndarray,
    beta: float,
    delta: float,
) -> np.ndarray:
    """Move a cross-flow boundary graph upward by ``delta``."""

    transfer = expm(_crossflow_generator(beta) * delta)
    tvv, tvg = transfer[:2, :2], transfer[:2, 2:]
    tgv, tgg = transfer[2:, :2], transfer[2:, 2:]
    return (tvv @ matrix + tvg) @ np.linalg.inv(tgv @ matrix + tgg)


@dataclass
class CrossflowResponse:
    beta: float
    height: float
    boundary_matrix: np.ndarray
    top_velocity: np.ndarray

    def __post_init__(self) -> None:
        self.generator = _crossflow_generator(self.beta)
        transfer = expm(self.generator * self.height)
        map_to_top = (
            transfer[:2, :2] @ self.boundary_matrix + transfer[:2, 2:]
        )
        stress = np.linalg.solve(map_to_top, self.top_velocity)
        self.state0 = np.concatenate((self.boundary_matrix @ stress, stress))

    def state(self, z: np.ndarray | float) -> np.ndarray:
        values = np.atleast_1d(z)
        states = np.asarray(
            [expm(self.generator * float(location)) @ self.state0 for location in values]
        )
        return states[0] if np.ndim(z) == 0 else states

    def streamwise_vorticity(self, z: np.ndarray | float) -> np.ndarray:
        state = self.state(z)
        return -1j * self.beta * state[..., 1] - state[..., 2]


def _shifted_smooth_response(
    beta: float,
    height: float,
    top_velocity: np.ndarray,
    shift: float,
) -> CrossflowResponse:
    """Smooth no-slip wall at ``z=-shift``, represented on the ``z=0`` plane."""

    generator = _crossflow_generator(beta)
    transfer = expm(generator * shift)
    matrix = transfer[:2, 2:] @ np.linalg.inv(transfer[2:, 2:])
    return CrossflowResponse(beta, height, matrix, top_velocity)


def _projected_robin_origin(value: complex, derivative: complex) -> tuple[float, float]:
    """Best real local translation ``value = ell*derivative`` and residual."""

    denominator = abs(derivative) ** 2
    if denominator <= np.finfo(float).tiny:
        return 0.0, float(abs(value))
    origin = float(np.real(value * np.conj(derivative)) / denominator)
    residual = float(abs(value - origin * derivative) / max(abs(value), 1e-30))
    return origin, residual


def _fit_common_shift(
    textured: CrossflowResponse,
    z: np.ndarray,
    components: tuple[int, ...],
    bounds: tuple[float, float] = (-2.0, 5.0),
) -> tuple[float, float]:
    target = textured.state(z)[:, components]
    component_energy = np.mean(np.abs(target) ** 2, axis=0)
    component_energy = np.maximum(component_energy, np.finfo(float).tiny)

    def objective(shift: float) -> float:
        reference = _shifted_smooth_response(
            textured.beta,
            textured.height,
            textured.top_velocity,
            shift,
        ).state(z)[:, components]
        mismatch = np.mean(np.abs(target - reference) ** 2, axis=0)
        return float(np.sum(mismatch / component_energy))

    result = minimize_scalar(objective, bounds=bounds, method="bounded")
    return float(result.x), float(np.sqrt(result.fun / len(components)))


def _fit_vorticity_shift(
    textured: CrossflowResponse,
    z: np.ndarray,
    bounds: tuple[float, float] = (-2.0, 5.0),
) -> tuple[float, float]:
    target = textured.streamwise_vorticity(z)
    energy = max(float(np.mean(np.abs(target) ** 2)), np.finfo(float).tiny)

    def objective(shift: float) -> float:
        reference = _shifted_smooth_response(
            textured.beta,
            textured.height,
            textured.top_velocity,
            shift,
        ).streamwise_vorticity(z)
        return float(np.mean(np.abs(target - reference) ** 2) / energy)

    result = minimize_scalar(objective, bounds=bounds, method="bounded")
    return float(result.x), float(np.sqrt(result.fun))


def extract_virtual_origins(
    coefficients: dict[str, float],
    period_plus: float,
    order: int = 3,
    mode: VortexMode | None = None,
    fit_height: float = 5.0,
    fit_points: int = 161,
    pressure_gradient_plus: float = 0.0,
) -> dict[str, float | int]:
    """Extract ``l_U, l_v, l_w`` and the joint-response turbulence origin.

    No riblet drag data enter this calculation.  The only turbulence input is a
    representative smooth-wall cross-flow mode.
    """

    mode = mode or VortexMode()
    if fit_height <= 0 or fit_height >= mode.height:
        raise ValueError("fit_height must lie between zero and the mode height")
    full_matrix = physical_harmonic_boundary_matrix(
        coefficients,
        order,
        period_plus,
        alpha=0.0,
        beta=mode.beta,
        omega=0.0,
    )
    cross_matrix = full_matrix[np.ix_((1, 2), (1, 2))]
    origins = extract_crossflow_origins(
        cross_matrix,
        mode=mode,
        fit_height=fit_height,
        fit_points=fit_points,
    )
    l_u = mean_streamwise_virtual_origin(
        coefficients,
        period_plus,
        pressure_gradient=pressure_gradient_plus,
    )
    return {
        "period_plus": float(period_plus),
        "order": int(order),
        "l_U_plus": l_u,
        **origins,
        "l_U_minus_l_T_plus": l_u - float(origins["l_T_plus"]),
        "boundary_matrix_norm": float(np.linalg.norm(cross_matrix)),
        "uses_riblet_drag_data": False,
    }


def extract_crossflow_origins(
    cross_matrix: np.ndarray,
    mode: VortexMode | None = None,
    fit_height: float = 5.0,
    fit_points: int = 161,
    fit_start: float = 0.0,
) -> dict[str, float]:
    """Extract component and turbulence origins from a supplied graph matrix."""

    mode = mode or VortexMode()
    if fit_start < 0 or fit_height <= 0 or fit_start + fit_height >= mode.height:
        raise ValueError("the fit interval must lie between zero and the mode height")
    textured = CrossflowResponse(
        mode.beta, mode.height, cross_matrix, mode.top_velocity
    )
    z = np.linspace(fit_start, fit_start + fit_height, fit_points)
    state0 = textured.state0
    l_v, residual_v = _projected_robin_origin(state0[0], state0[2])
    wall_normal_derivative = 1j * mode.beta * state0[0]
    l_w, residual_w = _projected_robin_origin(
        state0[1], wall_normal_derivative
    )
    l_t, residual_joint = _fit_common_shift(textured, z, (0, 1))
    l_omega, residual_omega = _fit_vorticity_shift(textured, z)
    return {
        "l_v_plus": l_v,
        "l_w_plus": l_w,
        "l_T_plus": l_t,
        "l_omega_plus": l_omega,
        "fit_residual_v": residual_v,
        "fit_residual_w": residual_w,
        "fit_residual_joint": residual_joint,
        "fit_residual_vorticity": residual_omega,
    }
