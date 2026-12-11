"""Reference-plane translations for the homogenised boundary operator."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from .truncation import HarmonicForcing, TruncationTester


def shift_crossflow_coefficients(
    a1: float, b2: float, c2: float, d3: float, delta: float
) -> tuple[float, float, float, float]:
    """Move the cross-flow reference plane upward by ``delta`` periods.

    This is equation (4.8) applied to the graph
    ``[psi_z, psi] = [[a,b],[c,d]] [psi_zz, psi_zzz]``.
    """

    a_new = a1 + delta
    b_new = b2 - a1 * delta - delta**2 / 2
    c_new = c2 + a1 * delta + delta**2 / 2
    d_new = d3 + (b2 - c2) * delta - a1 * delta**2 - delta**3 / 3
    return a_new, b_new, c_new, d_new


def crossflow_state_residual(
    a1: float,
    b2: float,
    c2: float,
    d3: float,
    delta: float,
    psi_zz: float = 0.73,
    psi_zzz: float = -0.41,
) -> float:
    """Verify that old/new planes describe the same cubic outer solution."""

    psi_z0 = a1 * psi_zz + b2 * psi_zzz
    psi0 = c2 * psi_zz + d3 * psi_zzz
    psi_zz_new = psi_zz + delta * psi_zzz
    psi_zzz_new = psi_zzz
    psi_z_new_exact = psi_z0 + delta * psi_zz + delta**2 * psi_zzz / 2
    psi_new_exact = psi0 + delta * psi_z0 + delta**2 * psi_zz / 2 + delta**3 * psi_zzz / 6
    an, bn, cn, dn = shift_crossflow_coefficients(a1, b2, c2, d3, delta)
    psi_z_new_bc = an * psi_zz_new + bn * psi_zzz_new
    psi_new_bc = cn * psi_zz_new + dn * psi_zzz_new
    return float(max(abs(psi_z_new_exact - psi_z_new_bc), abs(psi_new_exact - psi_new_bc)))


def harmonic_boundary_matrix(
    tester: TruncationTester,
    order: int,
    alpha: float,
    beta: float,
    omega: float,
) -> np.ndarray:
    """Return the 3x3 map ``[u,v,w] = M [u_z,v_z,p]``."""

    columns = []
    for forcing in (
        HarmonicForcing(uz0=1 + 0j, vz0=0j, p0=0j),
        HarmonicForcing(uz0=0j, vz0=1 + 0j, p0=0j),
        HarmonicForcing(uz0=0j, vz0=0j, p0=1 + 0j),
    ):
        columns.append(tester._wall_values(order, alpha, beta, omega, forcing))
    return np.asarray(columns, dtype=complex).T


def shift_harmonic_boundary_matrix(
    matrix: np.ndarray,
    alpha: float,
    beta: float,
    omega: float,
    delta: float,
) -> np.ndarray:
    """Translate the complete 3-D harmonic boundary graph by ``delta``."""

    k2t = alpha**2 + beta**2 + 1j * omega
    # State order is [u,v,w,u_z,v_z,p].
    generator = np.zeros((6, 6), dtype=complex)
    generator[0, 3] = 1
    generator[1, 4] = 1
    generator[2, 0] = 1j * alpha
    generator[2, 1] = 1j * beta
    generator[3, 0] = k2t
    generator[3, 5] = -1j * alpha
    generator[4, 1] = k2t
    generator[4, 5] = -1j * beta
    generator[5, 2] = -k2t
    generator[5, 3] = 1j * alpha
    generator[5, 4] = 1j * beta
    transfer = expm(generator * delta)
    tvv, tvg = transfer[:3, :3], transfer[:3, 3:]
    tgv, tgg = transfer[3:, :3], transfer[3:, 3:]
    return (tvv @ matrix + tvg) @ np.linalg.inv(tgv @ matrix + tgg)


def harmonic_graph_residual(
    old_matrix: np.ndarray,
    new_matrix: np.ndarray,
    alpha: float,
    beta: float,
    omega: float,
    delta: float,
) -> float:
    """Direct state-transfer residual for the full 3-D operator."""

    k2t = alpha**2 + beta**2 + 1j * omega
    generator = np.zeros((6, 6), dtype=complex)
    generator[0, 3] = 1
    generator[1, 4] = 1
    generator[2, 0] = 1j * alpha
    generator[2, 1] = 1j * beta
    generator[3, 0] = k2t
    generator[3, 5] = -1j * alpha
    generator[4, 1] = k2t
    generator[4, 5] = -1j * beta
    generator[5, 2] = -k2t
    generator[5, 3] = 1j * alpha
    generator[5, 4] = 1j * beta
    transfer = expm(generator * delta)
    stress0 = np.array([0.7 - 0.2j, -0.4 + 0.3j, 0.5 + 0.1j])
    state0 = np.concatenate((old_matrix @ stress0, stress0))
    state1 = transfer @ state0
    return float(np.linalg.norm(state1[:3] - new_matrix @ state1[3:]))
