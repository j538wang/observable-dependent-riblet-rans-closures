"""A preregistered, frozen-SA-state harmonic-response screen.

This solves only the linearised mean-momentum equation with archived nu_t
frozen.  It must never be read as a full unsteady SA or physical riblet test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


FIELD = re.compile(r"internalField\s+nonuniform\s+List<scalar>\s+160\s*\((.*?)\)\s*;", re.S)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_field(root: Path, entry: dict) -> np.ndarray:
    relative = Path(entry["case"].replace("\\", "/")) / str(entry["iteration"]) / "nut"
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("source path escaped project root")
    expected = entry["profile"]["field_hashes"]["nut"]
    if sha256(path) != expected:
        raise ValueError(f"qualified nu_t field hash drift: {path}")
    match = FIELD.search(path.read_text(encoding="utf-8"))
    if not match:
        raise ValueError("invalid OpenFOAM scalar field")
    values = np.fromstring(match.group(1), sep=" ")
    if len(values) != 160 or not np.all(np.isfinite(values)) or np.min(values) < 0:
        raise ValueError("invalid nu_t profile")
    return values


def mesh(height: float, cells: int) -> tuple[np.ndarray, np.ndarray]:
    ratio = 40.0 ** (1 / (cells - 1))
    widths = ratio ** np.arange(cells, dtype=float)
    widths *= height / widths.sum()
    centres = np.cumsum(widths) - 0.5 * widths
    return widths, centres


def harmonic_response(height: float, nu: float, nut: np.ndarray,
                      b: float, c_pressure: float, omega: float,
                      cells: int) -> dict:
    widths, y = mesh(height, cells)
    _, source_y = mesh(height, 160)
    a = nu + np.interp(y, source_y, nut)
    if not np.all(a >= nu) or b < 0:
        raise ValueError("nonphysical viscosity or slip")
    face = 2 * a[:-1] * a[1:] / (a[:-1] + a[1:])
    conduct = face / np.diff(y)
    lower = np.zeros(cells - 1, dtype=complex)
    upper = np.zeros(cells - 1, dtype=complex)
    diag = np.full(cells, 1j * omega, dtype=complex)
    rhs = np.ones(cells, dtype=complex)
    left_conduct = a[0] / (y[0] + b)
    diag[0] += left_conduct / widths[0]
    rhs[0] += left_conduct * c_pressure / widths[0]
    for i, conduct_i in enumerate(conduct):
        right = conduct_i / widths[i]
        left = conduct_i / widths[i + 1]
        diag[i] += right
        diag[i + 1] += left
        upper[i] = -right
        lower[i] = -left
    matrix = diags((lower, diag, upper), (-1, 0, 1), format="csc")
    u = spsolve(matrix, rhs)
    if not np.all(np.isfinite(u)):
        raise ValueError("non-finite harmonic solution")
    bulk = np.dot(widths, u) / height
    wall_shear = left_conduct * (u[0] - c_pressure)
    return {
        "bulk": [float(bulk.real), float(bulk.imag)],
        "wall_shear": [float(wall_shear.real), float(wall_shear.imag)],
        "outer_at_50_plus": None,
        "max_abs_residual": float(np.max(np.abs(matrix @ u - rhs))),
    }


def complex_pair(pair: list[float]) -> complex:
    return complex(pair[0], pair[1])


def pair(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def manufactured_check() -> float:
    # For constant a=nu=1, G=1, b=C=omega=0 on 0<=y<=1:
    # u(y)=y-y^2/2, hence the exact bulk response is 1/3.
    result = harmonic_response(1.0, 1.0, np.zeros(160), 0.0, 0.0, 0.0, 640)
    return abs(complex_pair(result["bulk"]) - 1 / 3) / (1 / 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol["status"] != "PROSPECTIVE_MODEL_INTERNAL_SCREEN_ONLY":
        raise ValueError("protocol state drift")
    design_path = root / "data/cf_kit_invariant_order2_sa_design_20261018_v1.json"
    analysis_path = root / "results/cf_kit_net_slip_discriminant_v1/analysis_v1.json"
    if sha256(design_path) != protocol["source_design_sha256"]:
        raise ValueError("design source hash drift")
    if sha256(analysis_path) != protocol["source_analysis_sha256"]:
        raise ValueError("analysis source hash drift")
    if (protocol["frequency_omega_H_over_utau"] != [0.0, 0.1, 1.0, 5.0]
            or protocol["normal_cell_levels"] != [160, 320, 640]):
        raise ValueError("frequency or grid membership drift")
    design = json.loads(design_path.read_text(encoding="utf-8"))
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    if analysis["original_D_joint_accuracy"] != "FAIL_MODEL_DNS_0P2_RETAINED":
        raise ValueError("original negative accuracy result missing")
    manufactured = manufactured_check()
    if manufactured > protocol["numerical_gate"]["manufactured_constant_diffusivity_max_relative_error"]:
        raise ValueError(f"manufactured check failed: {manufactured}")
    out: dict = {
        "version": protocol["version"],
        "status": "NUMERIC_MODEL_INTERNAL_SCREEN_ONLY",
        "protocol_sha256": sha256(args.protocol),
        "design_sha256": sha256(design_path),
        "analysis_sha256": sha256(analysis_path),
        "manufactured_bulk_relative_error": manufactured,
        "scientific_model_accuracy": "FAIL_MODEL_DNS_0P2_RETAINED",
        "independent_non_equilibrium_validation": False,
        "shapes": {},
    }
    nu = float(design["physics"]["nu"])
    for shape in protocol["shapes"]:
        geom = design["geometry"][shape]
        height = float(geom["crest_to_midplane_height"])
        utau = math.sqrt(height * float(design["physics"]["specific_streamwise_body_force"]))
        cp = float(geom["constant_order2_wall_forcing"])
        arms = analysis["results"][shape]["arms"]
        shape_result: dict = {"arms": {}, "primary": {}}
        for arm in protocol["arms"]:
            entry = arms[arm]["grid_160"]
            nut = source_field(root, entry)
            b = float(geom["lU"]) - (float(geom["lT"]) if arm.startswith("E1") else 0.0)
            arm_result: dict = {"nut_sha256": entry["profile"]["field_hashes"]["nut"],
                                "slip_length": b, "frequencies": {}}
            for cells in protocol["normal_cell_levels"]:
                static = harmonic_response(height, nu, nut, b, cp, 0.0, cells)
                static_bulk = complex_pair(static["bulk"])
                for nondim in protocol["frequency_omega_H_over_utau"]:
                    omega = nondim * utau / height
                    response = harmonic_response(height, nu, nut, b, cp, omega, cells)
                    if response["max_abs_residual"] > 1e-8:
                        raise ValueError("linear solve residual gate failed")
                    response["normalised_bulk"] = pair(complex_pair(response["bulk"]) / static_bulk)
                    arm_result["frequencies"].setdefault(str(nondim), {})[str(cells)] = response
            changes = {}
            for nondim in protocol["frequency_omega_H_over_utau"]:
                levels = arm_result["frequencies"][str(nondim)]
                fine = complex_pair(levels["320"]["normalised_bulk"])
                very_fine = complex_pair(levels["640"]["normalised_bulk"])
                relative_change = abs(very_fine - fine) / max(abs(very_fine), 1e-14)
                changes[str(nondim)] = relative_change
            arm_result["grid_relative_change_320_to_640"] = changes
            arm_result["grid_gate_pass"] = all(
                value < protocol["numerical_gate"]["relative_320_to_640_complex_change"]
                for value in changes.values()
            )
            shape_result["arms"][arm] = arm_result
        d = shape_result["arms"]["D_dual_origin"]["frequencies"]["1.0"]
        e = shape_result["arms"]["E1_pressure_aware_net"]["frequencies"]["1.0"]
        d640, e640 = complex_pair(d["640"]["normalised_bulk"]), complex_pair(e["640"]["normalised_bulk"])
        d320, e320 = complex_pair(d["320"]["normalised_bulk"]), complex_pair(e["320"]["normalised_bulk"])
        gap = abs(d640 - e640)
        grid = abs(d640 - d320) + abs(e640 - e320)
        relative = gap / max(abs(d640), abs(e640))
        gate = protocol["numerical_gate"]
        shape_result["primary"] = {
            "complex_D_minus_E1": pair(d640 - e640),
            "absolute_gap": gap,
            "relative_gap": relative,
            "combined_320_to_640_change": grid,
            "distinction_ratio": gap / grid if grid else None,
            "resolved": bool(grid > 0 and gap > gate["distinction_multiplier_over_combined_grid_change"] * grid
                             and relative > gate["minimum_relative_primary_difference"]),
        }
        out["shapes"][shape] = shape_result
    grids_pass = all(arm["grid_gate_pass"] for row in out["shapes"].values()
                     for arm in row["arms"].values())
    if not grids_pass:
        out["status"] = "FAIL_FROZEN_VISCOSITY_GRID_GATE"
    elif all(row["primary"]["resolved"] for row in out["shapes"].values()):
        out["status"] = "PASS_FROZEN_VISCOSITY_RESPONSE_DISTINCTION_ONLY"
    else:
        out["status"] = "FAIL_NO_RESOLVED_FROZEN_VISCOSITY_DISTINCTION"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
