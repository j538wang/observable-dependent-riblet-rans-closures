"""Bounded cell homogenization, 1-D SA comparison, and saved-profile replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import root

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from riblet_homogenization.solver import CoefficientSolver
from riblet_homogenization.virtual_origins import VortexMode, extract_virtual_origins

CONTRACT = ROOT / "inputs/cf_third_geometry_de1_extrapolation_20261130_v1.json"
OUT = ROOT / "results/cf_third_geometry_de1_extrapolation_20261130_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, record):
    with (OUT / f"{name}.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


class SymmetricTriangleCell(CoefficientSolver):
    """Use the established staggered cell operators on a new triangular wall."""

    def __init__(self, angle_degrees, cells, height):
        # The superclass only allocates geometry bookkeeping here. Matrices
        # and immersed-wall stencils are created lazily using the new shape.
        super().__init__("triangular60", cells, height)
        half_angle = math.radians(angle_degrees) / 2
        self.side_slope = 1 / math.tan(half_angle)
        self.vertz = self.side_slope / 2 + 1e-8
        self.ztop = self.nz * self.dz - self.vertz
        self.ztopm = self.ztop - self.dz / 2

    def in_body(self, y, z):
        return z <= self.vertz - abs(y - self.verty) * self.side_slope


def cell_stage(c, values):
    spec = c["geometry"]
    period = spec["period_plus"]
    depth = 0.5 / math.tan(math.radians(spec["tip_angle_degrees"]) / 2)
    groove_length = period * math.sqrt(depth / 2)
    if groove_length > spec["maximum_groove_length_plus"]:
        raise ValueError("Groove size is outside the frozen envelope")
    mode = spec["mode"]
    vortex = VortexMode(wavelength=mode["wavelength_plus"], height=mode["height_plus"],
                       spanwise_to_wall_normal_ratio=mode["amplitude_ratio"],
                       phase=math.pi * mode["phase_over_pi"])
    values.update(groove_length_plus=groove_length, depth_over_period=depth, cells={})
    for grid in spec["cell_grids"]:
        started = time.monotonic()
        solver = SymmetricTriangleCell(spec["tip_angle_degrees"], grid,
                                       spec["cell_height_periods"])
        coeff = solver.compute()
        origins = extract_virtual_origins(coeff, period, order=spec["order"], mode=vortex,
                                          fit_height=spec["origin_fit_height_plus"],
                                          fit_points=spec["origin_fit_points"])
        offset = (-c["channel"]["driving_force_plus"] * period**2 * coeff["h2_px"]
                  / c["channel"]["nu_plus"])
        values["cells"][str(grid)] = {
            "coefficients": coeff, "l_u_plus": origins["l_U_plus"],
            "l_t_plus": origins["l_T_plus"], "net_slip_plus": origins["l_U_minus_l_T_plus"],
            "pressure_offset_plus": offset, "joint_fit_residual": origins["fit_residual_joint"],
            "wall_seconds": time.monotonic() - started,
        }
    coarse, fine = (values["cells"][str(n)] for n in spec["cell_grids"])
    limit = spec["maximum_origin_grid_change_plus"]
    values["gates"] = {
        "positive_lengths_and_net_slip": all(
            0 < row["l_t_plus"] < row["l_u_plus"] for row in (coarse, fine)),
        "origin_fit": max(row["joint_fit_residual"] for row in (coarse, fine))
        <= spec["maximum_origin_fit_residual"],
        "origin_grid_change": max(abs(fine[key] - coarse[key])
                                  for key in ("l_u_plus", "l_t_plus")) <= limit,
        "pressure_offset_grid_change": abs(fine["pressure_offset_plus"] - coarse["pressure_offset_plus"])
        <= spec["maximum_pressure_offset_grid_change_plus"],
    }
    return all(values["gates"].values())


def mesh(n, height, stretch):
    weights = stretch ** np.linspace(0.0, 1.0, n)
    faces = np.r_[0.0, np.cumsum(height * weights / weights.sum())]
    faces[-1] = height
    return faces, (faces[:-1] + faces[1:]) / 2


def seed_profile(channel):
    seed = channel["seed"]
    field = (ROOT / seed["path"]).read_text(encoding="utf-8")
    hit = re.search(r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;",
                    field, re.S)
    if hit is None or int(hit[1]) != seed["cells"]:
        raise ValueError("Frozen positive SA seed has unexpected field format")
    q = np.fromstring(hit[2], sep=" ") / seed["molecular_nu"]
    if q.size != seed["cells"] or not np.all(np.isfinite(q) & (q > 0)):
        raise ValueError("Frozen SA seed is not finite and positive")
    _, centres = mesh(seed["cells"], channel["height_plus"], channel["last_to_first_cell_width"])
    return centres, q


def fv_arm(channel, gates, n, l_u, l_t, cp, seed, sa):
    faces, y = mesh(n, channel["height_plus"], channel["last_to_first_cell_width"])
    nu, force = channel["nu_plus"], channel["driving_force_plus"]
    widths = np.diff(faces)
    dx = np.diff(y)
    weight = (faces[1:-1] - y[:-1]) / dx
    target = force * (faces[-1] - faces)
    distance = y + l_t
    sigma, kappa = sa["sigmaNut"], sa["kappa"]
    cw1 = sa["Cb1"] / kappa**2 + (1.0 + sa["Cb2"]) / sigma
    started = time.monotonic()
    q_seed = np.interp(distance, *seed)
    calls = 0

    def face_mean(a):
        return a[:-1] * (1 - weight) + a[1:] * weight

    def operator(q):
        # Same positive-SA model form, modified-vorticity floor and linear
        # finite-volume face accounting as the archived OpenFOAM parity route.
        chi = q / nu
        fv1 = chi**3 / (chi**3 + sa["Cv1"]**3)
        nut = q * fv1
        uwall = cp + l_u * target[0] / nu
        gradient_faces = target[1:-1] / (nu + face_mean(nut))
        u = uwall + np.cumsum(np.r_[y[0] * target[0] / nu, dx * gradient_faces])
        omega = np.abs(np.diff(np.r_[uwall, face_mean(u), u[-1]]) / widths)
        qwall = q[0] * l_t / (y[0] + l_t)
        qgrad = np.diff(np.r_[qwall, face_mean(q), q[-1]]) / widths
        fv2 = 1 - chi / (1 + chi * fv1)
        modified = np.maximum(omega + fv2 * q / (kappa * distance)**2, sa["Cs"] * omega)
        ratio = np.minimum(q / (np.maximum(modified, 1e-30) * (kappa * distance)**2), 10)
        g = ratio + sa["Cw2"] * (ratio**6 - ratio)
        fw = g * ((1 + sa["Cw3"]**6) / (g**6 + sa["Cw3"]**6))**(1 / 6)
        sources = sa["Cb1"] * modified * q - cw1 * fw * (q / distance)**2
        sources += sa["Cb2"] / sigma * qgrad**2
        flux = np.r_[(nu + qwall) / sigma * (q[0] - qwall) / y[0],
                     (nu + face_mean(q)) / sigma * np.diff(q) / dx, 0.0]
        return sources + np.diff(flux) / widths, u, nut, uwall, qwall, sources, flux

    def residual(log_ratio):
        nonlocal calls
        calls += 1
        if (calls > gates["max_assembly_calls_per_arm"]
                or time.monotonic() - started > gates["maximum_seconds_per_sa_arm"]):
            raise TimeoutError("Frozen SA assembly-call or wall-time cap reached")
        return operator(q_seed * np.exp(log_ratio))[0]

    fit = root(residual, np.zeros(n), method="hybr",
               options={"band": (2, 2), "xtol": gates["root_xtol"], "factor": 0.5,
                        "maxfev": gates["max_assembly_calls_per_arm"]})
    q = q_seed * np.exp(fit.x)
    res, u, nut, wu, wq, sources, flux = operator(q)
    shear = np.r_[nu * (u[0] - wu) / y[0], (nu + face_mean(nut)) * np.diff(u) / dx, 0.0]
    elapsed = time.monotonic() - started
    q_res = float(np.max(abs(res)))
    u_res = float(np.max(abs(shear - target)))
    qualified = (bool(fit.success) and np.all(np.isfinite(q) & (q > 0))
                 and q_res <= gates["max_abs_volume_normalized_SA_residual"]
                 and u_res <= gates["max_absolute_momentum_face_defect"]
                 and q[-1] >= gates["minimum_midplane_nuTilda_plus"]
                 and elapsed <= gates["maximum_seconds_per_sa_arm"])
    return {
        "qualified": bool(qualified), "root_message": fit.message, "assembly_calls": calls,
        "wall_seconds": elapsed, "max_SA_residual": q_res, "max_momentum_face_defect": u_res,
        "l_u_plus": l_u, "l_t_plus": l_t, "pressure_offset_plus": cp,
        "wall_u_plus": float(wu), "wall_nuTilda_plus": float(wq),
        "y_faces_plus": faces.tolist(), "U_plus": u.tolist(), "nuTilda_plus": q.tolist(),
        "nu_t_plus": nut.tolist(), "SA_diffusive_flux": flux.tolist(),
        "SA_cell_sources": sources.tolist(),
    }


def velocity_and_shear(arm):
    faces = np.array(arm["y_faces_plus"])
    y = (faces[:-1] + faces[1:]) / 2
    u = np.array(arm["U_plus"])
    tau = np.asarray(arm["nu_t_plus"]) * np.gradient(u, y, edge_order=2)
    return np.interp(np.arange(100, 151), y, u), np.interp(np.arange(5, 31), y, tau)


def compare(metrics, grids):
    coarse, fine = (metrics[str(n)] for n in grids)
    comparisons = {}
    for observable in ("outer_shift_plus", "integrated_shear_plus"):
        values = {a: fine[a][observable] for a in ("D", "E1")}
        gap = values["D"] - values["E1"]
        coarse_gap = coarse["D"][observable] - coarse["E1"][observable]
        half = {a: 0.5 * abs(values[a] - coarse[a][observable]) for a in values}
        resolution = 2 * sum(half.values())
        comparisons[observable] = {
            "D_minus_E1_fine": gap, "D_minus_E1_coarse": coarse_gap,
            "half_widths_per_arm": half, "pair_resolution": resolution,
            "resolved_on_fine": bool(abs(gap) > resolution),
            "same_nonzero_sign": bool(gap * coarse_gap > 0),
        }
    outer = comparisons["outer_shift_plus"]
    shear = comparisons["integrated_shear_plus"]
    return comparisons, {
        "outer_match_at_numerical_resolution": not outer["resolved_on_fine"],
        "outer_within_0p02_practical_tolerance": bool(abs(outer["D_minus_E1_fine"]) <= 0.02),
        "integrated_shear_distinguished": shear["resolved_on_fine"] and shear["same_nonzero_sign"],
    }


def sa_stage(c, values):
    cell = read(OUT / "cell.json")
    if cell["status"] != "PASS_CELL_INPUT_ONLY" or cell["freeze_sha256"] != values["freeze_sha256"]:
        raise ValueError("Cell generation has not qualified for this freeze")
    values["cell_sha256"] = digest(OUT / "cell.json")
    coeff = cell["cells"][str(c["geometry"]["production_coefficient_grid"])]
    channel = c["channel"]
    cp = coeff["pressure_offset_plus"]
    parameters = {"smooth": (0.0, 0.0, 0.0), "E1": (coeff["net_slip_plus"], 0.0, cp),
                  "D": (coeff["l_u_plus"], coeff["l_t_plus"], cp)}
    sa = read(ROOT / channel["SA_coefficients_source"])["sa_coefficients"]
    seed = seed_profile(channel)
    values["profiles"], values["metrics"] = {}, {}
    for grid in channel["grids"]:
        group = values["profiles"][str(grid)] = {}
        metrics = values["metrics"][str(grid)] = {}
        smooth = None
        for arm in channel["arms"]:
            group[arm] = fv_arm(channel, c["caps_and_numerical_gates"], grid,
                                *parameters[arm], seed, sa)
            if not group[arm]["qualified"]:
                raise ValueError(f"Frozen numerical gate failed at {grid}/{arm}")
            u, tau = velocity_and_shear(group[arm])
            if arm == "smooth":
                smooth = u
            metrics[arm] = {"outer_shift_plus": float(np.mean(smooth - u)),
                            "integrated_shear_plus": float(np.trapz(tau)),
                            "shear_at_yplus_10": float(tau[5])}
    values["comparisons"], values["gates"] = compare(values["metrics"], channel["grids"])
    return (values["gates"]["outer_match_at_numerical_resolution"]
            and values["gates"]["integrated_shear_distinguished"])


def frozen_inputs(c):
    paths = {
        CONTRACT, Path(__file__).resolve(), ROOT / c["channel"]["seed"]["path"],
        ROOT / c["channel"]["SA_coefficients_source"],
        ROOT / "scripts/replay_cf_third_geometry_de1_extrapolation_v1.py",
    }
    paths.update((ROOT / "src/riblet_homogenization" / name)
                 for name in ("solver.py", "ebc.py", "virtual_origins.py"))
    paths.update(ROOT / path for path in c["protected_results"])
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "cell", "sa"))
    stage = parser.parse_args().stage
    contract = read(CONTRACT)
    if stage == "freeze":
        OUT.mkdir(parents=True, exist_ok=False)
        save("freeze", {"status": "FROZEN_BEFORE_CELL_OR_SA_EXECUTION",
                        "sha256": frozen_inputs(contract)})
        return 0
    freeze = OUT / "freeze.json"
    record = {"status": "FAIL_NUMERICAL_EXECUTION_RETAINED", "release": contract["release"],
              "freeze_sha256": digest(freeze)}
    if (OUT / f"{stage}.json").exists():
        raise FileExistsError(f"Refusing to rerun or replace the recorded {stage} stage")
    try:
        if read(freeze)["sha256"] != frozen_inputs(contract):
            raise ValueError("Frozen contract, protected results, or implementation drift")
        for path, gate in contract["protected_results"].items():
            if read(ROOT / path)[gate["key"]] != gate["value"]:
                raise ValueError("Historical failure status changed")
        if stage == "cell":
            record["status"] = ("PASS_CELL_INPUT_ONLY" if cell_stage(contract, record)
                                else "FAIL_CELL_INPUT_RETAINED")
        else:
            record["status"] = ("PASS_THIRD_GEOMETRY_MODEL_ONLY" if sa_stage(contract, record)
                                else "FAIL_THIRD_GEOMETRY_MODEL_HYPOTHESIS_RETAINED")
    except Exception as error:
        record["error"] = repr(error)
    save(stage, record)
    print(record["status"], record.get("error", ""), flush=True)
    return 2 if record["status"] == "FAIL_NUMERICAL_EXECUTION_RETAINED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
