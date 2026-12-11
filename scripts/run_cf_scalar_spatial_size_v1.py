"""Frozen bounded spatial SA comparison and 75-degree texture-size scan."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import brentq

from audit_cf_scalar_profile_and_source_v1 import static_gap
from audit_cf_spatial_apg_matched_pilot_edge_flux_v1 import items
from run_cf_li_s14_spatial_zpg_v1 import banded_newton
from run_cf_third_geometry_de1_extrapolation_v1 import (
    CONTRACT as TEXTURE_SOURCE, ROOT, VortexMode, extract_virtual_origins,
    fv_arm, mesh, read, seed_profile, velocity_and_shear,
)

CONTRACT = ROOT / "inputs/cf_scalar_spatial_size_20261202_v1.json"
OUT = ROOT / "results/cf_scalar_spatial_size_20261202_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def checked_inputs(spec):
    inputs = {ROOT / spec["donor"] / name: sha for name, sha in spec["donor_hashes"].items()}
    inputs[ROOT / spec["retained_texture_cell"]] = spec["retained_texture_cell_sha256"]
    actual = {str(path.relative_to(ROOT)): digest(path) for path in inputs}
    if any(actual[str(path.relative_to(ROOT))] != sha for path, sha in inputs.items()):
        raise ValueError("A frozen source hash differs")
    texture = read(TEXTURE_SOURCE)
    sa_path = ROOT / texture["channel"]["SA_coefficients_source"]
    seed_path = ROOT / texture["channel"]["seed"]["path"]
    protected = [ROOT / name for name in spec["negative_records"]]
    dependencies = [CONTRACT, TEXTURE_SOURCE, sa_path, seed_path, Path(__file__).resolve()]
    dependencies += [ROOT / "scripts" / name for name in (
        "run_cf_li_s14_spatial_zpg_v1.py", "run_cf_third_geometry_de1_extrapolation_v1.py",
        "audit_cf_scalar_profile_and_source_v1.py", "audit_cf_spatial_apg_matched_pilot_edge_flux_v1.py",
    )]
    dependencies += list((ROOT / "src/riblet_homogenization").glob("*.py"))
    actual.update({str(path.relative_to(ROOT)): digest(path) for path in dependencies + protected})
    return actual, texture, read(sa_path)["sa_coefficients"]


def donor(spec):
    root = ROOT / spec["donor"]
    points = np.array([np.fromstring(row.strip("()"), sep=" ") for row in items(root / "points")])
    velocity = np.array([np.fromstring(row.strip("()"), sep=" ") for row in items(root / "0/U")])
    q = np.array([float(row) for row in items(root / "0/nuTilda")])
    if points.shape != velocity.shape or len(points) != len(q):
        raise ValueError("The inlet lists are misaligned")
    y, lookup, inverse = np.unique(points[:, 1], return_index=True, return_inverse=True)
    if np.max(abs(velocity[lookup][inverse] - velocity)) > 1e-12 or not np.array_equal(q[lookup][inverse], q):
        raise ValueError("The two periodic inlet copies disagree")
    if y[0] < 0 or y[-1] < spec["spatial"]["top"] or min(q) <= 0:
        raise ValueError("Missing inlet coverage or a nonpositive SA value")
    return y, velocity[lookup, 0], q[lookup]


class SpatialGrid:
    def __init__(self, c, sa, source, grid):
        self.c, self.sa = c, sa
        self.n, self.dx = grid
        self.ell = c["period"] / c["period_plus"]
        self.ut = c["nu"] / self.ell
        self.ue0 = np.interp(c["top"], source[0], source[1])
        self.qtop = np.interp(c["top"], source[0], source[2]) / c["nu"]
        self.faces, self.y = mesh(self.n, c["top"] / self.ell, c["wall_normal_width_ratio"])
        self.width = np.diff(self.faces)
        self.dy = np.diff(np.r_[0, self.y, self.faces[-1]])
        self.fraction = (self.faces[1:-1] - self.y[:-1]) / self.dy[1:-1]
        self.inlet = (np.interp(self.y * self.ell, source[0], source[1]) / self.ut,
                      np.zeros(self.n + 1),
                      np.interp(self.y * self.ell, source[0], source[2]) / c["nu"])
        self.b_D = c["slip_D"] / self.ell
        self.l_D = c["turbulent_origin_D"] / self.ell

    def pressure(self, x, apg):
        c = self.c
        z = max(x - c["split"], 0) if apg else 0
        ramp = c["ramp_length"]
        p = c["pressure_gradient"] * (min(z, ramp)**2 / (2 * ramp) + max(z - ramp, 0))
        px = c["pressure_gradient"] * min(z / ramp, 1)
        return p, px

    def measure(self, state, ue, uwall):
        y = np.r_[0, self.y, self.faces[-1]]
        uq = np.r_[uwall, state[0], ue]
        points = np.linspace(0, self.faces[-1], self.c["shape_intervals"] + 1)
        normalized = np.interp(points, y, uq) / ue
        delta = np.trapz(1 - normalized, x=points) * self.ell
        theta = np.trapz(normalized * (1 - normalized), x=points) * self.ell
        if theta <= 0:
            raise ValueError("Nonpositive truncated momentum thickness")
        return {"H12": float(delta / theta), "delta_star": float(delta), "theta": float(theta)}

    def march(self, start, finish, state, b, lt, apg, total_deadline):
        c, sa = self.c, self.sa
        deadline = min(total_deadline, time.monotonic() + c["max_seconds_per_march"])
        sigma, kappa = sa["sigmaNut"], sa["kappa"]
        cw1 = sa["Cb1"] / kappa**2 + (1 + sa["Cb2"]) / sigma
        dx = self.dx / self.ell
        width, dy, fraction = self.width, self.dy, self.fraction
        distance = self.y + lt
        scale = np.sqrt(width[:, None])
        stations, profiles = {}, {}
        maxima = np.zeros(4)

        def to_faces(center, bottom, top):
            return np.r_[bottom, center[:-1] * (1 - fraction) + center[1:] * fraction, top]

        def nut(q):
            return q * q**3 / (q**3 + sa["Cv1"]**3)

        for step in range(round(start / self.dx) + 1, round(finish / self.dx) + 1):
            x = step * self.dx
            p, px = self.pressure(x, apg)
            prev_p, _ = self.pressure(x - self.dx, apg)
            ue = np.sqrt(self.ue0**2 - 2 * p) / self.ut
            force = (p - prev_p) / (self.ut**2 * dx)
            cp = c["h2px"] * c["period_plus"]**2 * px * self.ell / self.ut**2
            old_u, old_v, old_q = state
            calls = 0

            def evaluate(flat):
                u, v_inner, log_ratio = flat.reshape(self.n, 3).T
                v = np.r_[0, v_inner]
                q = old_q * np.exp(log_ratio)
                uw = (b * u[0] + self.y[0] * cp) / (self.y[0] + b)
                qw = lt * q[0] / (self.y[0] + lt)
                uf = to_faces(u, uw, ue)
                qf = to_faces(q, qw, self.qtop)
                du = np.diff(np.r_[uw, u, ue]) / dy
                dq = np.diff(np.r_[qw, q, self.qtop]) / dy
                tau = (1 + to_faces(nut(q), nut(qw), nut(self.qtop))) * du
                mass = (u - old_u) / dx + np.diff(v) / width
                inertia = (u**2 - old_u**2) / dx + force
                mom = inertia + np.diff(v * uf - tau) / width
                omega = abs(np.diff(uf) / width)
                fv2 = 1 - q / (1 + nut(q))
                shat = np.maximum(omega + fv2 * q / (kappa * distance)**2, sa["Cs"] * omega)
                r = np.minimum(q / ((kappa * distance)**2 * np.maximum(shat, 1e-30)), 10)
                g = r + sa["Cw2"] * (r**6 - r)
                fw = g * ((1 + sa["Cw3"]**6) / (g**6 + sa["Cw3"]**6))**(1 / 6)
                sources = sa["Cb1"] * shat * q - cw1 * fw * (q / distance)**2
                sources += sa["Cb2"] / sigma * (np.diff(qf) / width)**2
                vc = (v[:-1] + v[1:]) / 2
                advect = u * (q - old_q) / dx + vc * np.where(vc >= 0, dq[:-1], dq[1:])
                turb = advect - sources - np.diff((1 + qf) / sigma * dq) / width
                return u, v, q, uw, qw, mass, mom, turb, inertia, uf, tau

            def residual(flat):
                nonlocal calls
                calls += 1
                if calls > c["max_evaluations_per_plane"] or time.monotonic() > deadline:
                    raise TimeoutError(f"Spatial march cap at x={x}")
                _, _, _, _, _, mass, mom, turb, *_ = evaluate(flat)
                return (np.column_stack((mom, ue * mass, turb)) * scale).ravel()

            initial = np.column_stack((old_u, old_v[1:], np.zeros(self.n))).ravel()
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                fit = banded_newton(residual, initial,
                                    {"band": (6, 6), "maxfev": c["max_newton_updates_per_plane"]})
                u, v, q, uw, qw, mass, mom, turb, inertia, uf, tau = evaluate(fit.x)
            max_res = np.max(abs(np.r_[mass, mom, turb]))
            flow_defect = np.max(abs(v[1:] + np.cumsum((u - old_u) / dx * width)))
            momentum_defect = np.max(abs(tau[0] + np.r_[0, np.cumsum(inertia * width)] + v * uf - tau))
            if (not np.isfinite(max_res) or max_res > c["max_cell_residual_plus"]
                    or not np.all((u > 0) & (u < 1.05 * ue)) or not np.all(q > 0)
                    or tau[0] <= 0 or flow_defect > c["max_mass_integral_plus"]
                    or momentum_defect > c["max_relative_momentum_integral"] * tau[0]):
                raise ValueError(f"Numerical gate x={x}, b={b:.7g}, lt={lt:.7g}, APG={apg}, "
                                 f"res={max_res:.9g}, mass={flow_defect:.9g}, mom={momentum_defect:.9g}, "
                                 f"min_q={q.min():.9g}, tau_w={tau[0]:.9g}. {fit.message}")
            maxima = np.maximum(maxima, (max_res, flow_defect, momentum_defect / tau[0], calls))
            state = u, v, q
            if x in c["stations"]:
                stats = self.measure(state, ue, uw)
                stats.update(p=float(p), px=float(px), Ue=float(ue * self.ut), tau_wall_plus=float(tau[0]))
                stations[str(int(x))] = stats
                profiles[str(int(x))] = {
                    "U_plus": u.tolist(), "U_previous_plus": old_u.tolist(), "V_faces_plus": v.tolist(),
                    "U_faces_plus": uf.tolist(), "q_plus": q.tolist(), "q_wall_plus": float(qw),
                    "tau_faces_plus": tau.tolist(), "pressure_gradient_plane_plus": float(force),
                    "u_wall_plus": float(uw),
                }
        return state, {"maxima": dict(zip(("cell_residual", "mass_integral", "momentum_integral_relative",
                                           "plane_evaluations"), maxima.tolist())),
                       "stations": stations, "profiles": profiles}


def texture_screen(spec, texture, sa, result):
    c, geometry = texture["channel"], texture["geometry"]
    gates = texture["caps_and_numerical_gates"]
    seed = seed_profile(c)
    coefficients = read(ROOT / spec["retained_texture_cell"])["cells"]["160"]["coefficients"]
    mode = VortexMode()
    rows = result["periods"] = {}
    deadline = time.monotonic() + spec["texture_stage_seconds"]
    for period in spec["texture_periods_plus"]:
        origins = extract_virtual_origins(coefficients, period, order=geometry["order"], mode=mode,
                                          fit_height=geometry["origin_fit_height_plus"],
                                          fit_points=geometry["origin_fit_points"])
        b, lt = origins["l_U_plus"], origins["l_T_plus"]
        if not (0 < lt < b and origins["fit_residual_joint"] <= geometry["maximum_origin_fit_residual"]):
            raise ValueError(f"Modal origin gate failed at s+={period}")
        cp = -c["driving_force_plus"] * period**2 * coefficients["h2_px"] / c["nu_plus"]
        record = rows[str(period)] = {"origins": origins, "grids": {}}
        for n in c["grids"]:
            grid = record["grids"][str(n)] = {}
            for arm, lu, lq in (("D", b, lt), ("E1", b - lt, 0)):
                if time.monotonic() > deadline:
                    raise TimeoutError("Texture stage hard cap reached")
                grid[arm] = fv_arm(c, gates, n, lu, lq, cp, seed, sa)
                if not grid[arm]["qualified"]:
                    raise ValueError(f"SA texture residual gate failed at s+={period}, n={n}, arm={arm}")
            d, e = (grid[arm] for arm in ("D", "E1"))
            dt, ds = velocity_and_shear(d)
            et, es = velocity_and_shear(e)
            faces = np.array(d["y_faces_plus"])
            y = (faces[:-1] + faces[1:]) / 2
            metric = static_gap(y, np.array(d["U_plus"]), np.array(e["U_plus"]),
                                np.array(d["nu_t_plus"]), np.array(e["nu_t_plus"]), float(np.trapz(ds-es)))
            outer_mean = float(np.mean(dt - et))
            slip_gap = outer_mean - metric["best_mean_shift"]
            allowance = spec["texture_outer_tolerance_plus"]
            grid["metrics"] = {**metric, "outer_shift": outer_mean, "b_outer_minus_b_near": slip_gap,
                               "outer_constrained_rms_lower_bound":
                                   float(np.hypot(metric["optimal_l2_rms"], max(abs(slip_gap)-allowance, 0)))}
    result["status"] = "PASS_TEXTURE_SWEEP_MODEL_ONLY"


def spatial_screen(spec, sa, source, result):
    c = spec["spatial"]
    deadline = time.monotonic() + c["max_seconds_overall"]
    grids = result["grids"] = {}
    for grid in c["grids"]:
        g = SpatialGrid(c, sa, source, grid)
        d_parent, d_start = g.march(0, c["split"], g.inlet, g.b_D, g.l_D, False, deadline)
        outer = np.arange(c["outer_y_plus"][0], c["outer_y_plus"][1] + 1)
        target = float(np.interp(outer, g.y, d_parent[0]).mean())
        data = grids[str(g.n)] = {"geometry": {"y_plus": g.y.tolist(), "faces_plus": g.faces.tolist(),
                                              "dx": g.dx, "viscous_length": g.ell, "u_tau_ref": g.ut},
                                  "D_upstream": d_start, "calibration": [], "arms": {}}
        matches = {}

        def mismatch(b):
            if b not in matches:
                if len(matches) >= c["max_calibration_marches_per_grid"]:
                    raise TimeoutError("Calibration march cap")
                state, evidence = g.march(0, c["split"], g.inlet, b, 0, False, deadline)
                gap = float(np.interp(outer, g.y, state[0]).mean() - target)
                matches[b] = state, evidence, gap
                data["calibration"].append({"b_plus": b, "error_plus": gap, "maxima": evidence["maxima"]})
            return matches[b][2]

        b = brentq(mismatch, *c["scalar_slip_bracket_plus"], xtol=2e-6,
                   maxiter=c["max_calibration_marches_per_grid"] - 2)
        if abs(mismatch(b)) > c["match_tolerance_plus"]:
            raise ValueError("Upstream E1* matching tolerance failed")
        e_parent, e_start, gap = matches[b]
        data.update(E1star_b_plus=b, upstream_mismatch_plus=gap, E1star_upstream=e_start)
        for arm, parent, slip, lt in (("D", d_parent, g.b_D, g.l_D), ("E1star", e_parent, b, 0)):
            for apg in (False, True):
                _, run = g.march(c["split"], c["stations"][-1], parent, slip, lt, apg, deadline)
                data["arms"][arm + ("_APG" if apg else "_ZPG")] = run
        rows = data["station_contrasts"] = {}
        for station in c["stations"]:
            key = str(station)
            values = {arm: (run["stations"][key] if station > c["split"] else
                            (d_start if arm.startswith("D_") else e_start)["stations"][key])
                      for arm, run in data["arms"].items()}
            d = values["D_APG"]["H12"] - values["D_ZPG"]["H12"]
            e = values["E1star_APG"]["H12"] - values["E1star_ZPG"]["H12"]
            rows[key] = {"arms": values, "D_increment": d, "E1star_increment": e, "I": d - e}
    fine, coarse = tuple(grids.values())[::-1]
    result["resolution"] = {}
    for station in c["stations"]:
        key = str(station)
        f, b = (run["station_contrasts"][key]["I"] for run in (fine, coarse))
        limit = 2 * max(c["minimum_increment_resolution"], abs(f - b))
        result["resolution"][key] = {"coarse": b, "fine": f, "threshold": limit,
                                     "resolved": bool(f * b > 0 and abs(f) > limit)}
    result["status"] = ("PASS_RESOLVED_MODEL_INCREMENT" if result["resolution"][str(c["stations"][-1])]["resolved"]
                        else "QUALIFIED_MODEL_MARCH_INCREMENT_NOT_RESOLVED")


def preflight(spec, sa, source, result):
    c = spec["spatial"]
    deadline = time.monotonic() + c["max_seconds_per_march"]
    result["short_marches"] = {}
    for grid in c["grids"]:
        g = SpatialGrid(c, sa, source, grid)
        if any(round(x / g.dx) * g.dx != x for x in c["stations"]):
            raise ValueError("Station positions are not shared by the grids")
        if g.pressure(c["split"], True) != (0, 0) or g.pressure(c["stations"][-1], False) != (0, 0):
            raise ValueError("Pre-split or ZPG pressure is inconsistent")
        if 2 * g.pressure(c["stations"][-1], True)[0] >= g.ue0**2:
            raise ValueError("Prescribed Bernoulli edge velocity would vanish")
        for name, b, lt in (("D", g.b_D, g.l_D), ("E1_nominal", g.b_D-g.l_D, 0)):
            _, record = g.march(0, g.dx * c["preflight_planes"], g.inlet, b, lt, False, deadline)
            result["short_marches"][f"{g.n}_{name}"] = record["maxima"]
    result["status"] = "PASS_PREFLIGHT"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "texture", "spatial"))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (stage + ".json")
    if path.exists():
        raise FileExistsError(path)
    spec = read(CONTRACT)
    started = time.monotonic()
    result = {"status": "FAIL_RETAINED", "scope": spec["scope"]}
    try:
        bindings, texture, sa = checked_inputs(spec)
        result["inputs"] = bindings
        source = donor(spec)
        if stage != "preflight":
            gate = read(OUT / "preflight.json")
            if gate["status"] != "PASS_PREFLIGHT" or gate["inputs"] != bindings:
                raise ValueError("Preflight absent or no longer binds the inputs")
        if stage == "preflight":
            preflight(spec, sa, source, result)
        elif stage == "texture":
            texture_screen(spec, texture, sa, result)
        else:
            spatial_screen(spec, sa, source, result)
        if bindings != checked_inputs(spec)[0]:
            raise ValueError("Input or protected result changed during execution")
    except Exception as exc:
        result.update(status="FAIL_RETAINED", reason=f"{type(exc).__name__}: {exc}")
    result["elapsed_seconds"] = time.monotonic() - started
    save(path, result)
    print(result["status"], result.get("reason", ""), path)
    return int(result["status"].startswith("FAIL"))


if __name__ == "__main__":
    raise SystemExit(main())
