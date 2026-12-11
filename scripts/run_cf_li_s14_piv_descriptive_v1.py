"""Replay the station-conditioned Li s+=14 D/E1 comparison in three stages."""

import argparse
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE_HASHES = {
    "1f4a9ac9e35433b6776275d703d8f402bb4a4f8bfc60d276ca0378dff79a09a7",
    "7ed275f70df5aa60fd321738a2336b7869cc5df53646816c572283ab7707440c",
}
HEIGHTS = (20, 29, 50, 100)
OUTER = tuple(range(60, 151))
SMOOTH_UTAU, RIBLET_UTAU = 0.0101, 0.0097
LENGTH_MM = 19.3 / 185
PITCH_MM = 1.4
CREST_MM = 0.18 * PITCH_MM
LEVELS = (-1, 0, 1)
GRIDS = (80, 160)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def smooth_kinematics(pdf, out):
    import pdfplumber

    # Fig. 3(a): triangles are the measured smooth-wall mean markers.
    left, right, top, bottom = 100.9034, 265.02, 81.7, 214.173
    with pdfplumber.open(pdf) as doc:
        panel = doc.pages[4].crop((128, 80, 266.3, 215))
        symbols = (curve for curve in panel.curves
                   if len(curve["pts"]) == 4 and curve["pts"][0] == curve["pts"][-1]
                   and curve["stroking_color"] == (0.75, 0.679688, 0.669922, 0.902344)
                   and 2.48 < curve["width"] < 2.54 and 2.14 < curve["height"] < 2.20)
        xy = sorted({tuple(sum(axis) / 3 for axis in zip(*c["pts"][:3])) for c in symbols})
    markers = [[2 * 200 ** ((x - left) / (right - left)),
                2 + 20 * (bottom - y) / (bottom - top)] for x, y in xy]
    if len(markers) < 30 or not 5 < markers[0][0] < 7 or markers[-1][0] < 200:
        raise ValueError("Missing smooth-wall mean figure markers")
    write(out / "smooth_kinematics.json", {"source_sha256": digest(pdf), "markers_y_U_plus": markers})


def shape_tables(markers, np):
    """Freeze a shared ZPG similarity shape using only the smooth mean plot."""
    samples = np.asarray(markers)
    physical = samples[(samples[:, 0] > 0) & (samples[:, 0] < 185)]
    y, u = np.concatenate(([0], physical[:, 0], [185])), np.concatenate(([0], physical[:, 1], [0.191 / SMOOTH_UTAU]))
    f = np.minimum(np.maximum.accumulate(u), u[-1]) / u[-1]
    eta = y / 185
    return eta, f


def similarity(eta, f, at, np):
    """Integrate the piecewise-linear shape and its square exactly."""
    widths = np.diff(eta)
    primitive = np.r_[0, np.cumsum(widths * (f[:-1] + f[1:]) / 2)]
    square = np.r_[0, np.cumsum(widths * (f[:-1]**2 + f[:-1] * f[1:] + f[1:]**2) / 3)]
    cumulative = primitive * f - square
    if cumulative[-1] <= 0 or np.any(np.diff(cumulative) < -1e-12):
        raise ValueError("Non-monotone ZPG total-stress load")
    idx = np.clip(np.searchsorted(eta, at, side="right") - 1, 0, len(eta) - 2)
    part = at - eta[idx]
    value = f[idx] + part * (f[idx + 1] - f[idx]) / widths[idx]
    integral = primitive[idx] + part * (f[idx] + value) / 2
    int_sq = square[idx] + part * (f[idx]**2 + f[idx] * value + value**2) / 3
    stress = 1 - (integral * value - int_sq) / cumulative[-1]
    return stress, integral / cumulative[-1]


def station(n, delta, edge, l_u, l_t, shape, seed, sa, design, q_start=None):
    """Local positive-SA solve in each wall's own wall units."""
    import numpy as np
    from scipy.optimize import root
    from run_cf_third_geometry_de1_extrapolation_v1 import fv_arm, mesh

    faces, y = mesh(n, delta, design["channel"]["last_to_first_cell_width"])
    width, dy = np.diff(faces), np.diff(y)
    weight = (faces[1:-1] - y[:-1]) / dy
    total, _ = similarity(*shape, faces / delta, np)
    _, advection = similarity(*shape, y / delta, np)
    # As Ue is constant, U q_x + V q_y = -u_tau^2 I/(Ue J(1)) q_y.
    distance = y + l_t
    sigma, kappa = sa["sigmaNut"], sa["kappa"]
    cw1 = sa["Cb1"] / kappa**2 + (1 + sa["Cb2"]) / sigma
    started = time.monotonic()
    calls = 0
    seed_calls = 0
    if q_start is None:
        channel = dict(design["channel"], height_plus=delta, driving_force_plus=1 / delta)
        baseline = fv_arm(channel, design["caps_and_numerical_gates"], n, l_u, l_t, 0, seed, sa)
        if not baseline["qualified"]:
            raise ValueError("Parallel numerical seed failed its own residual gate")
        seed_calls = baseline["assembly_calls"]
        q_start = baseline["nuTilda_plus"]
        ramps = (0.02, 0.10, 0.25, 0.50, 0.75, 0.85, 0.93, 0.97, 0.99, 0.997, 0.9995, 1.0)
    else:
        ramps = (1.0,)
    linear = 1 - faces / delta

    def face_mean(a):
        return a[:-1] * (1 - weight) + a[1:] * weight

    def operator(q, ramp):
        load = linear * (1 - ramp) + total * ramp
        q_edge = (1 - ramp) * q[-1]
        fv1 = q**3 / (q**3 + sa["Cv1"]**3)
        nut = q * fv1
        slope = load[1:-1] / (1 + face_mean(nut))
        u = l_u + np.cumsum(np.r_[load[0] * y[0], dy * slope])
        omega = np.abs(np.diff(np.r_[l_u, face_mean(u), u[-1]]) / width)
        q_wall = q[0] * l_t / distance[0]
        qgrad = np.diff(np.r_[q_wall, face_mean(q), q_edge]) / width
        upstream = np.diff(np.r_[q, q_edge]) / np.r_[dy, faces[-1] - y[-1]]
        fv2 = 1 - q / (1 + q * fv1)
        mod = np.maximum(omega + fv2 * q / (kappa * distance)**2, sa["Cs"] * omega)
        ratio = np.minimum(q / (np.maximum(mod, 1e-30) * (kappa * distance)**2), 10)
        g = ratio + sa["Cw2"] * (ratio**6 - ratio)
        fw = g * ((1 + sa["Cw3"]**6) / (g**6 + sa["Cw3"]**6))**(1 / 6)
        source = (sa["Cb1"] * mod * q - cw1 * fw * (q / distance)**2
                  + sa["Cb2"] / sigma * qgrad**2 + ramp * advection / edge * upstream)
        flux = np.r_[(1 + q_wall) / sigma * (q[0] - q_wall) / y[0],
                     (1 + face_mean(q)) / sigma * np.diff(q) / dy,
                     (1 + q_edge) * (q_edge - q[-1]) / (sigma * (faces[-1] - y[-1]))]
        return source + np.diff(flux) / width, u, nut

    def residual(log_ratio, q_base, ramp):
        nonlocal calls
        calls += 1
        if calls > 400 or time.monotonic() - started > 20:
            raise TimeoutError("Station arm exceeded its 400 assembly / 20 s hard cap")
        return operator(q_base * np.exp(log_ratio), ramp)[0] * np.sqrt(width)

    q = np.asarray(q_start)
    for ramp in ramps:
        fit = root(residual, np.zeros(n), args=(q, ramp), method="hybr",
                   options={"band": (2, 2), "xtol": 1e-10, "factor": 0.5, "maxfev": 400})
        q = q * np.exp(fit.x)
        stage_values = abs(operator(q, ramp)[0])
        stage_residual = float(np.max(stage_values))
        if not (np.all(np.isfinite(q) & (q > 0)) and stage_residual <= 1e-8):
            raise ValueError(f"{n=}, {delta=}, {l_u=}, {l_t=}, {ramp=}, {fit.message}, "
                             f"{stage_residual=}, y_peak={y[int(np.argmax(stage_values))]}, q_min={q.min()}")
    res, u, nut = operator(q, 1)
    momentum = np.r_[(u[0] - l_u) / y[0], (1 + face_mean(nut)) * np.diff(u) / dy, 0]
    res_max = float(np.max(abs(res)))
    momentum_max = float(np.max(abs(momentum - total)))
    if not (np.all(np.isfinite(q) & (q > 0)) and q.max() > 10
            and res_max <= 1e-8 and momentum_max <= 1e-12):
        raise ValueError(f"{n=}, {delta=}, {l_u=}, {l_t=}, {fit.message}, {res_max=}, {momentum_max=}")
    shear = nut * np.gradient(u, y, edge_order=2)
    return {"y": y.tolist(), "U": u.tolist(), "shear": shear.tolist(), "nuTilda": q.tolist(),
            "l_u": l_u, "l_t": l_t, "residual_max": res_max, "momentum_defect": momentum_max,
            "edge_velocity_model_minus_source": float(u[-1] - edge),
            "assembly_calls": calls, "seed_assembly_calls": seed_calls}


def grid_model(out):
    import numpy as np
    from run_cf_third_geometry_de1_extrapolation_v1 import CONTRACT, cell_stage, seed_profile
    from riblet_homogenization.virtual_origins import VortexMode, extract_virtual_origins

    design = read(CONTRACT)
    seed = seed_profile(design["channel"])
    sa_path = ROOT / design["channel"]["SA_coefficients_source"]
    sa = read(sa_path)["sa_coefficients"]
    theta = math.degrees(2 * math.atan(PITCH_MM / (2 * 1.4)))
    ratio = RIBLET_UTAU / SMOOTH_UTAU
    design["geometry"].update(tip_angle_degrees=theta, period_plus=ratio * PITCH_MM / LENGTH_MM)
    design["channel"]["driving_force_plus"] = 0
    cell = {}
    if not cell_stage(design, cell):
        write(out / "cell_failure.json", cell)
        raise ValueError(f"Cell qualification failed: {cell['gates']}")
    geometry = design["geometry"]
    mode = geometry["mode"]
    vortex = VortexMode(wavelength=mode["wavelength_plus"], height=mode["height_plus"],
                       spanwise_to_wall_normal_ratio=mode["amplitude_ratio"], phase=math.pi * mode["phase_over_pi"])
    shape = shape_tables(read(out / "smooth_kinematics.json")["markers_y_U_plus"], np)
    smooth, riblet, origin, failures = {}, {}, {}, {}
    for level in (0, -1, 1):
        scale_s = 1 + 0.01 * level
        scale_r = ratio * scale_s
        origin[str(level)] = lengths = extract_virtual_origins(
            cell["cells"]["160"]["coefficients"], scale_r * PITCH_MM / LENGTH_MM,
            order=geometry["order"], mode=vortex, fit_height=geometry["origin_fit_height_plus"],
            fit_points=geometry["origin_fit_points"])
        l_u, l_t = lengths["l_U_plus"], lengths["l_T_plus"]
        if not (0 < l_t < l_u and lengths["fit_residual_joint"] <= geometry["maximum_origin_fit_residual"]):
            raise ValueError(f"Station geometry invalid at friction perturbation {level}")
        smooth[str(level)] = {}
        riblet[str(level)] = {}
        for n in GRIDS:
            smooth[str(level)][str(n)] = station(n, 185 * scale_s, 0.191 / (scale_s * SMOOTH_UTAU),
                                                0, 0, shape, seed, sa, design,
                                                None if not level else smooth["0"][str(n)]["nuTilda"])
            arms = {}
            for name, slip, origin_shift in (("D", l_u, l_t), ("E1", l_u - l_t, 0)):
                try:
                    arms[name] = station(n, 20.6 / LENGTH_MM * scale_r, 0.193 / (scale_r * SMOOTH_UTAU),
                                         slip, origin_shift, shape, seed, sa, design,
                                         None if not level else riblet["0"][str(n)][name]["nuTilda"])
                except (ValueError, TimeoutError) as exc:
                    if not level:
                        write(out / "nominal_failure.json", {"grid": n, "arm": name, "failure": str(exc)})
                        raise
                    failures[f"{level}/{n}/{name}"] = str(exc)
            riblet[str(level)][str(n)] = arms
        fine = riblet[str(level)][str(GRIDS[-1])]
        if not {"D", "E1"} <= set(fine):
            continue
        # With frozen similarity advection, E1's wall slip translates U exactly.
        diff = np.mean([np.interp(np.asarray(OUTER) * scale_r, fine[name]["y"], fine[name]["U"])
                        for name in ("D", "E1")], axis=1)
        slip_change = float(diff[0] - diff[1])
        for n in GRIDS:
            arms = riblet[str(level)][str(n)]
            if not {"D", "E1"} <= set(arms):
                continue
            e1 = arms["E1"]
            if e1["l_u"] + slip_change < 0:
                raise ValueError("Matched E1 has negative slip")
            matched = station(n, 20.6 / LENGTH_MM * scale_r, 0.193 / (scale_r * SMOOTH_UTAU),
                              e1["l_u"] + slip_change, 0, shape, seed, sa, design, e1["nuTilda"])
            gap = scale_r * np.mean(np.interp(np.asarray(OUTER) * scale_r, matched["y"], matched["U"])
                                   - np.interp(np.asarray(OUTER) * scale_r, arms["D"]["y"], arms["D"]["U"]))
            if abs(gap) > 0.02 or max(abs(np.array(matched["shear"]) - e1["shear"])) > 1e-10:
                raise ValueError(f"Outer match or slip translation failed on {n}: {gap=}")
            arms["E1_matched"] = matched
            arms["matched_gap_nominal_smooth_units"] = float(gap)
    write(out / "paired_model.json", {"protocol_sha256": digest(out / "protocol.md"),
          "smooth_kinematics_sha256": digest(out / "smooth_kinematics.json"),
          "base_contract_sha256": digest(CONTRACT), "SA_coefficients_sha256": digest(sa_path),
          "implementation_sha256": digest(Path(__file__)),
          "similarity_shape": {"eta": shape[0].tolist(), "F": shape[1].tolist()},
          "cell": cell, "geometry": geometry, "origin_by_riblet_friction_level": origin,
          "smooth": smooth, "riblet": riblet, "retained_sensitivity_failures": failures})


def compare(pdf, out):
    import pdfplumber
    from read_cf_public_piv_figure_points_v1 import read_li_line

    pair = read(out / "paired_model.json")
    if (pair["protocol_sha256"] != digest(out / "protocol.md")
            or pair["smooth_kinematics_sha256"] != digest(out / "smooth_kinematics.json")
            or pair["implementation_sha256"] != digest(Path(__file__))
            or read(out / "smooth_kinematics.json")["source_sha256"] != digest(pdf)):
        raise ValueError("Model inputs changed before the shear comparison")
    with pdfplumber.open(pdf) as doc:
        panel = doc.pages[4].crop((101.24, 335, 266.37, 382.34))
        lines_s, lines_r = ([line["pts"] for line in panel.lines if line["stroking_color"] == color]
                            for color in ((3.052e-05, 0.845703, 3.052e-05, 3.052e-05),
                                          (1.0, 0.982422, 0.135986, 0.167725)))
    with (out / "figure_sensitivity.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["crest_offset_mm", "smooth_friction_change", "riblet_friction_change", "height_nominal_plus", "figure", "lower", "upper"])
        for crest, ls, lr, y in product(LEVELS, LEVELS, LEVELS, HEIGHTS):
            s, r = 1 + 0.01 * ls, RIBLET_UTAU / SMOOTH_UTAU * (1 + 0.01 * lr)
            delta = crest * 0.643 / 2
            mean_s, low_s, high_s = read_li_line(lines_s, y * s, s**2)
            mean_r, low_r, high_r = read_li_line(lines_r, (y + (CREST_MM + delta) / LENGTH_MM) * r, r**2)
            writer.writerow([delta, 0.01 * ls, 0.01 * lr, y, mean_r - mean_s, low_r - high_s, high_r - low_s])


def score(out):
    import numpy as np

    pair = read(out / "paired_model.json")
    with (out / "figure_sensitivity.csv").open(newline="", encoding="utf-8") as stream:
        data = [tuple(float(v) for v in row.values()) for row in csv.DictReader(stream)]
    if len(data) != 27 * len(HEIGHTS) or tuple(sorted({row[3] for row in data})) != HEIGHTS:
        raise ValueError("Unexpected figure sensitivity coverage")
    rows = []
    for scope, crest, ls, lr, n in product(("calibration_only", "fully_resolved"), LEVELS, LEVELS, LEVELS, GRIDS):
        values = [row[4:] for row in data if row[:3] == (crest * 0.643 / 2, 0.01 * ls, 0.01 * lr)]
        ref, lo, hi = np.asarray(values).T
        model_ls, model_lr = (ls, lr) if scope == "fully_resolved" else (0, 0)
        s, r = 1 + 0.01 * model_ls, RIBLET_UTAU / SMOOTH_UTAU * (1 + 0.01 * model_lr)
        arms = pair["riblet"][str(model_lr)][str(n)]
        if "E1_matched" not in arms:
            continue
        smooth = pair["smooth"][str(model_ls)][str(n)]

        def sample(arm, points, multiplier, field):
            x = np.asarray(points) * multiplier
            return np.interp(x, arm["y"], arm[field], left=np.nan, right=np.nan)

        tau_s = s**2 * sample(smooth, HEIGHTS, s, "shear")
        model = {name: r**2 * sample(arms[name], HEIGHTS, r, "shear") - tau_s
                 for name in ("D", "E1", "E1_matched")}
        vel_s = s * sample(smooth, OUTER, s, "U")
        outer = {name: float(np.mean(r * sample(arms[name], OUTER, r, "U") - vel_s)) for name in model}
        d, e = model["D"], model["E1_matched"]
        # RMS^2_D - RMS^2_E1 is affine in the reference ordinate. The interval
        # is exact over the Cartesian product of the four graphical ranges.
        gap1 = (d - e) * (d + e - 2 * lo)
        gap2 = (d - e) * (d + e - 2 * hi)
        rows.append({"scope": scope, "crest_offset_mm": crest * 0.643 / 2, "smooth_friction_change": 0.01 * ls,
                     "riblet_friction_change": 0.01 * lr, "grid": n,
                     "reference": ref.tolist(), "reference_lo": lo.tolist(), "reference_hi": hi.tolist(),
                     "model": {name: v.tolist() for name, v in model.items()}, "outer": outer,
                     "model_rms": {name: float(np.sqrt(np.mean((v - ref)**2))) for name, v in model.items()},
                     "mse_D_minus_E1_bounds": [float(np.minimum(gap1, gap2).mean()),
                                                 float(np.maximum(gap1, gap2).mean())]})
    write(out / "comparison.json", {"status": "DESCRIPTIVE_ONLY_FROZEN_SCORE_UNSCORED",
          "physical_D_over_E1": "NOT_ESTABLISHED", "paired_model_sha256": digest(out / "paired_model.json"),
          "figure_sensitivity_sha256": digest(out / "figure_sensitivity.csv"),
          "nominal_heights_plus": HEIGHTS, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smooth", "pair", "figure", "compare"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--pdf", type=Path)
    args = parser.parse_args()
    if args.stage in ("smooth", "figure"):
        if args.pdf is None or digest(args.pdf) not in SOURCE_HASHES:
            parser.error("Pass the published PDF with a verified source hash")
        (smooth_kinematics if args.stage == "smooth" else compare)(args.pdf, args.out)
    elif args.stage == "pair":
        grid_model(args.out)
    else:
        score(args.out)
