"""Bounded smooth-wall ZPG march and conservative momentum ledger at Li's station."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import root

from run_cf_li_s14_piv_descriptive_v1 import ROOT, digest, read, write
from run_cf_third_geometry_de1_extrapolation_v1 import mesh


def blasius():
    def rhs(_, state):
        f, slope, curvature = state
        return slope, curvature, -0.5 * f * curvature

    fit = solve_ivp(rhs, (0, 16), (0, 0, 0.3320573362152),
                    rtol=1e-11, atol=1e-13, dense_output=True)
    eta = np.linspace(0, 16, 16001)
    velocity = fit.sol(eta)[1]
    if not fit.success or abs(velocity[-1] - 1) > 1e-9:
        raise ValueError("Independent Blasius profile failed")
    return fit.sol, float(np.interp(0.99, velocity, eta))


def banded_newton(fun, initial, options):
    """Use coloured finite differences and a compact band factorisation."""
    lo, hi = options["band"]
    n = len(initial)
    columns = np.arange(n)
    offsets = np.arange(-hi, lo + 1)
    rows = columns[None, :] + offsets[:, None]
    valid = (rows >= 0) & (rows < n)
    state = initial.copy()
    value = fun(state)
    for _ in range(options["maxfev"]):
        error = np.max(abs(value))
        if error < 2e-12:
            return SimpleNamespace(x=state, message="Banded Newton converged")
        compact = np.zeros_like(rows, dtype=float)
        step = 1e-7 * np.maximum(abs(state), 1)
        for color in range(lo + hi + 1):
            cols = columns[color::lo + hi + 1]
            shifted = state.copy()
            shifted[cols] += step[cols]
            column_rows = rows[:, cols]
            response = (fun(shifted) - value)[np.clip(column_rows, 0, n - 1)]
            compact[:, cols] = np.where(valid[:, cols], response / step[cols], 0)
        try:
            move = solve_banded((lo, hi), compact, -value)
        except (np.linalg.LinAlgError, ValueError) as exc:
            return SimpleNamespace(x=state, message=f"Banded matrix failure: {exc}")
        for half_power in range(8):
            trial = state + move / 2**half_power
            trial_value = fun(trial)
            if np.max(abs(trial_value)) < error:
                state, value = trial, trial_value
                break
        else:
            return SimpleNamespace(x=state, message="Banded Newton line search stalled")
    return SimpleNamespace(x=state, message="Banded Newton exceeded update cap")


def march(spec, grid, sa, inlet, seed_amplitude, total_deadline, solve):
    phy, gates, caps = (spec[k] for k in ("physical", "numerical_gates", "caps"))
    viscous_length = phy["delta_reported_m"] / phy["Re_tau_reported"]
    upper = phy["Ue_m_per_s"] / phy["u_tau_reference_m_per_s"]
    x0 = phy["trip_x_m"] / viscous_length
    x_end = phy["measurement_x_m"] / viscous_length
    dx = (x_end - x0) / grid["nx"]
    n = grid["ny"]
    faces, y = mesh(n, phy["top_m"] / viscous_length, spec["wall_normal_end_to_start_width_ratio"])
    width = np.diff(faces)
    dy = np.diff(np.r_[0, y, faces[-1]])
    fraction = (faces[1:-1] - y[:-1]) / dy[1:-1]
    inflate = np.sqrt(x0 / upper)
    velocity = upper * inlet[0](np.minimum(y / inflate, 16))[1]
    normal = np.zeros(n + 1)
    sa_active = seed_amplitude is not None
    q_top = 3.0 if sa_active else 0.0
    scaled_y = y / (inlet[1] * inflate)
    q = q_top * (-np.expm1(-scaled_y))
    if sa_active:
        q += seed_amplitude * 2 * scaled_y * np.exp(1 - 2 * scaled_y)
    sigma, kappa = sa["sigmaNut"], sa["kappa"]
    cw1 = sa["Cb1"] / kappa**2 + (1 + sa["Cb2"]) / sigma
    last_record = None
    stream = []
    start = time.monotonic()
    deadline = min(total_deadline, start + caps["maximum_seconds_per_arm"])
    tracks = {"max_cell_residual": 0.0, "max_mass_residual": 0.0,
              "max_momentum_integral_relative_defect": 0.0, "max_root_calls_per_station": 0}

    def to_faces(values, bottom, top):
        return np.r_[bottom, values[:-1] * (1 - fraction) + values[1:] * fraction, top]

    for index in range(1, grid["nx"] + 1):
        old_u, old_q = velocity, q
        base_q = q if sa_active else np.zeros(n)
        calls = 0

        def evaluate(state):
            u, v_unknown, qlog = state.reshape(n, 3).T
            v = np.r_[0, v_unknown]
            local_q = base_q * np.exp(qlog)
            u_face = to_faces(u, 0, upper)
            du_face = np.diff(np.r_[0, u, upper]) / dy
            fv1 = local_q**3 / (local_q**3 + sa["Cv1"]**3)
            nut_top = q_top * q_top**3 / (q_top**3 + sa["Cv1"]**3)
            visc = to_faces(local_q * fv1, 0, nut_top)
            tau = (1 + visc) * du_face
            mass = (u - old_u) / dx + np.diff(v) / width
            x_momentum = (u**2 - old_u**2) / dx
            momentum = x_momentum + np.diff(v * u_face - tau) / width

            if sa_active:
                q_face = to_faces(local_q, 0, q_top)
                q_slope = np.diff(np.r_[0, local_q, q_top]) / dy
                dq_cell = np.diff(q_face) / width
                omega = abs(np.diff(u_face) / width)
                fv2 = 1 - local_q / (1 + local_q * fv1)
                modified = np.maximum(omega + fv2 * local_q / (kappa * y)**2, sa["Cs"] * omega)
                r = np.minimum(local_q / ((kappa * y)**2 * np.maximum(modified, 1e-30)), 10)
                g = r + sa["Cw2"] * (r**6 - r)
                fw = g * ((1 + sa["Cw3"]**6) / (g**6 + sa["Cw3"]**6))**(1 / 6)
                sa_source = (sa["Cb1"] * modified * local_q - cw1 * fw * (local_q / y)**2
                             + sa["Cb2"] / sigma * dq_cell**2)
                v_cell = (v[:-1] + v[1:]) / 2
                advection = u * (local_q - old_q) / dx
                advection += v_cell * np.where(v_cell >= 0, q_slope[:-1], q_slope[1:])
                turbulence = advection - sa_source - np.diff((1 + q_face) / sigma * q_slope) / width
            else:
                turbulence = qlog
            return mass, momentum, turbulence, local_q, tau, du_face, v, u_face, x_momentum

        def residual(state):
            nonlocal calls
            calls += 1
            if calls > caps["maximum_calls_per_plane"] or time.monotonic() > deadline:
                raise TimeoutError("Bounded spatial solve reached its cap")
            mass, momentum, turb, *_ = evaluate(state)
            return (np.column_stack((momentum, upper * mass, turb)) * np.sqrt(width[:, None])).ravel()

        try:
            initial = np.column_stack((velocity, normal[1:], np.zeros(n))).ravel()
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                fit = solve(residual, initial, options={"band": (6, 6), "xtol": 1e-9, "factor": 0.5,
                                                       "maxfev": caps["maximum_calls_per_plane"]})
                mass, momentum, turb, next_q, tau, du, v, u_face, x_mom = evaluate(fit.x)
            next_u = fit.x.reshape(n, 3)[:, 0].copy()
            max_res = float(np.max(abs(np.r_[mass, momentum, turb])))
            if (not np.isfinite(max_res) or max_res > gates["max_cell_residual_in_nominal_viscous_units"]
                    or not np.all(np.isfinite(next_u) & (next_u > 0) & (next_u < 1.02 * upper))
                    or (sa_active and not np.all(np.isfinite(next_q) & (next_q > 0)))):
                raise ValueError(f"Station residual {max_res}; solver: {fit.message}")
            # Integrating the local equation gives tau_wall + streamwise inertia and cross-flow transport.
            local_inertia = np.r_[0, np.cumsum(x_mom * width)]
            ledger = tau[0] + local_inertia + v * u_face
            defect = np.max(abs(ledger - tau)) / tau[0]
            if defect > gates["max_wall_integral_momentum_defect_relative"] or tau[0] <= 0:
                raise ValueError(f"Integrated momentum failure, relative defect {defect}")
        except (ValueError, TimeoutError, FloatingPointError) as exc:
            return {"status": "FAIL_RETAINED_SPATIAL_NUMERICS", "failed_step": index, "reason": str(exc),
                    "maxima_before_failure": tracks, "station_rows": stream,
                    "last_verified_station": last_record}
        velocity, normal, q = next_u, v, next_q
        x = (x0 + index * dx) * viscous_length
        theta = np.dot((velocity / upper) * (1 - velocity / upper), width)
        delta = np.interp(0.99, np.r_[0, np.maximum.accumulate(velocity / upper), 1], np.r_[0, y, faces[-1]])
        tracks["max_cell_residual"] = max(tracks["max_cell_residual"], max_res)
        tracks["max_mass_residual"] = max(tracks["max_mass_residual"], float(np.max(abs(mass))))
        tracks["max_momentum_integral_relative_defect"] = max(tracks["max_momentum_integral_relative_defect"], float(defect))
        tracks["max_root_calls_per_station"] = max(tracks["max_root_calls_per_station"], calls)
        stream.append({"x_m": x, "theta_m": float(theta * viscous_length), "delta99_m": float(delta * viscous_length),
                       "u_tau_m_per_s": float(np.sqrt(tau[0]) * phy["u_tau_reference_m_per_s"]),
                       "tau_wall_plus": float(tau[0]), "tau_top_plus": float(tau[-1]),
                       "max_momentum_relative_defect": float(defect)})
        last_record = {"x_m": x, "x_step_plus": dx, "y_center_plus": y.tolist(), "y_face_plus": faces.tolist(),
                       "U_center_plus": velocity.tolist(), "U_previous_center_plus": old_u.tolist(),
                       "V_face_plus": v.tolist(), "U_face_plus": u_face.tolist(), "nuTilda_plus": q.tolist(),
                       "tau_total_face_plus": tau.tolist(), "tau_viscous_face_plus": du.tolist(),
                       "tau_turbulent_face_plus": (tau - du).tolist(),
                       "streamwise_inertia_integral_plus": local_inertia.tolist(),
                       "momentum_ledger_face_plus": ledger.tolist()}
    return {"status": "PASS_NUMERICAL_MARCH", "starting_station_m": phy["trip_x_m"],
            "grid": grid, "inlet_seed_amplitude": seed_amplitude, "maxima": tracks,
            "last_verified_station": last_record, "station_rows": stream}


def measured_comparison(run, spec, smooth_markers, measured, budget):
    gate = spec["comparison"]
    endpoint = run["last_verified_station"]
    stats = run["station_rows"][-1]
    mean_x, mean_values = np.asarray(smooth_markers).T
    h_vel = gate["mean_y_plus"]
    ref_vel = np.interp(h_vel, mean_x, mean_values, left=np.nan, right=np.nan)
    model_vel = np.interp(h_vel, endpoint["y_center_plus"], endpoint["U_center_plus"], left=np.nan, right=np.nan)
    h_tau = gate["shear_y_plus"]
    exp_tau = np.asarray([measured[str(h)]["tau"] for h in h_tau])
    viscous_estimates = np.asarray([r["approx_fig_viscous_s"] for r in budget.values()])
    low = exp_tau[:, 1] + viscous_estimates.min(axis=0)
    high = exp_tau[:, 2] + viscous_estimates.max(axis=0)
    native = {k: np.interp(h_tau, endpoint["y_face_plus"], endpoint[k], left=np.nan, right=np.nan)
              for k in ("tau_total_face_plus", "tau_viscous_face_plus", "tau_turbulent_face_plus")}
    defect = np.maximum(np.maximum(low - native["tau_total_face_plus"], native["tau_total_face_plus"] - high), 0)
    model_error = model_vel - ref_vel
    phy = spec["physical"]
    values = {"u_tau_relative": stats["u_tau_m_per_s"] / phy["u_tau_reference_m_per_s"] - 1,
              "delta99_relative": stats["delta99_m"] / phy["delta_reported_m"] - 1,
              "theta_relative": stats["theta_m"] / phy["theta_reported_m"] - 1,
              "mean_U_plus_RMS": float(np.sqrt(np.mean(model_error**2))),
              "mean_U_plus_max": float(np.max(abs(model_error))),
              "shear_distance_outside_figure_envelope_RMS": float(np.sqrt(np.mean(defect**2))),
              "shear_distance_outside_figure_envelope_max": float(np.max(defect))}
    thresholds = {"u_tau_relative": gate["relative_u_tau_max"], "delta99_relative": gate["relative_delta99_max"],
                  "theta_relative": gate["relative_theta_max"],
                  **{k: gate[k if k.endswith("_max") else f"{k}_max"] for k in values if k not in
                     ("u_tau_relative", "delta99_relative", "theta_relative")}}
    passed = {name: abs(val) <= thresholds[name] for name, val in values.items()}
    return {"x_m": stats["x_m"], "mean_y_plus": h_vel, "U_reference_plus": ref_vel.tolist(),
            "U_model_plus": model_vel.tolist(), "shear_y_plus": h_tau,
            "figure_shear_plus_lower": low.tolist(), "figure_shear_plus_upper": high.tolist(),
            "shear_plus": {k: v.tolist() for k, v in native.items()},
            "values": values, "gates": passed, "thresholds": thresholds}


def main(out, solve):
    plan_file = out / "protocol.json"
    spec = read(plan_file)
    history = ROOT / "results/cf_li_s14_shear_ofat_20261201_v1"
    historic = read(history / "replay.json")["retained_original_failures_checked"]
    checked_inputs = {**spec["source_inputs"], **historic}
    for name, expected in checked_inputs.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen source or FAIL record drift: {name}")
    stations = ["coarse", "fine"]
    plans = [(f"blasius_{gr}", gr, None) for gr in stations]
    plans.extend((f"smooth_{gr}", gr, 20) for gr in stations)
    plans.extend((f"smooth_fine_seed{seed}", "fine", seed) for seed in (3, 40))
    if sum(spec["grids"][grid]["nx"] for _, grid, _ in plans) > spec["caps"]["maximum_steps"]:
        raise ValueError("Planned march exceeds the total station budget")
    inlet = blasius()
    phy, gate = spec["physical"], spec["numerical_gates"]
    nu = phy["delta_reported_m"] * phy["u_tau_reference_m_per_s"] / phy["Re_tau_reported"]
    station_x, edge = phy["measurement_x_m"], phy["Ue_m_per_s"]
    blasius_delta = inlet[1] * np.sqrt(nu * station_x / edge)
    blasius_friction = np.sqrt(nu * edge * 0.3320573362152 / np.sqrt(nu * station_x / edge))
    sa = read(ROOT / "inputs/cf_non_eq_320_coupled_fv_root_candidate_20261022_v1.json")["sa_coefficients"]
    smooth_markers = read(ROOT / "results/cf_li_s14_piv_model_20261201_v1/smooth_kinematics.json")["markers_y_U_plus"]
    measured = read(history / "figure_checks.json")["realizability"]["smooth"]
    budget = read(history / "nearwall_budget.json")["figure_slope_window_mm"]
    total_deadline = time.monotonic() + spec["caps"]["maximum_seconds_total"]
    summaries = {}
    for name, grid, amplitude in plans:
        if amplitude is not None and any(not summaries[f"blasius_{g}"]["verified"] for g in stations):
            break
        run = march(spec, spec["grids"][grid], sa, inlet, amplitude, total_deadline, solve)
        summary = {"execution": run["status"], "stations": len(run["station_rows"])}
        if run["status"] == "PASS_NUMERICAL_MARCH":
            stats = run["station_rows"][-1]
            summary["endpoint"] = stats
            summary["numerics"] = run["maxima"]
            if amplitude is None:
                rel_verify = {"delta99": stats["delta99_m"] / blasius_delta - 1,
                              "u_tau": stats["u_tau_m_per_s"] / blasius_friction - 1}
                summary["blasius_relative_error"] = rel_verify
                summary["verified"] = bool(max(abs(x) for x in rel_verify.values()) <= gate["laminar_verify_u_tau_delta99_relative"])
            else:
                summary["measured_comparison"] = measured_comparison(run, spec, smooth_markers, measured, budget)
        elif amplitude is None:
            summary["verified"] = False
        write(out / f"{name}.json", run)
        summaries[name] = summary
    agreement = {}
    if all("measured_comparison" in summaries.get(f"smooth_{g}", {}) for g in stations):
        c, f = (summaries[f"smooth_{g}"]["measured_comparison"] for g in stations)
        agreement = {"fine_coarse_u_tau_relative": abs(c["values"]["u_tau_relative"] - f["values"]["u_tau_relative"]),
                     "fine_coarse_delta99_relative": abs(c["values"]["delta99_relative"] - f["values"]["delta99_relative"]),
                     "fine_coarse_U_plus_max": float(np.max(abs(np.asarray(c["U_model_plus"]) - f["U_model_plus"]))),
                     "fine_coarse_total_shear_plus_max": float(np.max(abs(np.asarray(c["shear_plus"]["tau_total_face_plus"])
                                                                            - f["shear_plus"]["tau_total_face_plus"])))}
    numerical = bool(agreement) and all(v <= gate[k] for k, v in agreement.items())
    approved = numerical and all(all(summaries[f"smooth_{g}"]["measured_comparison"]["gates"].values()) for g in stations)
    status = "PASS_SMOOTH_ZPG_SCREEN_ONLY" if approved else "FAIL_RETAINED_SMOOTH_ZPG_SCREEN"
    write(out / "smooth_result.json", {"status": status, "kinematic_viscosity_m2_per_s": nu,
          "protocol_sha256": digest(plan_file), "implementation_sha256": digest(Path(__file__)),
          "nonlinear_solver": solve.__name__, "verified_input_sha256": checked_inputs,
          "blasius_at_measurement": {"delta99_m": float(blasius_delta), "u_tau_m_per_s": float(blasius_friction)},
          "runs": summaries, "grid_agreement": agreement, "grid_agreement_pass": numerical,
          "D_E1_release": "WAIT_SOURCE_RIBLET_HISTORY" if approved else "BLOCKED_BY_SMOOTH_WALL",
          "formal_rank": "UNSCORED"})
    print(status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--banded-newton", action="store_true")
    args = parser.parse_args()
    main(args.out, banded_newton if args.banded_newton else root)
