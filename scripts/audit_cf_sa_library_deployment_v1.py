"""Replay finite-node SA library deployment and the KIT velocity comparison."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from audit_cf_sa_response_library_v1 import (
    DESIGN, GEO, KIT, NU, PAIR, RESULTS, ROOT, SA_CONTRACT, bands, digest,
    evaluate, fv_arm, read, rms, sample, seed_profile, write,
)
from audit_cf_joint_pair_predns_v1 import NATIVE, mean_profile


CONTRACT = ROOT / "inputs/cf_sa_library_holdout_20261207_v1.json"
NEAR = np.linspace(5, 30, 2001)
OUTER = np.arange(100., 151.)


def response(d, e):
    values = bands(d, e)
    return np.array([values[key] for key in ("E_min", "S_n", "S_o")])


def optimal(reference, outer_tolerance):
    _, near, outer = reference
    lo, hi = max(0., outer - outer_tolerance), outer + outer_tolerance
    if lo > hi:
        raise ValueError("No nonnegative slip meets the outer tolerance")
    return float(np.clip(near, lo, hi))


def allowed(reference, outer_tolerance, near_tolerance, slope=1.):
    error, near, outer = reference
    if near_tolerance < error:
        return None
    radius = np.sqrt(near_tolerance**2 - error**2)
    lo = max(0., outer - outer_tolerance, near - radius)
    hi = min(outer + outer_tolerance, near + radius)
    return None if lo > hi else [lo / slope, hi / slope]


def conservative_interval(err, near, outer, eo, en, bounds):
    upper = err + bounds["E_min"]
    m = bounds["each_signed_mean"]
    if en < upper or eo < m:
        return None
    radius = np.sqrt(en**2 - upper**2) - m
    lo = max(0., near - radius, outer - eo + m)
    hi = min(near + radius, outer + eo - m)
    return [lo, hi] if lo <= hi else None


def audit_library(cfg, pair, solve):
    n = 160
    smooth = evaluate(solve, n, 0., 0., 0.)
    nodes = cfg["training_origins_plus"]
    training = np.array([response(evaluate(solve, n, 0., ell, 0.), smooth) for ell in nodes])
    predict = PchipInterpolator(nodes, training, extrapolate=False)
    size = read(RESULTS / "cf_scalar_spatial_size_20261202_v1/texture.json")["periods"]
    fields = [(f"T75 s+={pitch:g}", size[f"{pitch:g}"]["grids"]["160"]) for pitch in cfg["heldout_triangle_pitches_plus"]]
    for i in cfg["heldout_common_period_arms"]:
        fields.append((pair["geometries"][i]["name"], pair["predictions"]["160"]["arms"][i]))
    heldout = {}
    eo = cfg["outer_tolerance"]
    for label, state in fields:
        d, e = state["D"], state["E1"]
        origin = d["l_t_plus"]
        assert origin not in nodes
        constant = d["l_u_plus"] + d["pressure_offset_plus"] - e["pressure_offset_plus"]
        forecast = predict(origin) + [0., constant, constant]
        reference = response(d, e) + [0., e["l_u_plus"], e["l_u_plus"]]
        assert np.all(np.isfinite(forecast))
        failures = {}
        for en in cfg["near_tolerances"]:
            exact = allowed(reference, eo, en)
            nominal = allowed(forecast, eo, en)
            buffered = conservative_interval(*forecast, eo, en, cfg["illustrative_margins"])
            choice = float(np.mean(nominal)) if nominal is not None else None
            realised = None if choice is None else [abs(reference[2] - choice),
                                                      float(np.hypot(reference[0], reference[1] - choice))]
            robust_choice = float(np.mean(buffered)) if buffered is not None else None
            robust_score = None if robust_choice is None else [abs(reference[2] - robust_choice),
                                                                float(np.hypot(reference[0], reference[1] - robust_choice))]
            failures[str(en)] = {"reference_interval": exact, "predicted_interval": nominal,
                "buffered_interval": buffered, "midpoint": choice, "midpoint_realised_outer_near": realised,
                "buffered_midpoint": robust_choice, "buffered_realised_outer_near": robust_score}
        heldout[label] = {"origin": origin, "prediction_Emin_bnear_bouter": forecast.tolist(),
            "reference_Emin_bnear_bouter": reference.tolist(), "absolute_Emin_error": abs(forecast[0]-reference[0]),
            "absolute_g_error": abs(abs(forecast[2]-forecast[1])-abs(reference[2]-reference[1])),
            "absolute_bopt_error": abs(optimal(forecast, eo)-optimal(reference, eo)),
            "tolerance_tests": failures}

    explicit = read(RESULTS / "cf_joint_pair_qualification_v2/explicit.json")["SA_propagation"]["80"]["origins"]
    cases = {}
    for entry, alternative in zip(pair["geometries"], explicit):
        mean_origin = entry["origin"]["l_U_plus"]
        offsets = [entry["origin"]["l_T_plus"], alternative["l_T_plus"]]
        forecasts = [predict(ell) + [0, mean_origin, mean_origin] for ell in offsets]
        reference = [response(evaluate(solve, n, 0., ell, 0.), smooth) + [0, mean_origin, mean_origin]
                     for ell in offsets]
        checks = {}
        for en in cfg["candidate_near_tolerances"]:
            intervals = [allowed(r, eo, en) for r in forecasts]
            lo = max(i[0] for i in intervals) if all(i is not None for i in intervals) else None
            hi = min(i[1] for i in intervals) if lo is not None else None
            verified = [allowed(r, eo, en) for r in reference]
            lo_v = max(i[0] for i in verified) if all(i is not None for i in verified) else None
            hi_v = min(i[1] for i in verified) if lo_v is not None else None
            checks[str(en)] = {"pointwise_intervals": intervals, "common_interval": [lo, hi] if lo is not None and lo<=hi else None,
                               "direct_pointwise_intervals": verified,
                               "direct_common_interval": [lo_v,hi_v] if lo_v is not None and lo_v<=hi_v else None}
        cases[entry["name"]] = {"origins": offsets, "tests": checks}

    en = cfg["critical_near_tolerance"]
    coef = read(RESULTS / "cf_small_origin_joint_tolerance_20261202_v1/result.json")["grids"]["160"]
    kn, kg = coef["Kn"], coef["Kg"]
    magnitude = kn**2 + kg**2
    asymptotic = en/kn if kg*en/kn <= eo else (kg*eo + np.sqrt(magnitude*en**2-kn**2*eo**2))/magnitude

    def required(values):
        return np.hypot(values[0], max(abs(values[2]-values[1])-eo, 0.))

    finite = brentq(lambda ell: required(predict(ell))-en, 0, 2)
    direct = brentq(lambda ell: required(response(evaluate(solve, n, 0., ell, 0.), smooth))-en, .4, .6)
    x = [0., *map(float, size)]
    y = [0., *(size[k]["grids"]["160"]["D"]["l_t_plus"] for k in size)]
    assert np.all(np.diff(y)>0)
    mapping = PchipInterpolator(x, y, extrapolate=False)
    crits = {key: {"origin": value, "inferred_pitch": brentq(lambda pitch: mapping(pitch)-value, x[0], x[-1])}
             for key,value in (("asymptotic",asymptotic),("library",finite),("direct_SA",direct))}
    mean_input = PchipInterpolator(x, [0., *(size[k]["grids"]["160"]["D"]["l_u_plus"] for k in size)])
    for report in crits.values():
        mean_origin = float(mean_input(report["inferred_pitch"]))
        _, mean_near, mean_outer = predict(report["origin"])
        unconstrained = np.clip(mean_near, mean_outer-eo, mean_outer+eo)
        report["estimated_optimal_nonnegative_slip"] = float(mean_origin+unconstrained)
        assert report["estimated_optimal_nonnegative_slip"]>0
    return {"training_Emin_mn_mo": training.tolist(), "training_origins": nodes,
            "holdouts": heldout, "candidate_sets": cases, "critical": crits}


def kit_velocity(cfg):
    data = KIT / "internal_derived_profiles.npz"
    if digest(data) != read(KIT / "dns_result.json")["internal_derived_profiles_sha256"]:
        raise ValueError("KIT source hash mismatch")
    native = read(NATIVE)
    assert native["original_D_joint_accuracy"] == "FAIL_MODEL_DNS_0P2_RETAINED"
    design, meshes = read(DESIGN)["geometry"], read(GEO)["cases"]
    output = {}
    eo = cfg["outer_tolerance"]
    with np.load(data, allow_pickle=False) as fields:
        for role, name in (("tri_60_straight_lg10", "triangular"), ("tra_30_straight_lg10", "trapezoidal")):
            geom = design[role]
            crest = meshes[role]["crest"]
            # G=1 and u_tau,0=1 in the source-native normalization.
            slope = geom["crest_to_midplane_height"]
            z = (fields[name+"_z"]-crest)/NU
            y = np.r_[NEAR, OUTER]
            reference = np.interp(y, z, fields[name+"_U"])
            assert min(y)>=min(z) and max(y)<=max(z)
            output[name] = {}
            for n in cfg["KIT"]["grids"]:
                profiles, slips = {}, {}
                for label, arm in (("D", "D_dual_origin"), ("E1", "E1_pressure_aware_net")):
                    row = native["results"][role]["arms"][arm][f"grid_{n}"]
                    raw = mean_profile(ROOT/row["case"], n, slope, crest, row["iteration"])
                    assert all(raw[k+"_sha256"]==row["profile"]["field_hashes"][k] for k in ("U","nut"))
                    z_model = (raw["z"]-crest)/NU
                    assert min(y)>=min(z_model) and max(y)<=max(z_model)
                    profiles[label] = np.interp(y, z_model, raw["U"])
                    slips[label] = (geom["lU"]-(geom["lT"] if label=="E1" else 0.))/NU

                def moments(a):
                    v = a[:len(NEAR)]
                    near = np.trapz(v, NEAR)/25
                    return np.array([np.sqrt(np.trapz((v-near)**2, NEAR)/25), near, a[len(NEAR):].mean()])

                dns = moments(reference-profiles["E1"])
                model = moments(profiles["D"]-profiles["E1"])
                actual = moments(reference-profiles["D"])
                base_slip = slips["E1"]
                dns_opt = optimal(dns+[0.,base_slip*slope,base_slip*slope], eo)/slope
                d_match = base_slip+model[2]/slope
                target_slip = {"geometry_net": base_slip, "D_outer_matched": d_match, "DNS_optimal": dns_opt}
                scores = {}
                for label,b in target_slip.items():
                    d = dns[1:]-(b-base_slip)*slope
                    scores[label] = {"slip": b, "near_RMS": float(np.hypot(dns[0],d[0])), "outer_signed_DNS_minus_model": float(d[1])}
                scores["D"] = {"slip": slips["D"], "near_RMS": float(np.hypot(actual[0],actual[1])),
                               "outer_signed_DNS_minus_model": float(actual[2])}
                assert abs(dns[0]-model[0]) <= actual[0]+1e-14
                output[name][str(n)] = {"scores":scores, "DNS_E_min":dns[0], "DNS_g":abs(dns[2]-dns[1]),
                    "DNS_optimum_feasible":bool(dns_opt>=0), "D_E_min":model[0],
                    "triangle_inequality_LHS":abs(dns[0]-model[0]), "triangle_inequality_RHS":actual[0]}
    return output


def budget(pair, solve):
    prior = read(RESULTS / "cf_joint_pair_theory_review_20261207_v1/audit.json")["models"]["budget"]
    y = np.asarray(pair["near_y"])
    nominal = [g["origin"] for g in pair["geometries"]]

    def contrast(n, origins):
        arms = [evaluate(solve, n, o["l_U_plus"], o["l_T_plus"], o["pressure_offset_plus"]) for o in origins]
        return np.subtract(*(sample(a, y, "shear") for a in arms))

    p160, p320, p640 = [contrast(n, nominal) for n in (160,320,640)]
    p640_cell = contrast(640, prior["coefficient_refinement"]["origins"])
    leg = [rms(p320-p160), rms(p640-p320), rms(p640_cell-p640)]
    return {"D640_minus_160":rms(p640-p160), "D640_minus_320":leg[1],
            "D640_240coef_minus_D640_nominal":leg[-1], "finite_path_sum":sum(leg),
            "finite_path_endpoint_change":rms(p640_cell-p160),
            "envelope_grid":pair["signed_grid_drift_rms"],
            "envelope_cell_and_height":max(v["difference_from_production_rms"] for v in pair["cell_propagation"].values()),
            "interpolation_sensitivity":prior["nominal_160_interpolation"],
            "retained_operational_sensitivity":prior["conservative_sensitivity_sum"]}


def kit_shear_s14():
    corrected = read(RESULTS / "cf_joint_pair_theory_review_20261207_v1/audit.json")["KIT_corrected_nominal_scale"]
    historical = read(RESULTS / "cf_joint_pair_predns_v1/kit.json")["B_triangle_scan"]
    output = {}
    for n, row in corrected.items():
        output[n] = {}
        oracle = historical[n]["oracle_rms"]
        for i, (band, record) in enumerate(row["bands"].items()):
            assert abs(record["total_rms"]-oracle["complete_shifted_SA"][i])<1e-12
            output[n][band] = {"same_drive_DNS_transfer_corrected":record["corrected_rms"][2],
                               "coordinate_only_DNS_transfer":oracle["simple_DNS_shift"][i],
                               "translated_smooth_SA":oracle["same_drive_smooth_SA_shift"][i],
                               "full_shifted_SA":record["total_rms"]}
    return output


def figures(output):
    size = read(RESULTS / "cf_scalar_spatial_size_20261202_v1/texture.json")["periods"]
    coeff = read(RESULTS / "cf_small_origin_joint_tolerance_20261202_v1/result.json")["grids"]["160"]
    old = read(RESULTS / "cf_joint_pair_theory_review_20261207_v1/audit.json")["normalised_holdouts_160"]
    fig, (a,b) = plt.subplots(1, 2, figsize=(7.6, 3.1), layout="constrained")
    eo = np.linspace(0,.45,451)
    for k,v in size.items():
        m = v["grids"]["160"]["metrics"]
        a.plot(eo,np.hypot(m["optimal_l2_rms"],np.maximum(abs(m["outer_shift"]-m["best_mean_shift"])-eo,0)),label=rf"$s^+={k}$")
    a.scatter([.02],[.40],marker="x",color="black",zorder=4,label="Infeasible example")
    a.scatter([.02],[.55],marker="o",facecolor="white",edgecolor="black",zorder=4,label="Feasible example")
    a.set(xlabel=r"Outer tolerance $\epsilon_o$",ylabel=r"Critical near-wall RMS $\epsilon_n^{\rm crit}$",title="(a) Finite-pitch feasibility")
    a.legend(frameon=False,ncol=2,fontsize=6.8)
    g = np.linspace(0,.55,551)
    b.plot(g,np.hypot(coeff["Kn"],np.maximum(coeff["Kg"]-g,0)),c="black",lw=1.8,label="Asymptotic")
    for label,v in old.items():
        ell=float(label)
        b.plot(g,np.hypot(v["E_min"]/ell,np.maximum(v["g"]/ell-g,0)),ls="--",label=rf"$\ell_T^+={label}$")
    b.set(xlabel=r"Scaled outer tolerance $\epsilon_o/\ell_T^+$",ylabel=r"Critical RMS / $\ell_T^+$",title="(b) Scaled small-origin limit")
    b.legend(frameon=False,ncol=2,fontsize=7.2)
    for ax in (a,b):
        ax.grid(alpha=.19)
    fig.savefig(output/"dual_tolerance_and_limit.pdf",metadata={"CreationDate":None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model-only",action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cfg, pair, spec = read(CONTRACT), read(PAIR), read(SA_CONTRACT)
    channel = spec["channel"]
    sa = read(ROOT/channel["SA_coefficients_source"])["sa_coefficients"]
    seed = seed_profile(channel)

    def solve(n,b,o,cp):
        return fv_arm(channel,spec["caps_and_numerical_gates"],n,b,o,cp,seed,sa)

    library = audit_library(cfg,pair,solve)
    result = {"contract_sha256":digest(CONTRACT),"library":library,"numerical":budget(pair,solve),
              "KIT_shear_S14_corrected_summary":kit_shear_s14()}
    if not args.model_only:
        result["KIT_velocity"]=kit_velocity(cfg)
    figures(args.output)
    write(args.output/"audit.json",result)
