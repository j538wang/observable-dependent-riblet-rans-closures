"""Retained-SA response library, targeted numerical budget and KIT scale replay."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

from audit_cf_joint_pair_predns_v1 import (
    DESIGN, GEO, KIT, NU, ROOT, SA_CONTRACT, VortexMode, digest, evaluate,
    fv_arm, origins, read, rms, sample, seed_profile, write,
)


RESULTS = ROOT / "results"
PAIR = RESULTS / "cf_joint_pair_predns_v1/pair.json"
NEAR = np.linspace(5.0, 30.0, 2001)
OUTER = np.arange(100.0, 151.0)


def bands(arm, base):
    profile = sample(arm, NEAR, "velocity") - sample(base, NEAR, "velocity")
    distant = sample(arm, OUTER, "velocity") - sample(base, OUTER, "velocity")
    sn = np.trapz(profile, NEAR) / 25
    so = np.mean(distant)
    emin = np.sqrt(np.trapz((profile-sn)**2, NEAR) / 25)
    return {"E_min": float(emin), "g": float(abs(so-sn)), "S_n": float(sn), "S_o": float(so)}


def shape_fluctuation(arm):
    u = np.asarray(arm["U_plus"])
    return u - u[0]


def wall_trace(pair, solve, drive, cv1):
    result = {}
    for case in pair["geometries"]:
        origin = case["origin"]
        slip = origin["l_U_plus"]
        cp = origin["pressure_offset_plus"]
        rows = {}
        for n in (80, 160, 320, 640):
            arm = evaluate(solve, n, slip, origin["l_T_plus"], cp)
            faces = np.asarray(arm["y_faces_plus"])
            y = (faces[1:] + faces[:-1]) / 2
            u = np.asarray(arm["U_plus"])
            trace = arm["wall_nuTilda_plus"]
            wall_nut = trace**4 / (trace**3 + cv1**3)
            wall = arm["wall_u_plus"]
            u_trace, interior_gradient = np.polynomial.polynomial.polyfit(y[:4], u[:4], 3)[:2]
            fv_gradient = (u[0] - wall) / y[0]
            expected_gradient = drive / (1 + wall_nut)
            assert abs(fv_gradient - drive) < 1e-11
            rows[str(n)] = {"FV_gradient": float(fv_gradient),
                            "constitutive_eddy_viscosity": float(wall_nut),
                            "interior_gradient": float(interior_gradient),
                            "expected_interior_gradient": float(expected_gradient),
                            "effective_Robin_residual": float(u_trace - slip * (1 + wall_nut) * interior_gradient - cp)}
        result[case["name"]] = rows
    return result


def derivatives(pair, solve):
    older = read(RESULTS / "cf_sa_small_origin_wall_20261202_v3/result.json")
    core = read(RESULTS / "cf_physical_routes_screen_v4/core_320.json")
    records = {n: entry["offset_profiles"] for n, entry in older["grids"].items()}
    records["320"] = {str(float(k)): v for k, v in core["cases"].items() if k not in ("D", "E1")}
    output = {}
    for n, table in records.items():
        lookup = {float(key): val for key, val in table.items()}
        slopes = [(sample(lookup[0.], np.array([5., 30.]), "velocity") -
                   sample(lookup[step], np.array([5., 30.]), "velocity")) / step
                  for step in (.0125, .025)]
        e = 2*slopes[0]-slopes[1]
        centre = pair["geometries"][1]["origin"]
        rows = []
        for step in (.00625, .0125):
            sides = [evaluate(solve, int(n), centre["l_U_plus"], centre["l_T_plus"]+sgn*step,
                              centre["pressure_offset_plus"]) for sgn in (-1, 1)]
            change = np.diff(sample(sides[1], np.array([5., 30.]), "velocity") -
                             sample(sides[0], np.array([5., 30.]), "velocity"))[0]
            rows.append(float(-change / (2*step)))
        output[n] = {"zero_right_slope": float(e[1]-e[0]), "interior_origin": centre["l_T_plus"],
                     "centred_interior_slopes_two_steps": rows}
    return output


def plot_and_holdouts(output):
    coeff = read(RESULTS / "cf_small_origin_joint_tolerance_20261202_v1/result.json")["grids"]["160"]
    prior = read(RESULTS / "cf_sa_small_origin_wall_20261202_v3/result.json")["grids"]["160"]["offset_profiles"]
    scale = np.linspace(0, .55, 2201)
    curve = np.hypot(coeff["Kn"], np.maximum(coeff["Kg"]-scale, 0))
    fig, ax = plt.subplots(figsize=(5.7, 2.9), layout="constrained")
    ax.plot(scale, curve, "-", lw=2, c="#162f55", label="First-order boundary")
    results = {}
    for offset, style in zip((.05,.1,.25,.5), (":","--","-.",":")):
        p = bands(prior[str(offset)], prior["0"])
        actual = np.hypot(p["E_min"]/offset, np.maximum(p["g"]/offset-scale, 0))
        results[str(offset)] = {**p, "max_relative_boundary_error": float(np.max(abs(actual-curve)/actual))}
        ax.plot(scale, actual, ls=style, lw=1.2, label=rf"$\ell_T^+={offset:g}$")
    ax.set(xlabel=r"Scaled outer tolerance, $\gamma=\epsilon_o/\ell_T^+$",
           ylabel=r"Critical near-wall RMS / $\ell_T^+$", ylim=(.246,.421))
    ax.legend(frameon=False, ncol=2, fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(output/"scaled_boundary.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return results


def plot_pair(pair, output):
    explicit = read(RESULTS/"cf_joint_pair_qualification_v2/explicit.json")["SA_propagation"]["80"]["signed_shear"]
    fig, (geom, profiles) = plt.subplots(1,2,figsize=(7.1,2.9),layout="constrained",
                                            gridspec_kw={"width_ratios":[1,1.32]})
    for data,label,c in zip(pair["geometries"],("A: 90° triangle","B: 30° trapezoid"),
                            ("#154a78","#a34a1c")):
        xy=np.asarray(data["vertices_plus"])
        geom.plot(xy[:,0]-data["pitch_plus"]/2,xy[:,1],"-o",ms=2.4,c=c,label=label)
    geom.set(aspect="equal",xlabel=r"Span, $z^+$",ylabel=r"Height from crest, $y^+$",
             ylim=(-7.2,2.8),title="(a) Geometry")
    geom.legend(loc="upper center",frameon=False,fontsize=8)
    for n,variant in pair["predictions"].items():
        label = "D, frozen nominal" if n=="160" else "D, 80-cell check"
        profiles.plot(pair["near_y"],variant["signed_A_minus_B"]["D"]["shear"],
                      c="#154a78",ls="-" if n=="160" else "--",label=label)
    profiles.plot(pair["near_y"],explicit,"-.",c="#a34a1c",label="Auxiliary Stokes")
    profiles.axhline(0,ls=":",c="#555555",label=r"E1$^\ast$")
    profiles.set(xlabel=r"$y^+$",ylabel=r"$T_{R,A}^+-T_{R,B}^+$",title="(b) Signed shear contrast")
    profiles.legend(frameon=False,fontsize=8)
    profiles.grid(alpha=.2)
    fig.savefig(output/"geometry_and_shear.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def kit_scale():
    kit = RESULTS/"cf_joint_pair_qualification_v2"
    old = read(kit/"kit_protected_profiles.json")
    source = KIT/"internal_derived_profiles.npz"
    assert digest(source) == read(KIT/"dns_result.json")["internal_derived_profiles_sha256"]
    geom = "tri_60_straight_lg10"
    height = read(DESIGN)["geometry"][geom]["crest_to_midplane_height"]/NU
    assert abs(height + read(GEO)["cases"][geom]["crest"]/NU - 400) < 1e-7
    parent = read(RESULTS/"cf_joint_pair_predns_v1/kit.json")["B_triangle_scan"]
    revised = {}
    with np.load(source, allow_pickle=False) as d:
        y_s, t_s = d["smooth_z"]/NU, -d["smooth_uw"]
        for mesh, state in old.items():
            y = np.asarray(state["y_plus"])
            ell = parent[mesh]["oracle_origin_plus"]
            new_ratio, old_ratio = (height+ell)/400, (height+ell)/height
            correction = new_ratio*np.interp((y+ell)*np.sqrt(new_ratio), y_s, t_s) - \
                         old_ratio*np.interp((y+ell)*np.sqrt(old_ratio), y_s, t_s)
            terms = np.asarray(state["wall_base_VO"])
            updated = terms.copy()
            updated[1] -= correction
            updated[2] += correction
            assert np.max(abs(terms.sum(axis=0)-updated.sum(axis=0))) < 1e-15
            bands_out = {}
            for key, mask in {"5-15":y<=15, "20-30":y>=20}.items():
                old_region, new_region = terms[:,mask], updated[:,mask]
                gram = new_region@new_region.T/mask.sum()
                bands_out[key] = {"old_rms": [rms(x) for x in old_region],
                                  "corrected_rms": [rms(x) for x in new_region],
                                  "total_rms": rms(new_region.sum(axis=0)),
                                  "cross_products": gram.tolist()}
            revised[mesh] = {"Hc_plus_nominal":height, "origin_plus_nominal":ell,
                             "stress_multiplier_nominal":new_ratio, "superseded_ratio":old_ratio,
                             "u_eff_over_u_nominal":np.sqrt(new_ratio),
                             "Re_eff":(height+ell)*np.sqrt(new_ratio), "bands":bands_out}
    return revised


def full_pair(pair, solve, output):
    y = np.asarray(pair["near_y"])
    arms = pair["predictions"]["160"]["arms"]
    geoms = pair["geometries"]
    params = [g["origin"] for g in geoms]

    def evaluate_params(n, options):
        return [evaluate(solve, n, o["l_U_plus"], o["l_T_plus"], o["pressure_offset_plus"]) for o in options]

    def contrast(items):
        return np.subtract(*(sample(x, y, "shear") for x in items))

    p = contrast([a["D"] for a in arms])
    assert rms(p-pair["predictions"]["160"]["signed_A_minus_B"]["D"]["shear"]) < 1e-13
    nominal320 = evaluate_params(320, params)
    p320 = contrast(nominal320)
    propagation = None
    for intervals in (320, 240):
        hi = [output / f"cell_{g['name']}_{intervals}.json" for g in geoms]
        if not all(path.is_file() for path in hi):
            continue
        new_origins = [origins(read(path), g["pitch_plus"], .0025, VortexMode()) for g, path in zip(geoms, hi)]
        delta160 = rms(contrast(evaluate_params(160, new_origins)) - p)
        delta320 = rms(contrast(evaluate_params(320, new_origins)) - p320)
        propagation = {"cell_intervals": intervals, "origins": new_origins,
                       "contrast_delta_160": delta160, "contrast_delta_320": delta320}
        break
    distance = rms(p320-p)
    def cubic(arm):
        f = np.asarray(arm["y_faces_plus"])
        x = (f[:-1]+f[1:])/2
        stress = np.asarray(arm["nu_t_plus"])*np.gradient(arm["U_plus"],x,edge_order=2)
        return PchipInterpolator(x,stress)(y)
    interp = rms(np.subtract(*(cubic(a["D"]) for a in arms))-p)
    old_cell = max(r["difference_from_production_rms"] for r in pair["cell_propagation"].values())
    old_grid = pair["signed_grid_drift_rms"]
    budget = max(old_grid,distance)+max(old_cell,propagation["contrast_delta_320"] if propagation else 0)+interp
    errors = []
    for a,o in zip(arms,params):
        ell = o["l_T_plus"]
        translated = sample(evaluate(solve,160,0.,0.,0.,height_plus=400+ell),y+ell,"shear")
        errors.append(sample(a["D"],y,"shear")-translated)
    each = [rms(v) for v in errors]
    product = float(np.mean(errors[0]*errors[1]))
    common = [{**o,"l_T_plus":.75} for o in params]
    equal = evaluate_params(160,common)
    smooth = pair["predictions"]["160"]["smooth"]
    metrics = [bands(a,smooth) for a in equal]
    expected = bands(evaluate(solve,160,0.,.75,0.),smooth)
    shape_delta = float(np.max(abs(shape_fluctuation(equal[0])-shape_fluctuation(equal[1]))))
    return {"VO_SA":{"individual_rms":each,"inner_product":product,"cosine":product/np.prod(each),
                      "difference_rms":rms(errors[0]-errors[1])},
            "equal_origin_counterfactual":{"lT_plus":.75,"metrics":metrics,"library_metrics":expected,
                                           "max_centred_velocity_delta":shape_delta},
            "budget":{"nominal_SA_160_to_320":distance,"coefficient_refinement":propagation,
                      "nominal_160_interpolation":interp,"conservative_sensitivity_sum":budget,
                      "budget":.001,"status":("FAIL_RETAINED_D_BUDGET" if budget>.001 else
                                                "INCOMPLETE_CELL_REFINEMENT" if propagation is None or propagation["cell_intervals"] < 320 else
                                                "WITHIN_OPERATIONAL_BUDGET_NOT_CONTINUUM_BOUND")}}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model-only", action="store_true")
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    pair=read(PAIR)
    spec=read(SA_CONTRACT)
    channel=spec["channel"]
    seed=seed_profile(channel)
    sa=read(ROOT/channel["SA_coefficients_source"])["sa_coefficients"]
    def solve(n,b,o,cp,**settings):
        return fv_arm({**channel,**settings},spec["caps_and_numerical_gates"],n,b,o,cp,seed,sa)
    baseline=evaluate(solve,160,0.,0.,0.)
    offsets=sorted(set([0.,.05,.10,.25,.50,.75,1.,1.4]+[g["origin"]["l_T_plus"] for g in pair["geometries"]]))
    library={str(ell): bands(evaluate(solve,160,0.,ell,0.),baseline) for ell in offsets}
    pair_rows=full_pair(pair,solve,args.output)
    size=read(RESULTS/"cf_scalar_spatial_size_20261202_v1/texture.json")["periods"]["15"]["grids"]["160"]
    g=size["metrics"]
    mu_n,mu_o,emin=g["best_mean_shift"],g["outer_shift"],g["optimal_l2_rms"]
    rn=np.sqrt(.55**2-emin**2)
    interval=[size["E1"]["l_u_plus"]+max(mu_n-rn,mu_o-.02),
              size["E1"]["l_u_plus"]+min(mu_n+rn,mu_o+.02)]
    transfers=[]
    for arm, geo in zip(pair["predictions"]["160"]["arms"],pair["geometries"]):
        true=bands(arm["D"],arm["E1"])
        lib=library[str(geo["origin"]["l_T_plus"])]
        transfers.append({"geometry":geo["name"],"full":true,"library":lib,
                          "error_E_min":abs(true["E_min"]-lib["E_min"]),"error_g":abs(true["g"]-lib["g"])})
    d={"pair_sha256":digest(PAIR),"models":pair_rows,"library":library,"library_transfer":transfers,
       "D0_wall_trace":wall_trace(pair,solve,channel["driving_force_plus"]*channel["height_plus"],sa["Cv1"]),
       "shear_slopes":derivatives(pair,solve),"normalised_holdouts_160":plot_and_holdouts(args.output),
       "feasible_example_160":{"pitch":15,"epsilon_o":.02,"epsilon_n":.55,"nonnegative_slip_interval":interval}}
    if not args.model_only:
        d["KIT_corrected_nominal_scale"]=kit_scale()
    plot_pair(pair,args.output)
    write(args.output/"audit.json",d)


if __name__ == "__main__":
    main()
