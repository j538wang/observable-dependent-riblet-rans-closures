"""Replay the submission synthesis from the retained model outputs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator, PPoly, interp1d
from scipy.optimize import brentq

from audit_cf_closure_comparison_v1 import velocity_scores
from audit_cf_sa_library_deployment_v1 import NEAR, OUTER
from audit_cf_sa_response_library_v1 import PAIR, RESULTS, read, write
from select_cf_riblet_slip_v1 import load_library, select


def frozen_smooth_sa(smooth):
    faces = np.array(smooth["y_faces_plus"])
    knots = np.r_[0., (faces[:-1] + faces[1:]) / 2]
    viscosity = np.r_[0., smooth["nu_t_plus"]]
    y = np.r_[NEAR, OUTER]
    h = faces[-1]
    output = {}
    for scheme in ("PCHIP_nut", "linear_nut"):
        fit = (PchipInterpolator(knots, viscosity) if scheme == "PCHIP_nut"
               else interp1d(knots, viscosity, bounds_error=True))
        if scheme == "PCHIP_nut":
            dfit = fit.derivative()
        else:
            slopes = np.diff(viscosity)/np.diff(knots)
            dfit = PPoly(slopes[None, :], knots, extrapolate=False)

        def score(origin):
            if origin is None:
                cuts = np.unique(np.r_[0., y, knots[knots < y[-1]]])
            else:
                shifted = knots - origin
                cuts = np.unique(np.r_[0., y, knots[knots < y[-1]], shifted[(0 < shifted) & (shifted < y[-1])]])
            for order in (5, 9):
                x, w = np.polynomial.legendre.leggauss(order)
                half = np.diff(cuts)/2
                samples = ((cuts[1:]+cuts[:-1])/2)[:, None] + half[:, None]*x
                if origin is None:
                    profile = -dfit(samples)/(1+fit(samples))**2
                else:
                    profile = 1/(1+fit(samples+origin))-1/(1+fit(samples))
                integrated = np.r_[0., np.cumsum(half*(((1-samples/h)*profile)@w))][np.searchsorted(cuts, y)]
                scores = velocity_scores(integrated[:len(NEAR)], integrated[len(NEAR):])
                if order == 5:
                    coarse = scores
            np.testing.assert_allclose(coarse, scores, atol=2e-11, rtol=0.)
            return scores

        k, mn, mo = score(None)

        def residual(origin):
            e, near, outer = score(origin)
            return np.hypot(e, max(0., abs(near-outer)-.02))-.17

        root = brentq(residual, .25, .8, xtol=1e-13)
        output[scheme] = {"K_n": k, "K_g": abs(mn-mo), "critical_origin": root, "root_residual": residual(root)}
    return output


def holdout_summary(original, upper, library):
    near_tol = .63848
    outer_tol = .02
    args = (1.75, 2., 0., outer_tol, near_tol, (0., np.inf))
    direct, forecast = upper["direct"], upper["PCHIP"]

    def errors(values):
        e, mn, mo, _ = values
        gap = abs(mn-mo)
        return gap, np.hypot(e, max(0., gap-outer_tol))

    g_direct, rms_direct = errors(direct)
    g_estimate, rms_estimate = errors(forecast)
    exact = select(lambda _: direct, *args, margins=(0.,)*4)
    raw = select(library, *args, margins=(0.,)*4)
    buffered = select(library, *args)
    assert (exact["decision"],raw["decision"],buffered["decision"]) == ("infeasible","feasible","undetermined")
    assert 2+direct[2]+outer_tol > 0 and 2+forecast[2]+outer_tol > 0
    first = original["prediction_error"]["PCHIP"]
    names = ("E_min", "m_near", "m_outer", "shear", "g")
    old_errors = dict(zip(names, (first[k] for k in ("max_E_min","max_bnear","max_bouter","max_shear","max_g"))))
    upper_errors = dict(zip(names, (*upper["absolute_error"], abs(g_estimate-g_direct))))
    return {"six_state_errors": old_errors, "upper_state_errors": upper_errors,
            "seven_state_max_errors": {k: max(old_errors[k],upper_errors[k]) for k in names},
            "threshold_example": {"lambda": args[0],"mean_origin":args[1],"epsilon_outer":outer_tol,
                                  "epsilon_near":near_tol,"direct_minimum":rms_direct,"PCHIP_minimum":rms_estimate,
                                  "direct":exact,"unbuffered":raw,"buffered":buffered}}


def kit_plot(kit, path, crossings_at_rms=False):
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 4.7), layout="constrained")
    if crossings_at_rms:
        axes[0, 1].sharey(axes[0, 0])
    results = {}
    for col, (name, grids) in enumerate(kit["tolerance_crossings"].items()):
        a, b = axes[:, col]
        shape = {"triangular": "Triangle", "trapezoidal": "Trapezoid"}[name]
        roots = [grids[n][method]["crossover"] if method else grids[n]["crossover"]
                 for method in (None,"PCHIP_velocity_sampling") for n in ("80","160")]
        a.axvspan(min(roots), max(roots), color="0.86", zorder=0)
        eps = np.linspace(0., .28, 401)
        for n, style in (("80", ":"), ("160", "-")):
            row = grids[n]
            for model, aa, bb, color in zip(("D","E1"),row["A_D_E1"],row["B_D_E1"],("#0072b2","#d55e00")):
                a.plot(eps, np.hypot(aa,np.maximum(0.,bb-eps)), style, color=color, label=f"{model}, {n}")
        a.set(title=name.capitalize(), xlabel=r"Outer tolerance $\epsilon_o$", ylabel="Best near-wall RMS")
        if crossings_at_rms:
            a.set_title(f"({chr(ord('a') + col)}) {shape}: velocity ranking")
            a.set_ylabel("Near-wall velocity RMS" if col == 0 else "")
            for n, method, marker in (("80", "Linear", "o"), ("160", "Linear", "s"),
                                      ("80", "PCHIP", "^"), ("160", "PCHIP", "D")):
                row = grids[n] if method == "Linear" else grids[n]["PCHIP_velocity_sampling"]
                root = row["crossover"]
                aa, bb = row["A_D_E1"][0], row["B_D_E1"][0]
                at_cross = np.hypot(aa, max(0, bb-root))
                a.plot(root, at_cross, marker, ms=3.8, color=".15", mfc="none",
                       label=f"{n} {method} crossing")
            a.legend(frameon=False, fontsize=6.3, ncol=2)
        else:
            for i, (root_lin,root_cubic) in enumerate(zip(roots[:2], roots[2:])):
                for root, marker in ((root_lin, "o"), (root_cubic, "D")):
                    a.plot(root, .025+.075*i, marker, ms=3.5, color=".24", mfc="none",
                           transform=a.get_xaxis_transform())
            a.legend(frameon=False, fontsize=7, ncol=2)
        arms = kit["results"][name]["160"]
        delta = np.subtract(*(arms[k+"_momentum"]["weighted_bands"]["integrals"] for k in ("D","E1")))
        x = np.arange(3)
        b.bar(x-.17,delta[:,0],.32,color="#0072b2",label="Model Reynolds stress")
        b.bar(x+.17,delta[:,3],.32,color="#969696",label="Reconstruction residual")
        b.axhline(0,color=".35",lw=.6)
        b.set(xticks=x,xticklabels=["5–30","30–100","100–150"],xlabel=r"Crest band in $y^+$",
              ylabel="D − E1 near-to-outer\nresidual bias")
        if crossings_at_rms:
            b.set_title(f"({chr(ord('c') + col)}) {shape}: bias contributions")
            b.set_ylabel(r"$\Delta B_{\rm signed}$ (wall units)")
        b.legend(frameon=False,fontsize=7,loc="lower right")
        results[name] = {"min": min(roots), "max": max(roots), "crossings": roots}
    fig.savefig(path, metadata={"CreationDate":None})
    plt.close(fig)
    return results


def run(output, model_only=False):
    archived = RESULTS/"cf_closure_comparison_20261207_v1"
    comparison = read(archived/"closure_comparison.json")
    original = read(RESULTS/"cf_observable_selection_final_20261207_v1/decision.json")
    library = load_library(RESULTS/"cf_tolerance_revision_20261207_v1/sa_response_library_160.csv")
    pair = read(PAIR)
    result = {
        "frozen_smooth_SA": frozen_smooth_sa(pair["predictions"]["160"]["smooth"]),
        "holdouts": holdout_summary(original, comparison["upper_interval_holdout"],library),
    }
    if not model_only:
        result["KIT_tested_configuration_ranges"] = kit_plot(read(archived/"kit_balanced.json"),
                                                             output/"kit_configuration_ranges.pdf")
    write(output/"submission_synthesis.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model-only", action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.output, args.model_only)
