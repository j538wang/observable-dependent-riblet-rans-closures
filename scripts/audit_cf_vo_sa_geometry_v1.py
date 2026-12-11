"""Score geometry-anchored VO-SA and admissible E1 slips against retained D."""

import argparse
from pathlib import Path

import numpy as np

from audit_cf_observable_selection_final_v1 import constrained
from audit_cf_sa_library_deployment_v1 import NEAR, OUTER
from audit_cf_sa_response_library_v1 import (
    PAIR, RESULTS, ROOT, SA_CONTRACT, evaluate, fv_arm, read, rms, sample, seed_profile, write,
)
from audit_cf_closure_comparison_v1 import velocity_scores
from audit_cf_submission_synthesis_v1 import kit_plot


def vo_sa_profile(solve, cells, geometry, height, drive, viscosity, combined_y, shear_y):
    """Construct both profiles using geometry and the fixed-drive smooth solve."""
    origin = geometry["origin"]
    lam = origin["l_T_plus"]
    slope = drive*height/viscosity
    crest = slope*origin["l_U_plus"]+origin["pressure_offset_plus"]
    smooth = evaluate(solve, cells, 0., 0., 0., height_plus=height+lam)
    velocity = crest+sample(smooth, combined_y+lam, "velocity")-sample(smooth, lam, "velocity")
    shear = sample(smooth, shear_y+lam, "shear")
    return crest, velocity, shear


def run(output, model_only):
    spec = read(SA_CONTRACT)
    channel = spec["channel"]
    sa = read(ROOT/channel["SA_coefficients_source"])["sa_coefficients"]
    seed = seed_profile(channel)

    def solve(n,b,o,cp,**settings):
        return fv_arm({**channel, **settings},spec["caps_and_numerical_gates"],n,b,o,cp,seed,sa)

    pair = read(PAIR)
    saved = read(RESULTS/"cf_closure_comparison_20261207_v1/closure_comparison.json")
    y = np.r_[NEAR, OUTER]
    ys = np.asarray(pair["near_y"])
    np.testing.assert_array_equal(ys, np.arange(5.,31.))
    h = channel["height_plus"]
    drive = channel["driving_force_plus"]
    viscosity = channel["nu_plus"]
    slope = h*drive/viscosity
    assert slope == 1. and channel["reference_friction_velocity_plus"] == 1.
    tolerances = np.array([.002,.003,.0005])

    def score(outer, near, shear):
        scores = np.array([outer,near,shear])
        return {"scores_outer_near_shear": scores.tolist(),
                "margins": (tolerances-scores).tolist(),
                "meets_all": bool(np.all(scores<=tolerances))}

    grids = {}
    d_score = score(0.,0.,0.)
    for n in (80,160):
        rows = {}
        for geom, arms in zip(pair["geometries"], pair["predictions"][str(n)]["arms"]):
            name = geom["name"]
            crest, vo_u, vo_tau = vo_sa_profile(solve,n,geom,h,drive,viscosity,y,ys)
            d, e = arms["D"], arms["E1"]
            assert d["l_t_plus"] == geom["origin"]["l_T_plus"]
            np.testing.assert_allclose(crest,d["wall_u_plus"],atol=2e-15,rtol=0.)
            d_u, d_tau = sample(d,y,"velocity"), sample(d,ys,"shear")
            res = d_u-vo_u
            a,mn,mo = velocity_scores(res[:len(NEAR)],res[len(NEAR):])
            vo_shear = rms(d_tau-vo_tau)
            previous = saved["VO_SA"][str(n)]["cases"][name]
            np.testing.assert_allclose([a,mn,mo,vo_shear],
                [previous[key] for key in ("shape_RMS","mean_near_at_common_crest_velocity",
                                           "mean_outer_at_common_crest_velocity","shear_RMS")],atol=2e-14,rtol=0.)
            vo_gamma = score(abs(mo),np.hypot(a,mn),vo_shear)
            vo_outer = score(0.,np.hypot(a,mn-mo),vo_shear)

            res_e = d_u-sample(e,y,"velocity")
            a_e,mn_e,mo_e = velocity_scores(res_e[:len(NEAR)],res_e[len(NEAR):])
            b_e = e["l_u_plus"]
            best_near, b = constrained([a_e,mn_e+b_e,mo_e+b_e],tolerances[0],(0.,np.inf))
            assert b is not None
            outer = abs(mo_e-(b-b_e))
            if abs(outer-tolerances[0]) < 1e-14:
                outer = tolerances[0]  # Projection lands exactly on the tolerance boundary.
            e1 = score(outer,best_near,rms(d_tau-sample(e,ys,"shear")))
            assert vo_gamma["meets_all"] and not e1["meets_all"]
            rows[name] = {"geometry_crest_velocity":crest,
                          "D_crest_velocity_check_error":crest-d["wall_u_plus"],
                          "E1":{"optimal_nonnegative_slip":b,**e1},
                          "geometry_anchored_VO_SA":vo_gamma,
                          "outer_matched_VO_SA":{"D_target_outer_shift":mo,**vo_outer},
                          "D_reference":d_score}
        grids[str(n)] = rows
    comparison = saved["analytic"]["soft_ramp_finite_height"]["critical_origin"]
    synthesis_root = RESULTS / "cf_submission_synthesis_20261208_v1"
    synthesis = synthesis_root / "submission_synthesis.json"
    if model_only and (synthesis_root / "submission_synthesis_model.json").is_file():
        synthesis = synthesis_root / "submission_synthesis_model.json"
    previous_synthesis = read(synthesis)
    frozen = previous_synthesis["frozen_smooth_SA"]["PCHIP_nut"]["critical_origin"]
    full = saved["SA_reference_critical_origin"]
    result = {"tolerances_outer_near_shear":tolerances.tolist(),"grids":grids,
              "fraction_of_critical_origin_gap_removed_by_same_base":(comparison-frozen)/(comparison-full),
              "fraction_above_transported_SA_for_same_base":(frozen-full)/full}
    if not model_only:
        kit = read(RESULTS/"cf_closure_comparison_20261207_v1/kit_balanced.json")
        kit_plot(kit,output/"kit_crossings_at_rms.pdf",crossings_at_rms=True)
    write(output/"vo_sa_geometry.json",result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--model-only",action="store_true")
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    run(args.output,args.model_only)
