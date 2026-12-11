"""Screen a bounded Reynolds-number transfer of the two SA error slopes."""

import math
from pathlib import Path
import time

import numpy as np

from audit_cf_small_origin_joint_tolerance_v1 import samples, trap_mean
from run_cf_scalar_spatial_size_v1 import (
    CONTRACT as ORIGINAL, ROOT, checked_inputs, digest, fv_arm, read, save, seed_profile,
)

CONFIG = ROOT / "inputs/cf_reduction_reliability_transfer_20261202_v1.json"
SOURCE = ROOT / "results/cf_sa_small_origin_wall_20261202_v3/result.json"
JOINT = ROOT / "results/cf_small_origin_joint_tolerance_20261202_v1/result.json"
OUT = ROOT / "results/cf_reduction_reliability_transfer_20261202_v1"


def observables(rn, ro, near, eo):
    mn, mo = trap_mean(near, rn), float(np.mean(ro))
    return {"n": math.sqrt(trap_mean(near,(rn-mn)**2)), "g": abs(mo-mn),
            "near_mean": mn, "outer_mean": mo,
            "rms_constrained": constrained(math.sqrt(trap_mean(near,(rn-mn)**2)),abs(mo-mn),eo)}


def constrained(n,g,eo):
    return math.hypot(n,max(g-eo,0))


def best_shift(obs, eps, slip):
    lo=max(-slip, obs["outer_mean"]-eps)
    hi=obs["outer_mean"]+eps
    if hi<lo:
        raise ValueError("Outer admissible interval empty")
    return slip+float(np.clip(obs["near_mean"],lo,hi))


def mean_intervals(actual,near_budget,outer_budget,slip):
    if actual["n"] > near_budget:
        return None
    radius=math.sqrt(max(near_budget**2-actual["n"]**2,0))
    lo=max(-slip,actual["outer_mean"]-outer_budget,actual["near_mean"]-radius)
    hi=min(actual["outer_mean"]+outer_budget,actual["near_mean"]+radius)
    return [slip+lo,slip+hi] if lo<=hi else None


def main():
    spec=read(CONFIG)
    base=read(SOURCE)
    joint=read(JOINT)
    binding,config,sa=checked_inputs(read(ORIGINAL))
    if base["small_origin_status"]!="PASS_BOUNDED_LINEAR_PREDICTION":
        raise ValueError("Original small-origin solution is unqualified")
    if joint["status"]!="PASS_JOINT_LINEAR_PREDICTION_MODEL_ONLY":
        raise ValueError("Previous joint prediction is unqualified")
    start=time.monotonic()
    near=np.linspace(*spec["near_band"],2001)
    outer=np.arange(spec["outer_band"][0],spec["outer_band"][1]+1)
    eo=spec["outer_tolerance"]
    b=spec["fixed_slip_plus"]
    h,h2=spec["fit_offsets"]
    c=config["channel"]
    gates=config["caps_and_numerical_gates"]
    seed=seed_profile(c)
    r={"status":"FAIL_RETAINED","source_hashes":{p.relative_to(ROOT).as_posix():digest(p)
         for p in (SOURCE,JOINT,CONFIG,Path(__file__))},"Re_tau":{},"heldout_400_tolerance_scan":{}}
    try:
        for re in spec["branches_Re_tau"]:
            branch=r["Re_tau"][str(re)]={}
            channel={**c,"height_plus":float(re),"driving_force_plus":1/re}
            starter=[seed[0]*re/400,seed[1]*re/400]
            for n in spec["grids"]:
                grid=branch[str(n)]={"fit":{},"test":{},"profiles":{}}
                profiles=grid["profiles"]
                for d in [0,h,h2,*spec["test_offsets"]]:
                    if time.monotonic()-start>spec["total_seconds"]:
                        raise TimeoutError("Shared Reynolds-number budget reached")
                    arm=(base["grids"][str(n)]["offset_profiles"][str(d)] if re==400 else
                         fv_arm(channel,gates,n,b,d,0.,starter,sa))
                    profiles[str(d)]=arm
                    if not arm["qualified"]:
                        raise ValueError(f"Branch qualification failed at Re_tau={re}, n={n}, offset={d}")
                differences={}
                for d in [h,h2,*spec["test_offsets"]]:
                    differences[d]=tuple(samples(profiles[str(d)],y)-samples(profiles["0"],y) for y in (near,outer))
                sensitivity=tuple(2*u/h-v/h2 for u,v in zip(differences[h],differences[h2]))
                obs=observables(*sensitivity,near,eo)
                grid["fit"]={key:obs[key] for key in ("n","g","near_mean","outer_mean")}
                given=joint["grids"][str(n)]
                if re==400 and not (abs(obs["n"]-given["Kn"])<1e-12 and abs(obs["g"]-given["Kg"])<1e-12):
                    raise ValueError("Reference sensitivities did not replay")
                for d in spec["test_offsets"]:
                    exact=observables(*differences[d],near,eo)
                    predicted=observables(*(v*d for v in sensitivity),near,eo)
                    transfer={"n":given["Kn"]*d,"g":given["Kg"]*d}
                    transfer["rms_constrained"]=constrained(transfer["n"],transfer["g"],eo)
                    errors={name:{k:abs(value[k]-exact[k])/exact[k] for k in transfer}
                            for name,value in (("local",predicted),("reference_400",transfer))}
                    result={"exact":exact,"local":predicted,"fixed_400":transfer,"relative_errors":errors,
                            "exact_optimum":best_shift(exact,eo,b),"local_optimum":best_shift(predicted,eo,b),
                            "allowed_slips":{str(e):mean_intervals(exact,e,eo,b) for e in spec["comparison_budgets"]}}
                    grid["test"][str(d)]=result
                grid["max_errors"]={k:max(e for item in grid["test"].values() for e in item["relative_errors"][k].values())
                                    for k in ("local","reference_400")}
            fine,coarse=branch["160"],branch["80"]
            drift={a:abs(fine["fit"][a]-coarse["fit"][a])/fine["fit"][a] for a in ("n","g")}
            branch["relative_grid_drift"]=drift
            for tag in ("local","reference_400"):
                passed=max(v["max_errors"][tag] for v in (fine,coarse))<=spec["relative_transfer_limit"]
                branch[tag+"_status"]=("PASS" if passed and max(drift.values())<=spec["slope_grid_relative_limit"]
                                       else "FAIL_RETAINED_TRANSFER_SCREEN")
        for n in spec["grids"]:
            test=r["Re_tau"]["400"][str(n)]["test"]
            dn=max(abs(v["exact"]["n"]-v["local"]["n"]) for v in test.values())
            dg=max(abs(v["exact"]["g"]-v["local"]["g"]) for v in test.values())
            row=r["heldout_400_tolerance_scan"][str(n)]={"observed_max_component_errors":[dn,dg],
                                                        "conditional_radius":math.hypot(dn,dg),"offsets":{}}
            for offset,item in test.items():
                pred=item["local"]["rms_constrained"]
                actual=item["exact"]["rms_constrained"]
                statuses={}
                for eps in spec["comparison_budgets"]:
                    robust = ("feasible" if pred+row["conditional_radius"]<=eps else
                              "infeasible" if pred-row["conditional_radius"]>eps else "uncertain")
                    statuses[str(eps)]={"exact":bool(item["allowed_slips"][str(eps)]),
                                        "unbuffered_prediction":bool(pred<=eps),"illustrative_margin":robust}
                row["offsets"][offset]={"classifications":statuses,
                                        "classification_disagreement_interval":sorted((actual,pred))}
        if binding!=checked_inputs(read(ORIGINAL))[0]:
            raise ValueError("Original frozen inputs changed")
        r["status"]="COMPLETE_RE_TRANSFER_AND_RELIABILITY_MODEL_ONLY"
    except Exception as exc:
        r["reason"]=f"{type(exc).__name__}: {exc}"
    r["seconds"]=time.monotonic()-start
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/"result.json",r)
    print(r["status"],r.get("reason",""))
    return int(r["status"].startswith("FAIL"))


if __name__=="__main__":
    raise SystemExit(main())
