"""Standalone response-library query (Python, NumPy, SciPy and the CSV)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


def load_library(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len({(r["Re_tau"],r["N_cells"]) for r in rows}) != 1:
        raise ValueError("Use one Reynolds number and mesh per library")
    nodes = [float(r["lambda_T_plus"]) for r in rows]
    values = [[float(r[k]) for k in ("E_min","m_near","m_outer","E_tau")] for r in rows]
    return PchipInterpolator(nodes,values,extrapolate=False)


def interval(e, bn, bo, epsilon_o, epsilon_n, box, margin_n, margin_o, s_b):
    if e>epsilon_n:
        return None
    rn=(np.sqrt(epsilon_n**2-e**2)+margin_n)/s_b
    ro=(epsilon_o+margin_o)/s_b
    if min(rn,ro)<0:
        return None
    lo=max(box[0],bn-rn,bo-ro)
    hi=min(box[1],bn+rn,bo+ro)
    return [float(lo),float(hi)] if lo<=hi else None


def select(values, origin, slip_origin, delta_pressure, outer, near, box,
           s_b=1., margins=(.0005,.001,.001,.001), shear=None,
           guaranteed_only=False, certified_bounds=False):
    """Screen a query after the caller has checked the closure and flow branch."""
    if not np.isfinite([origin,slip_origin,delta_pressure,outer,near,s_b,*margins]).all():
        raise ValueError("Query inputs and error allowances must be finite")
    if (s_b<=0 or min(outer,near,*margins)<0 or not box[0]<=box[1] or
            box[0]==np.inf or box[1]==-np.inf or (shear is not None and not 0<=shear<np.inf)):
        raise ValueError("Use nonnegative tolerances, ordered slip limits and positive s_b")
    if origin < 0:
        return {"decision":"not_applicable","reason":"negative_turbulence_origin",
                "inner":None,"outer":None,"slip":None}
    e,mn,mo,et = values(origin)
    if not np.isfinite([e,mn,mo,et]).all():
        return {"decision":"undetermined","reason":"outside_library","inner":None,"outer":None,"slip":None}
    de,dn,do,dt=margins
    bn,bo=slip_origin+(np.array([mn,mo])+delta_pressure)/s_b
    a=interval(e+de,bn,bo,outer,near,box,-dn,-do,s_b)
    b=interval(max(0,e-de),bn,bo,outer,near,box,dn,do,s_b)
    shear_status="unused"
    if shear is not None:
        if max(0.,et-dt)>shear:
            shear_status="infeasible"
        elif et+dt<=shear:
            shear_status="feasible"
        else:
            shear_status="undetermined"
    decision="undetermined"
    if b is None or shear_status=="infeasible":
        decision="infeasible"
    elif a is not None and shear_status!="undetermined":
        decision="feasible"
    if guaranteed_only and not certified_bounds:
        decision="undetermined"
    return {"decision":decision,"inner":a,"outer":b,"shear_status":shear_status,
            "assurance":"conditional_on_supplied_bounds" if certified_bounds else "empirical_screen",
            "slip":(a[0]+a[1])/2 if decision=="feasible" else None,
            "predicted_E_tau":float(et)}


if __name__=="__main__":
    cli=argparse.ArgumentParser(
        description=__doc__,
        epilog="Confirm the fixed-drive affine-slip branch before querying. "
               "A positive offset outside the library requests direct evaluation only if the target is well-defined.",
    )
    cli.add_argument("library",type=Path)
    cli.add_argument("--origin",type=float,required=True)
    cli.add_argument("--mean-origin",type=float,required=True)
    cli.add_argument("--delta-pressure",type=float,default=0.)
    cli.add_argument("--slope",type=float,default=1.)
    cli.add_argument("--outer",type=float,required=True)
    cli.add_argument("--near",type=float,required=True)
    cli.add_argument("--slip-min",type=float,default=0.)
    cli.add_argument("--slip-max",type=float,default=np.inf)
    cli.add_argument("--shear",type=float)
    cli.add_argument("--margins",type=float,nargs=4,default=(.0005,.001,.001,.001),
                     metavar=("RMS","NEAR","OUTER","SHEAR"))
    cli.add_argument("--guaranteed-only",action="store_true")
    cli.add_argument("--certified-bounds",action="store_true",
                     help="Caller has independently established validity of the supplied bounds")
    a=cli.parse_args()
    print(json.dumps(select(load_library(a.library),a.origin,a.mean_origin,a.delta_pressure,
                            a.outer,a.near,(a.slip_min,a.slip_max),a.slope,a.margins,a.shear,
                            a.guaranteed_only,a.certified_bounds),indent=2,allow_nan=False))
