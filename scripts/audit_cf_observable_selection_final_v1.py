"""Compare selectors, audit near-boundary decisions and score direct cells."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from audit_cf_sa_library_deployment_v1 import response
from audit_cf_sa_response_library_v1 import PAIR, RESULTS, ROOT, SA_CONTRACT, digest, evaluate, fv_arm, read, rms, sample, seed_profile, write
from run_cf_critical_pitch_bracket_v1 import CONTRACT


def bounds(ref, eo, en, box, errors=(0.,0.), outer=False):
    e,bn,bo = ref[:3]
    de,dm = (np.asarray(errors) if outer else -np.asarray(errors))
    e = max(0.,e-de)
    if en<e:
        return None
    ro,rn = eo+dm,np.sqrt(max(0.,en**2-e**2))+dm
    if min(ro,rn)<0:
        return None
    lo,hi=max(box[0],bo-ro,bn-rn),min(box[1],bo+ro,bn+rn)
    return [lo,hi] if hi>=lo else None


def constrained(ref, eo, box):
    e,bn,bo=ref[:3]
    lo,hi=max(box[0],bo-eo),min(box[1],bo+eo)
    if lo>hi:
        return float("inf"),None
    best=float(np.clip(bn,lo,hi))
    return np.hypot(e,bn-best),best


def components(arm, smooth, y):
    return np.r_[response(arm,smooth),rms(sample(arm,y,"shear")-sample(smooth,y,"shear"))]


def status(inner,outer):
    return "feasible" if inner is not None else ("infeasible" if outer is None else "undetermined")


def compare(cfg, parent, solve):
    y=np.arange(cfg["shear_nodes"][0],cfg["shear_nodes"][1]+1.)
    smooth=evaluate(solve,160,0.,0.,0.)
    nodes=parent["training_origins_plus"]
    values=np.array([components(evaluate(solve,160,0.,o,0.),smooth,y) for o in nodes])
    pchip=PchipInterpolator(nodes,values,extrapolate=False)

    def linear(x):
        if not nodes[0]<=x<=nodes[-1]:
            return np.full(values.shape[1],np.nan)
        return np.array([np.interp(x,nodes,column) for column in values.T])

    h=.0125
    slope=(2*components(evaluate(solve,160,0.,h,0.),smooth,y)-
           .5*components(evaluate(solve,160,0.,2*h,0.),smooth,y))/h
    methods={"small_origin":lambda x:slope*x,"linear":linear,"PCHIP":pchip}
    pair=read(PAIR)
    size=read(RESULTS/"cf_scalar_spatial_size_20261202_v1/texture.json")["periods"]
    cases=[(f"T75 s+={s:g}",size[f"{s:g}"]["grids"]["160"]) for s in parent["heldout_triangle_pitches_plus"]]
    cases.extend((g["name"],a) for g,a in zip(pair["geometries"],pair["predictions"]["160"]["arms"]))
    error=(parent["illustrative_margins"]["E_min"],parent["illustrative_margins"]["each_signed_mean"])
    counters={name:{"max_E_min":0.,"max_g":0.,"max_bnear":0.,"max_bouter":0.,"max_bopt":0.,
                    "max_shear":0.,"original_decision_mismatches":0,"max_original_endpoint_error":0.,
                    "max_original_left_endpoint_error":0.,"max_original_right_endpoint_error":0.,
                    "boundary_mismatches":0,"boundary_cases":0} for name in methods}
    envelopes={"infeasible":0,"feasible":0,"undetermined":0,"contradictions":0}
    holdouts={}
    min_slacks=[float("inf"),float("inf")]
    eo_fixed=parent["outer_tolerance"]
    for name,arms in cases:
        d,e=arms["D"],arms["E1"]
        ell=d["l_t_plus"]
        constant=d["l_u_plus"]+d["pressure_offset_plus"]-e["pressure_offset_plus"]
        ref=components(d,e,y)+[0,e["l_u_plus"],e["l_u_plus"],0]
        forecasts={k:f(ell)+[0,constant,constant,0] for k,f in methods.items()}
        p=forecasts["PCHIP"]
        holdouts[name]={"reference":ref.tolist(),"methods":{k:a.tolist() for k,a in forecasts.items()},"boundary":[]}
        for key,prediction in forecasts.items():
            row=counters[key]
            predicted_opt=constrained(prediction,eo_fixed,(0.,np.inf))[1]
            actual_opt=constrained(ref,eo_fixed,(0.,np.inf))[1]
            measure={"max_E_min":abs(prediction[0]-ref[0]),"max_g":abs(abs(prediction[2]-prediction[1])-abs(ref[2]-ref[1])),
                     "max_bnear":abs(prediction[1]-ref[1]),"max_bouter":abs(prediction[2]-ref[2]),
                     "max_bopt":abs(predicted_opt-actual_opt),"max_shear":abs(prediction[3]-ref[3])}
            for m,value in measure.items():
                row[m]=max(value,row[m])
            for en in parent["near_tolerances"]:
                a,b=bounds(prediction,eo_fixed,en,(0.,np.inf)),bounds(ref,eo_fixed,en,(0.,np.inf))
                row["original_decision_mismatches"]+=(a is None)!=(b is None)
                if a is not None and b is not None:
                    left,right=np.abs(np.subtract(a,b))
                    row["max_original_left_endpoint_error"]=max(row["max_original_left_endpoint_error"],left)
                    row["max_original_right_endpoint_error"]=max(row["max_original_right_endpoint_error"],right)
                    row["max_original_endpoint_error"]=max(row["max_original_endpoint_error"],left,right)
                    if key=="PCHIP":
                        midpoint=np.mean(a)
                        min_slacks[0]=min(min_slacks[0],eo_fixed-abs(midpoint-ref[2]))
                        min_slacks[1]=min(min_slacks[1],en-np.hypot(ref[0],midpoint-ref[1]))
        near_box=np.asarray(cfg["restricted_slip_relative_to_PCHIP_outer_fit"])+p[2]
        for eo in cfg["boundary_outer_tolerances"]:
            for box in ((0.,np.inf),near_box,cfg["finite_box_nonoverlap_fixture"]):
                estimated=constrained(p,eo,box)[0]
                for offset in cfg["boundary_offsets_from_PCHIP_minimum"]:
                    if not np.isfinite(estimated) and offset!=0.:
                        continue
                    en=estimated+offset if np.isfinite(estimated) else .55
                    exact=bounds(ref,eo,en,box)
                    inner=bounds(p,eo,en,box,error)
                    outer=bounds(p,eo,en,box,error,outer=True)
                    state=status(inner,outer)
                    envelopes[state]+=1
                    envelopes["contradictions"]+=(state=="feasible" and exact is None) or (state=="infeasible" and exact is not None)
                    raw={}
                    for method,point in forecasts.items():
                        pred=bounds(point,eo,en,box)
                        counters[method]["boundary_cases"]+=1
                        counters[method]["boundary_mismatches"]+=(pred is None)!=(exact is None)
                        raw[method]=pred
                    holdouts[name]["boundary"].append({"outer_tolerance":eo,"near_tolerance":en,
                         "slip_box":[float(x) if np.isfinite(x) else None for x in box],
                         "state":state,"in":inner,"out":outer,"direct":exact,"predicted":raw})
    root=brentq(lambda o:constrained(components(evaluate(solve,160,0.,o,0.),smooth,y),eo_fixed,(-np.inf,np.inf))[0]-.17,.4,.6)
    library_root=brentq(lambda o:constrained(pchip(o),eo_fixed,(-np.inf,np.inf))[0]-.17,.4,.6)
    pitches={}
    critical_eo,critical_en=cfg["critical_velocity_tolerances"]
    path=RESULTS/"cf_observable_selection_final_20261207_v1"
    for pitch in cfg["critical_pitches_plus"]:
        cellfile=path/f"cell_{pitch:g}.json"
        cell=read(cellfile)
        pitches[str(pitch)]={"status":cell["status"],"sha256":digest(cellfile)}
        if cell["status"]!="PASS_CELL_ONLY":
            continue
        assert cell["contract_sha256"]==digest(CONTRACT)
        for n in (80,160):
            a=cell["cells"][str(n)]
            ell,b,cp=a["l_t_plus"],a["l_u_plus"],a["pressure_offset_plus"]
            d=evaluate(solve,n,b,ell,cp)
            e=evaluate(solve,n,0.,0.,cp)
            full=components(d,e,y)
            exact,slip=constrained(full,critical_eo,(0.,np.inf))
            record={"origin":ell,"direct_RMS":exact,"direct_bopt":slip,"feasible":bool(exact<=critical_en)}
            if n==160:
                pred=constrained(pchip(ell)+[0,b,b,0],critical_eo,(0.,np.inf))
                record.update(library_RMS=pred[0],library_bopt=pred[1],library_feasible=bool(pred[0]<=critical_en))
            pitches[str(pitch)][str(n)]=record
    measurements={"nodes":list(nodes),"Emin_mn_mo_shear":values.tolist(),"prediction_error":counters,
                  "envelopes":envelopes,"heldout":holdouts,"min_midpoint_slack_outer_near":min_slacks,
                  "direct_root":root,"library_root":library_root,"root_difference":library_root-root,
                  "direct_root_residual":constrained(components(evaluate(solve,160,0.,root,0.),smooth,y),eo_fixed,(-np.inf,np.inf))[0]-.17,
                  "shear_within_velocity_feasible":{name:(r["reference"][3]<=cfg["shear_tolerance"])
                                                 for name,r in holdouts.items()},
                  "critical_pitch":pitches}
    return measurements


def timing(parent,solve):
    y=np.arange(5.,31.)
    queries=np.linspace(.05,1.95,384)
    build,per_direct,per_query,per_linear=[],[],[],[]
    build_small,per_small=[],[]
    nodes=parent["training_origins_plus"]
    box=(0.,np.inf)
    for _ in range(5):
        start=perf_counter()
        smooth=evaluate(solve,160,0.,0.,0.)
        fields=[smooth]+[evaluate(solve,160,0.,x,0.) for x in nodes[1:]]
        data=np.array([components(f,smooth,y) for f in fields])
        pchip=PchipInterpolator(nodes,data)
        build.append(perf_counter()-start)
        start=perf_counter()
        for x in queries:
            constrained(pchip(x)+[0,2,2,0],.02,box)
        per_query.append((perf_counter()-start)/len(queries))
        start=perf_counter()
        for x in queries:
            linear=np.array([np.interp(x,nodes,k) for k in data.T])
            constrained(linear+[0,2,2,0],.02,box)
        per_linear.append((perf_counter()-start)/len(queries))
        start=perf_counter()
        for x in queries[::32]:
            constrained(components(evaluate(solve,160,2.,x,0.),smooth,y),.02,box)
        per_direct.append((perf_counter()-start)/len(queries[::32]))
        start=perf_counter()
        base=evaluate(solve,160,0.,0.,0.)
        h=.0125
        slope=(2*components(evaluate(solve,160,0.,h,0.),base,y)-
               .5*components(evaluate(solve,160,0.,2*h,0.),base,y))/h
        build_small.append(perf_counter()-start)
        start=perf_counter()
        for x in queries:
            constrained(slope*x+[0,2,2,0],.02,box)
        per_small.append((perf_counter()-start)/len(queries))
    return {"build_seconds":build,"PCHIP_query_seconds":per_query,
            "linear_query_seconds":per_linear,"direct_seconds":per_direct,
            "first_order_build_seconds":build_small,"first_order_query_seconds":per_small}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--timing",action="store_true")
    args=parser.parse_args()
    cfg=read(CONTRACT)
    parent=read(ROOT/cfg["parent"])
    sa_spec=read(SA_CONTRACT)
    channel=sa_spec["channel"]
    seed=seed_profile(channel)
    sa=read(ROOT/channel["SA_coefficients_source"])["sa_coefficients"]

    def solve(n,b,o,cp):
        return fv_arm(channel,sa_spec["caps_and_numerical_gates"],n,b,o,cp,seed,sa)

    args.output.mkdir(parents=True,exist_ok=True)
    if args.timing:
        write(args.output/"timing.json",timing(parent,solve))
    else:
        write(args.output/"decision.json",compare(cfg,parent,solve))
