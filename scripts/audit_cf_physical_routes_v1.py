"""Read-only physical diagnostics and bounded SA design screens; no DNS solver."""
import argparse
import csv
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from run_cf_scalar_spatial_size_v1 import (
    ROOT, TEXTURE_SOURCE, CONTRACT as SPATIAL, SpatialGrid, donor, digest, fv_arm,
    read, save, seed_profile, VortexMode, extract_virtual_origins, velocity_and_shear,
)
from audit_cf_small_origin_joint_tolerance_v1 import samples
from audit_cf_reduction_reliability_transfer_v1 import observables, constrained
from audit_cf_scalar_profile_and_source_v1 import static_gap
from kit_source_native_rans_prediction_v1 import mean_profile

CONF = ROOT/"inputs/cf_physical_routes_screen_v1.json"
RESULTS = ROOT/"results"
OUT = RESULTS/"cf_physical_routes_screen_v4"
SPAN = ROOT/"inputs/cf_physical_routes_common_span_v1.json"
KIT = RESULTS/"cf_kit_source_native_dns_unblind/remote_job_24516673/extracted/kit_dns_native_24516673/result"
DISP = RESULTS/"cf_kit_dispersive_flux/remote_job_24574281/extracted/result"
NATIVE = RESULTS/"cf_kit_net_slip_discriminant_v1/analysis_v1.json"
DESIGN = ROOT/"data/cf_kit_invariant_order2_sa_design_20261018_v1.json"
GEO = RESULTS/"cf_kit_source_metadata/kit_straight_geometry_audit_v2.json"
TEXTURE = RESULTS/"cf_scalar_spatial_size_20261202_v1/texture.json"
MODES = ROOT/"data/published_coefficients.csv"
PARENT = RESULTS/"cf_scalar_spatial_size_20261202_v1/spatial.json"
NU = 0.0025


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def kit_diagnostic(cfg, solve, report):
    recorded = read(KIT/"dns_result.json")
    d, p = (np.load(path,allow_pickle=False) for path in
            (KIT/"internal_derived_profiles.npz", DISP/"internal_derived_dispersion.npz"))
    assert digest(KIT/"internal_derived_profiles.npz")==recorded["internal_derived_profiles_sha256"]
    assert digest(DISP/"internal_derived_dispersion.npz")==read(DISP/"dispersive_result.json")["internal_derived_dispersion_sha256"]
    stored = read(NATIVE)
    assert stored["original_D_joint_accuracy"]=="FAIL_MODEL_DNS_0P2_RETAINED"
    design, geometry = read(DESIGN)["geometry"],read(GEO)["cases"]
    native_path = RESULTS/"cf_kit_smooth_sa_multix/clean_extract_20261018_v1/parent/cases/sa_160"
    smooth = mean_profile(native_path,160,1.0,0.,110000)
    y = d["smooth_z"]/NU
    smooth_dns = (d["smooth_U"],-d["smooth_uw"])
    smooth_sa = tuple(np.interp(y,smooth["z"]/NU,v) for v in (smooth["U"],-smooth["uw"]))
    explicit = read(RESULTS/"cf_kit_finite_beta_conditioning_v1/audit.json")["rows"]
    for role, name in (("tri_60_straight_lg10","triangular"),("tra_30_straight_lg10","trapezoidal")):
        q = report[name] = {}
        geom, spec = geometry[role], design[role]
        crest = geom["crest"]/NU
        z = d[name+"_z"]/NU
        assert np.array_equal(d[name+"_z"],p[name+"_z"])
        u = d[name+"_U"]
        tau = -d[name+"_uw"]
        visc = np.gradient(u,z,edge_order=2)
        disp = -p[name+"_disp_uw"]
        textured_dns = (np.interp(y,z,u),np.interp(y,z,tau))
        q["A"] = {}
        for tag in ("D_dual_origin","E1_pressure_aware_net"):
            arm = stored["results"][role]["arms"][tag]["grid_160"]
            model = mean_profile(ROOT/arm["case"],160,spec["crest_to_midplane_height"],geom["crest"],arm["iteration"])
            assert all(model[key+"_sha256"]==arm["profile"]["field_hashes"][key] for key in ("U","nut"))
            u_sa, t_sa = (np.interp(y,model["z"]/NU,v) for v in (model["U"],-model["uw"]))
            out = q["A"][tag] = {}
            for a,b in cfg["kit_common_nominal_z_plus_bands"]:
                idx = (a<=y)&(y<b)
                assert y[idx].min()>crest and y[idx].max()<min(z.max(),model["z"].max()/NU) and y[idx].min()>max(z.min(),model["z"].min()/NU)
                out[f"{a}-{b}"] = {
                    field: [rms(e_s[idx]),rms(e_r[idx]),rms((e_r-e_s)[idx])]
                    for field,e_s,e_r in zip(("U","T_R"),np.subtract(smooth_sa,smooth_dns),
                                             np.subtract((u_sa,t_sa),textured_dns))}
        q["B_momentum"] = {}
        for a,b in ((5,15),(20,30),(30,150)):
            hit = (a<=z-crest)&(z-crest<=b)
            assert np.all(visc[hit]>0)
            q["B_momentum"][f"{a}-{b}"] = {
                "mean_viscous_R_disp": [float(np.mean(x[hit])) for x in (visc,tau,disp)],
                "total_minus_1_minus_z_rms":rms((visc+tau+disp-(1-z*NU))[hit]),
                "mean_R_fraction":float(np.mean((tau/(visc+tau+disp))[hit])),
                "mean_nut_effective_plus":float(np.mean((tau[hit]/visc[hit])))}
        yy = np.arange(5.,31.)
        dns = np.interp(crest+yy,z,tau)
        fit_band = yy<=15
        test_band = yy>=20
        def translated(shift):
            return np.interp(yy+shift,y,smooth_dns[1])
        fit = minimize_scalar(lambda shift: rms((translated(shift)-dns)[fit_band]),bounds=cfg["kit_oracle_shift_bounds_plus"],method="bounded")
        assert fit.success
        q["B_shift"] = {"origin":fit.x,"fit_rms":fit.fun,
                        "outside_fit_rms":rms((translated(fit.x)-dns)[test_band]),
                        "endpoint_limited":bool(min(abs(fit.x-v) for v in cfg["kit_oracle_shift_bounds_plus"])<1e-4)}
        if name!="triangular":
            continue
        channel = {"height_plus":spec["crest_to_midplane_height"]/NU,"driving_force_plus":NU}
        origins = {"EBC":spec["lT"]/NU, "explicit":next(row["explicit_origin_plus"] for row in explicit if row["geometry"]=="triangular60" and row["explicit_grid"]==48), "oracle":fit.x}
        for n in (80,160):
            records = q.setdefault("B_origin_arms",{})[str(n)] = {}
            baseline = solve(n,spec["lU"]/NU-origins["EBC"],0.,spec["constant_order2_wall_forcing"],channel)
            target = solve(n,spec["lU"]/NU,origins["EBC"],spec["constant_order2_wall_forcing"],channel)
            if not (baseline["qualified"] and target["qualified"]):
                records["status"]="FAIL_RETAINED_MODEL_BRANCH"
                continue
            match = float(np.mean(velocity_and_shear(target)[0]-velocity_and_shear(baseline)[0]))/spec["crest_to_midplane_height"]
            scalar = solve(n,spec["lU"]/NU-origins["EBC"]+match,0.,spec["constant_order2_wall_forcing"],channel)
            for arm,o in {"E1":0.,"E1star":0.,**origins}.items():
                result = {"E1":baseline,"E1star":scalar,"EBC":target}.get(arm)
                if result is None:
                    result = solve(n,spec["lU"]/NU,o,spec["constant_order2_wall_forcing"],channel)
                stress = velocity_and_shear(result)[1]
                faces=np.asarray(result["y_faces_plus"])
                centers=(faces[1:]+faces[:-1])/2
                grad=np.gradient(result["U_plus"],centers,edge_order=2)
                records[arm] = {"qualified":result["qualified"],"origin":o,"slip":result["l_u_plus"],
                                "RMS_fit":rms((stress-dns)[fit_band]),"RMS_outside_fit":rms((stress-dns)[test_band]),
                                "R_fraction_5_15":float(np.mean(stress[fit_band]/np.interp(yy[fit_band],centers,(1+np.array(result["nu_t_plus"]))*grad))),
                                "nut_mean_5_15":float(np.mean(np.interp(yy[fit_band],centers,result["nu_t_plus"])))}


def direction_screen():
    rows = {}
    def align(ref, d, e):
        c, need = np.subtract(d,e),np.subtract(ref,e)
        return {"cosine":float(np.dot(c,need)/(np.linalg.norm(c)*np.linalg.norm(need))),
                "MSE_improvement":float(2*np.mean(c*need)-np.mean(c*c))}
    for case in ("ti310","ti615","ti919"):
        data = read(RESULTS/f"cf_modesti_{case}_outer_match_20261130_v1/result.json")
        reference = data.get("figure") or read(RESULTS/"cf_public_figure_shear_check_20261130_v1/figure_comparison.json")
        arm = data["grids"]["160"]["riblet_minus_smooth"]
        rows[case] = align(reference["registrations"]["0.0"]["difference"],arm["D"],arm["E1_matched"])
    li = read(RESULTS/"cf_li_s14_piv_model_20261201_v1/comparison.json")
    row = next(r for r in li["rows"] if r["grid"]==160 and r["scope"]=="fully_resolved"
               and r["crest_offset_mm"]==r["smooth_friction_change"]==r["riblet_friction_change"]==0)
    rows["Li"] = align(row["reference"],row["model"]["D"],row["model"]["E1_matched"])
    return rows


def design_pair(cfg, solve):
    with MODES.open() as f:
        coefficients = {row["geometry"]:{k:float(v) for k,v in row.items() if k!="geometry"}
                        for row in csv.DictReader(f)}
    coefficients["triangular75"] = read(RESULTS/"cf_third_geometry_de1_extrapolation_20261130_v1/cell.json")["cells"]["160"]["coefficients"]
    area = {"triangular60":math.sqrt(3)/4,"triangular75":0.25/math.tan(math.radians(37.5)),
            "triangular90":0.25,"trapezoidal30":0.5-0.25/math.tan(math.radians(75))}
    candidates = []
    for name,ag in area.items():
        co = coefficients[name]
        def origins(pitch):
            return extract_virtual_origins(co,pitch,order=2,mode=VortexMode(),fit_height=5.,fit_points=161)
        lo,hi = cfg["design_pitch_bounds_plus"]
        hi = min(hi,cfg["design_max_groove_length_plus"]/math.sqrt(ag))
        for net in cfg["design_net_targets_plus"]:
            if not origins(lo)["l_U_minus_l_T_plus"] <= net <= origins(hi)["l_U_minus_l_T_plus"]:
                continue
            pitch = brentq(lambda x:origins(x)["l_U_minus_l_T_plus"]-net,lo,hi,xtol=1e-7)
            o = origins(pitch)
            if o["fit_residual_joint"]<=0.35:
                candidates.append({"geometry":name,"pitch":pitch,"net":net,"l_g":pitch*math.sqrt(ag),
                    "l_U":o["l_U_plus"],"l_T":o["l_T_plus"],"fit_residual":o["fit_residual_joint"],
                    "cp":-0.0025*pitch**2*co["h2_px"],
                    "common_span_pitch_count":math.ceil(cfg["design_span_baseline_plus"]/pitch)})
    pairs=[(abs(a["l_T"]-b["l_T"]),a,b) for i,a in enumerate(candidates) for b in candidates[i+1:]
           if a["net"]==b["net"]]
    gap,a,b=max(pairs,key=lambda row:row[0])
    span_cfg=read(SPAN)
    counts=[range(c["common_span_pitch_count"],
                  c["common_span_pitch_count"]+span_cfg["additional_count_choices"]+1)
            for c in (a,b)]
    error,n_a,n_b,width=min(
        (abs(i*a["pitch"]-j*b["pitch"]), i,j,(i*a["pitch"]+j*b["pitch"])/2)
        for i in counts[0] for j in counts[1]
    )
    span_arms=[]
    for case,n_periods in zip((a,b),(n_a,n_b)):
        name=case["geometry"]
        pitch=width/n_periods
        shift=extract_virtual_origins(coefficients[name],pitch,order=2,mode=VortexMode(),
                                     fit_height=5.,fit_points=161)
        span_arms.append({"geometry":name,"periods":n_periods,"pitch":pitch,
                          "net":shift["l_U_minus_l_T_plus"],"l_T":shift["l_T_plus"],
                          "l_g":pitch*math.sqrt(area[name])})
    span_net_gap=abs(span_arms[0]["net"]-span_arms[1]["net"])
    common_span={"Lz_plus":width,"original_width_mismatch":error,"arms":span_arms,
                 "net_gap":span_net_gap,"origin_gap":abs(span_arms[0]["l_T"]-span_arms[1]["l_T"]),
                 "geometric_screen_pass":span_net_gap<=span_cfg["max_net_gap_plus"] and
                 max(c["l_g"] for c in span_arms)<=cfg["design_max_groove_length_plus"],
                 "estimated_y_c_plus":0.4*width,"starting_Lx_plus":max(3*width,1000)}
    scores={}
    for n in cfg["design_grids"]:
        arms=[]
        for case in (a,b):
            d=solve(n,case["l_U"],case["l_T"],case["cp"])
            e=solve(n,case["net"],0.,case["cp"])
            du,dt=velocity_and_shear(d); eu,et=velocity_and_shear(e)
            arms.append({"qualified":d["qualified"] and e["qualified"],"D_T_R":dt.tolist(),
                         "E1star_T_R":et.tolist(),"b_fit":case["net"]+float(np.mean(du-eu))})
        scores[str(n)]={"arms":arms,"AB_D_rms":rms(np.subtract(*(r["D_T_R"] for r in arms))),
                        "AB_E1star_rms":rms(np.subtract(*(r["E1star_T_R"] for r in arms)))}
    return {"candidates":candidates,"pair":[a,b],"origin_gap":gap,"scores":scores,
            "common_span_design_only":common_span,
            "limitations":"Published coefficients or retained 160-cell 75-degree cell. RANS scores refer to the unsnapped pair. Independent modal/grid qualification, DNS accuracy and statistics remain open."}


def core_grid(cfg,solve):
    old=read(TEXTURE)["periods"]["15"]
    d0=old["grids"]["160"]["D"]
    e0=old["grids"]["160"]["E1"]
    n=cfg["new_core_grid"]
    cases={}
    for name,p in (("D",d0),("E1",e0)):
        cases[name]=solve(n,p["l_u_plus"],p["l_t_plus"],p["pressure_offset_plus"])
    for offset in (0.,*cfg["core_fit_offsets_plus"],cfg["core_holdout_offset_plus"]):
        cases[str(offset)]=solve(n,1.,offset,0.)
    if not all(arm["qualified"] for arm in cases.values()):
        return {"status":"FAIL_RETAINED_320_MODEL_BRANCH","cases":cases}
    d,e=cases["D"],cases["E1"]
    f=np.asarray(d["y_faces_plus"])
    x=(f[1:]+f[:-1])/2
    points=np.arange(5,31)
    shear_difference=velocity_and_shear(d)[1]-velocity_and_shear(e)[1]
    sampled_integral=float(np.diff(points) @ (shear_difference[:-1]+shear_difference[1:])/2)
    m=static_gap(x,np.array(d["U_plus"]),np.array(e["U_plus"]),
                 np.array(d["nu_t_plus"]),np.array(e["nu_t_plus"]),sampled_integral)
    m["b_outer_minus_b_near"]=float(np.mean(velocity_and_shear(d)[0]-velocity_and_shear(e)[0]))-m["best_mean_shift"]
    bands=[np.linspace(5,30,2001),np.arange(100,151)]
    h,h2=cfg["core_fit_offsets_plus"]
    test=cfg["core_holdout_offset_plus"]
    def delta(offset,g):
        return samples(cases[str(offset)],g)-samples(cases["0.0"],g)
    slope=[2*delta(h,g)/h-delta(h2,g)/h2 for g in bands]
    k=observables(*slope,bands[0],.02)
    actual=observables(*(delta(test,g) for g in bands),bands[0],.02)
    predicted=constrained(k["n"]*test,k["g"]*test,.02)
    return {"status":"PASS_BOUNDED_320_MODEL_CHECK","metrics":m,"sensitivity":k,
            "holdout_relative_error":abs(predicted-actual["rms_constrained"])/actual["rms_constrained"],"cases":cases}


def transition(cfg,sa):
    spec=read(SPATIAL)
    settings=spec["spatial"]
    stored=read(PARENT)["grids"]
    source=donor(spec)
    end=time.monotonic()+cfg["transition_max_seconds"]
    out={}
    for n,dx in cfg["transition_grids"]:
        grid=SpatialGrid(settings,sa,source,(n,dx))
        initial=stored[str(n)]
        evidence=out[str(n)]={}
        for tag,b,lt in (("D",grid.b_D,grid.l_D),("E1star",initial["E1star_b_plus"],0.)):
            z=initial[tag+"_upstream"]["profiles"]["22"]
            state=tuple(np.asarray(z[k]) for k in ("U_plus","V_faces_plus","q_plus"))
            for route,slip,origin in (("smooth",0.,0.),("textured",b,lt)):
                result=evidence[tag+"_"+route]={}
                try:
                    _,run=grid.march(22,32,state,slip,origin,False,min(end,time.monotonic()+cfg["transition_max_seconds_per_march"]))
                    result.update(status="PASS_PARABOLIC_MODEL_ONLY",stations=run["stations"],maxima=run["maxima"])
                except (ValueError,TimeoutError) as exc:
                    result.update(status="FAIL_RETAINED_TRANSITION_PILOT",reason=str(exc))
                    return out
    return out


def main(output, sections):
    cfg=read(CONF); setup=read(TEXTURE_SOURCE); channel=setup["channel"]
    seed=seed_profile(channel)
    sa=read(ROOT/channel["SA_coefficients_source"])["sa_coefficients"]
    def solve(n,b,o,cp,extra=None):
        return fv_arm({**channel,**(extra or {})},setup["caps_and_numerical_gates"],n,b,o,cp,seed,sa)
    output.mkdir(parents=True,exist_ok=True)
    for tag,fn in (("kit",lambda q:kit_diagnostic(cfg,solve,q)),("direction",lambda q:q.update(direction_screen())),
                   ("D_design",lambda q:q.update(design_pair(cfg,solve))),("core_320",lambda q:q.update(core_grid(cfg,solve))),
                   ("E_transition",lambda q:q.update(transition(cfg,sa)))):
        if sections and tag not in sections:
            continue
        path=output/(tag+".json")
        if path.exists():
            raise FileExistsError(f"Use a fresh output path: {path}")
        row={}
        try:
            fn(row)
        except (AssertionError,KeyError,ValueError,TimeoutError,OSError) as exc:
            row.update(status="FAIL_RETAINED_DIAGNOSTIC_EXECUTION",reason=f"{type(exc).__name__}: {exc}")
        save(path, row)
        print(tag,row.get("status","COMPLETE"),row.get("reason",""),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--sections",nargs="+",choices=("kit","direction","D_design","core_320","E_transition"))
    args=parser.parse_args()
    main(args.output,args.sections)
