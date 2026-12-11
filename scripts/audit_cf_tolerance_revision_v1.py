"""Replay the tolerance review from retained SA states and benchmark data."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_cf_observable_selection_final_v1 import components, bounds
from audit_cf_sa_library_deployment_v1 import OUTER
from audit_cf_sa_response_library_v1 import (
    PAIR, RESULTS, ROOT, SA_CONTRACT, evaluate, fv_arm, read, sample, seed_profile, write,
)
from select_cf_riblet_slip_v1 import load_library, select


def save_csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(header)
        table.writerows(rows)


def decision_audit(old, timing, texture, cases, library):
    counters = {k: Counter() for k in (*old["prediction_error"], "small_origin_at_most_0.5")}
    shear_cases = []
    for name,row in old["heldout"].items():
        d,e = (cases[name][key] for key in ("D", "E1"))
        origin = d["l_t_plus"]
        pressure = d["pressure_offset_plus"]-e["pressure_offset_plus"]
        ref = row["reference"]
        for probe in row["boundary"]:
            direct = probe["direct"] is not None
            for method,prediction in probe["predicted"].items():
                predicted = prediction is not None
                label = "agree" if predicted==direct else ("false_feasible" if predicted else "false_infeasible")
                counters[method][label] += 1
                if method=="small_origin" and origin<=.5:
                    counters["small_origin_at_most_0.5"][label] += 1
        for threshold in (.057,.059,.061):
            box=(0.,np.inf)
            result=select(library,origin,d["l_u_plus"],pressure,.02,.55,box,shear=threshold)
            actual=ref[3]<=threshold and bounds(ref,.02,.55,box) is not None
            shear_cases.append({"case":name,"epsilon_tau":threshold,"E_tau_direct":ref[3],
                                "exact_joint_feasible":actual,**result})
    for method,row in old["prediction_error"].items():
        assert counters[method]["false_feasible"]+counters[method]["false_infeasible"]==row["boundary_mismatches"]
    assert all(s["decision"]=="undetermined" or
               (s["decision"]=="feasible")==s["exact_joint_feasible"] for s in shear_cases)
    med={k: float(np.median(v)) for k,v in timing.items() if k in ("build_seconds","PCHIP_query_seconds","direct_seconds")}
    def break_even(fraction):
        return med["build_seconds"]/((1-fraction)*med["direct_seconds"]-med["PCHIP_query_seconds"])
    rates=[0,old["envelopes"]["undetermined"]/206]
    low,high = (old["critical_pitch"][p] for p in ("5.3","5.4"))
    inverses={n:5.3+.1*(.17-low[n]["direct_RMS"])/(high[n]["direct_RMS"]-low[n]["direct_RMS"]) for n in ("80","160")}
    o_slope=(high["160"]["origin"]-low["160"]["origin"])/.1
    keys=("optimal_l2_rms","outer_constrained_rms_lower_bound")
    grids={key:max(abs(v["grids"]["80"]["metrics"][key]-v["grids"]["160"]["metrics"][key])
                   for v in texture.values()) for key in keys}
    return {"counts":{k:{label:v[label] for label in ("false_feasible","false_infeasible","agree")} for k,v in counters.items()},
            "timing":med,"fallback_fractions":rates,"continuous_break_even_queries":[break_even(f) for f in rates],
            "pitch_inverses":inverses,"pitch_grid_drift":abs(inverses["80"]-inverses["160"]),
            "library_root_pitch_delta":old["root_difference"]/o_slope,"max_grid_metric_drift":grids,
            "shear_checks":shear_cases}


def plot_library_decisions(old, audit, cases, output, upper=None):
    fig,axes=plt.subplots(2,2,figsize=(7.5,4.9),layout="constrained")
    a,b,decisions,pitch=axes.flat
    nodes=old["nodes"]
    em,mn,mo,_=np.array(old["Emin_mn_mo_shear"]).T
    a.plot(nodes,em,"o-",ms=4,label=r"$E_{\min}$")
    a.plot(nodes,abs(mo-mn),"s--",ms=4,label=r"$|m_o-m_n|$")
    a.set(title="(a) Library nodes",xlabel=r"Turbulence origin $\ell_T^+$",ylabel="Wall units")
    a.axvspan(1.5,2.,color="#e8e8e8",zorder=-2)
    a.legend(frameon=False,fontsize=8)
    for name,label,marker in (("small_origin","First order","^"),("linear","Linear","s"),("PCHIP","PCHIP","o")):
        levels=[(cases[k]["D"]["l_t_plus"],abs(v["methods"][name][0]-v["reference"][0]))
                for k,v in old["heldout"].items()]
        b.semilogy(*np.array(levels).T,marker,ms=4,label=label)
    if upper is not None:
        b.semilogy(upper["origin"],upper["absolute_error"][0],"o",mfc="none",mec=".15",
                   label=rf"Additional holdout ($\ell_T^+={upper['origin']:.2f}$)")
        b.axvspan(1.5,2.,color="#e8e8e8",zorder=-2)
    b.set(title="(b) Held-out SA states",xlabel=r"Turbulence origin $\ell_T^+$",
          ylabel=r"Absolute $E_{\min}$ error")
    b.set_ylim(top=0.6)
    b.legend(loc="upper center",frameon=False,fontsize=7,ncol=2,
             columnspacing=0.9,handletextpad=0.4)
    for n,style in (("80","o--"),("160","s-")):
        pitch.plot([5.3,5.4],[old["critical_pitch"][p][n]["direct_RMS"] for p in ("5.3","5.4")],
                   style,label=f"{n} cells")
        pitch.axvline(audit["pitch_inverses"][n],color="0.58",ls=":",lw=.8)
    pitch.axhline(.17,color="0.3",lw=.7)
    pitch.set(title="(d) Direct critical-pitch bracket",xlabel=r"Pitch $s^+$",
              ylabel="Outer-constrained minimum\nnear-wall RMS")
    pitch.legend(frameon=False,fontsize=8)
    keys=("feasible","infeasible","undetermined")
    counts=[old["envelopes"][k] for k in keys]
    bars=decisions.bar(["Feasible","Infeasible","Fallback"],counts,
                       color=["#0072b2","#d55e00","#909090"])
    decisions.bar_label(bars)
    decisions.set(title="(c) Empirically buffered decisions",ylabel="Targeted probes",ylim=(0,130))
    fig.savefig(output/"library_decisions.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def plot(old, audit, cases, output, upper=None):
    plot_library_decisions(old, audit, cases, output, upper)
    arms=cases["T75 s+=15"]
    d,e=arms["D"],arms["E1"]
    shift=np.mean(sample(d,OUTER,"velocity")-sample(e,OUTER,"velocity"))
    fig,axes=plt.subplots(1,3,figsize=(7.5,2.65),layout="constrained")
    y=np.linspace(5,150,801)
    u,v=sample(d,y,"velocity"),sample(e,y,"velocity")
    axes[0].plot(y,u,label="D",color="#0072b2")
    axes[0].plot(y,v,"--",label="E1",color="#d55e00")
    axes[0].plot(y,v+shift,":",label=r"E1$^*$",color="#009e73")
    axes[1].plot(y,u-v,"--",label="D − E1",color="#d55e00")
    axes[1].plot(y,u-v-shift,":",label=r"D − E1$^*$",color="#009e73")
    axes[1].axhline(0,color=".4",lw=.6)
    axes[2].plot(y,sample(d,y,"shear"),label="D",color="#0072b2")
    axes[2].plot(y,sample(e,y,"shear"),"--",label=r"E1, E1$^*$",color="#d55e00")
    for ax, title in zip(axes,(r"(a) $U^+$",r"(b) $U_D^+-U_E^+$",r"(c) $T_R^+$")):
        ax.set(title=title,xlabel=r"$y^+$")
        ax.axvspan(5,30,color="#d2dee7",alpha=.5,zorder=-2)
        ax.axvspan(100,150,color="#d2dee7",alpha=.5,zorder=-2)
        ax.legend(frameon=False,fontsize=7)
    fig.savefig(output/"matched_profiles.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def run(output, upper=None):
    archive=RESULTS/"cf_observable_selection_final_20261207_v1"
    old=read(archive/"decision.json")
    texture=read(RESULTS/"cf_scalar_spatial_size_20261202_v1/texture.json")["periods"]
    pair=read(PAIR)
    cases={f"T75 s+={s}":texture[s]["grids"]["160"] for s in ("2.5","5","10","15")}
    cases.update((g["name"],a) for g,a in zip(pair["geometries"],pair["predictions"]["160"]["arms"]))
    spec=read(SA_CONTRACT)
    channel=spec["channel"]
    seed=seed_profile(channel)
    sa=read(ROOT/channel["SA_coefficients_source"])["sa_coefficients"]
    def solve(n,b,o,cp):
        return fv_arm(channel,spec["caps_and_numerical_gates"],n,b,o,cp,seed,sa)
    nodes=old["nodes"]
    arms=[evaluate(solve,160,0.,o,0.) for o in nodes]
    values=np.array([components(arm,arms[0],np.arange(5.,31.)) for arm in arms])
    np.testing.assert_allclose(values,old["Emin_mn_mo_shear"],rtol=0,atol=5e-12)
    filename=output/"sa_response_library_160.csv"
    save_csv(filename,("lambda_T_plus","E_min","m_near","m_outer","E_tau","Re_tau","N_cells"),
             ([o,*v.tolist(),400,160] for o,v in zip(nodes,values)))
    faces=np.asarray(arms[0]["y_faces_plus"])
    y=(faces[:-1]+faces[1:])/2
    def profiles(arm):
        du=sample(arm,y,"velocity")-sample(arms[0],y,"velocity")-(arm["wall_u_plus"]-arms[0]["wall_u_plus"])
        dt=sample(arm,y,"shear")-sample(arms[0],y,"shear")
        return zip(y.tolist(),du.tolist(),dt.tolist())
    save_csv(output/"sa_response_profiles_160.csv",("lambda_T_plus","y_plus","V_minus_V0","TR_minus_TR0"),
             ([o,*row] for o,arm in zip(nodes,arms) for row in profiles(arm)))
    library=load_library(filename)
    audit=decision_audit(old,read(archive/"timing.json"),texture,cases,library)
    write(output/"decision_replay.json",audit)
    plot(old,audit,cases,output,upper)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--upper-check",type=Path,help="Closure comparison JSON with the supplementary upper-interval SA check")
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    upper=read(args.upper_check)["upper_interval_holdout"] if args.upper_check else None
    run(args.output,upper)
