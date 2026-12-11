"""Replay the closure comparison using only model inputs and stored SA states."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre, expit

from audit_cf_observable_selection_final_v1 import components, constrained
from audit_cf_sa_library_deployment_v1 import NEAR, OUTER
from audit_cf_sa_response_library_v1 import PAIR, RESULTS, ROOT, SA_CONTRACT, evaluate, fv_arm, read, rms, sample, seed_profile, write
from select_cf_riblet_slip_v1 import load_library, select


def velocity_scores(near, outer):
    mn=np.trapz(near,NEAR)/25
    mo=np.mean(outer)
    return np.array([np.sqrt(np.trapz((near-mn)**2,NEAR)/25),mn,mo])


def ibrahim_benchmark():
    """Integrate the published wall-layer law, and the fixed-height extension."""
    results={}
    for points in (128,256):
        x,w=roots_legendre(points)
        y=np.r_[NEAR,OUTER]
        t=y[:,None]*(1+x)/2

        def law(s, regularised):
            r=np.logaddexp(0.,s) if regularised else s  # Only nonnegative arguments are sampled.
            damp=-np.expm1(-r/25.4)
            mixing=.426*s*damp
            d_mixing=.426*(damp+s*np.exp(-r/25.4)*(expit(s) if regularised else 1.)/25.4)
            q=np.sqrt(1+4*mixing**2)
            return 2/(1+q), -8*mixing*d_mixing/(q*(1+q)**2)

        for regularised in (False,True):
            f,df=law(t,regularised)
            for finite in (False,True):
                stress=1-t/400 if finite else 1.

                def score(field):
                    avg=y/2*((stress*field)@w)
                    return velocity_scores(avg[:len(NEAR)],avg[len(NEAR):])

                k,mn,mo=score(df)

                def residual(origin):
                    e,near,outer=score(law(t+origin,regularised)[0]-f)
                    return np.hypot(e,max(0.,abs(outer-near)-.02))-.17

                root=brentq(residual,.25,.8,xtol=1e-13)
                key=("soft_ramp" if regularised else "hard_ramp")+("_finite_height" if finite else "_unit_stress")
                record={"K_n":k,"K_g":abs(mo-mn),"critical_origin":root,"root_residual":residual(root)}
                if points==256:
                    np.testing.assert_allclose(list(record.values()),list(results[key].values()),atol=1e-9,rtol=0.)
                results[key]=record
    return results


def decision_checks(library, old, texture):
    d=texture["15"]["grids"]["160"]["D"]
    e=texture["15"]["grids"]["160"]["E1"]
    origin,mean,dp=d["l_t_plus"],d["l_u_plus"],d["pressure_offset_plus"]-e["pressure_offset_plus"]
    box=(0.,np.inf)
    ref=old["heldout"]["T75 s+=15"]["reference"]
    velocity_at_limit,_=constrained(ref,.02,box)
    outcomes={}
    for near,velocity_status in ((.55,"feasible"),(.30,"infeasible"),(velocity_at_limit,"undetermined")):
        assert select(library,origin,mean,dp,.02,near,box)["decision"]==velocity_status
        for tau,shear_status in ((.057,"infeasible"),(.059,"undetermined"),(.061,"feasible")):
            row=select(library,origin,mean,dp,.02,near,box,shear=tau)
            assert row["shear_status"]==shear_status
            states={velocity_status,shear_status}
            expected="infeasible" if "infeasible" in states else "undetermined" if "undetermined" in states else "feasible"
            assert row["decision"]==expected
            outcomes[f"{velocity_status}/{shear_status}"]={"epsilon_n":near,"epsilon_tau":tau,**row}

    zero=(0.,0.,0.,0.)
    def test(values,eo,en,allowed,expected,margin=zero,shear=None):
        result=select(lambda _: values,0.,0.,0.,eo,en,allowed,margins=margin,shear=shear)
        assert result["decision"]==expected
        return result

    boundaries={
        "zero_tolerances_and_singleton":test((0.,0.,0.,0.),0.,0.,(0.,0.),"feasible",shear=0.),
        "incompatible_singleton":test((0.,0.,0.,0.),0.,0.,(.125,.125),"infeasible"),
        "negative_inner_radius":test((0.,0.,0.,0.),0.,0.,(0.,0.),"undetermined",(0.,.001,.001,0.)),
        "exact_near_and_shear_limit":test((.125,0.,0.,.125),0.,.125,(0.,0.),"feasible",shear=.125),
        "exact_outer_and_near_endpoint":test((0.,.375,.125,0.),.125,.125,(.25,.25),"feasible"),
    }
    assert boundaries["negative_inner_radius"]["inner"] is None
    return {"velocity_shear_matrix":outcomes,"interval_edges":boundaries}


def vo_representation(pair, solve, height):
    """Use the retained D fields and replay the original height-consistent VO-SA states."""
    y=np.asarray(pair["near_y"])
    out={}
    for n in (80,160):
        rows={}
        errors=[]
        for geom,arms in zip(pair["geometries"],pair["predictions"][str(n)]["arms"]):
            d=arms["D"]
            ell=geom["origin"]["l_T_plus"]
            vo=evaluate(solve,n,0.,0.,0.,height_plus=height+ell)
            crest=sample(vo,ell,"velocity")

            def delta(nodes):
                uv=sample(vo,nodes+ell,"velocity")-crest+d["wall_u_plus"]
                return sample(d,nodes,"velocity")-uv

            dn,do=delta(NEAR),delta(OUTER)
            a,mn,mo=velocity_scores(dn,do)
            stress=sample(d,y,"shear")-sample(vo,y+ell,"shear")
            errors.append(stress)
            rows[geom["name"]]={"shape_RMS":a,"mean_near_at_common_crest_velocity":mn,
                                "mean_outer_at_common_crest_velocity":mo,"exact_outer_match_RMS":np.hypot(a,mn-mo),
                                "near_mean_after_exact_outer_match":mn-mo,"shear_RMS":rms(stress),
                                "crest_velocity_after_outer_match":d["wall_u_plus"]+mo,
                                "max_SA_residual":vo["max_SA_residual"]}
        out[str(n)]={"cases":rows,"differential_shear_RMS":rms(errors[0]-errors[1])}
    return out


def run(output):
    spec=read(SA_CONTRACT)
    channel=spec["channel"]
    sa=read(ROOT/channel["SA_coefficients_source"])["sa_coefficients"]
    seed=seed_profile(channel)

    def solve(n,b,o,cp,**kwargs):
        return fv_arm({**channel,**kwargs},spec["caps_and_numerical_gates"],n,b,o,cp,seed,sa)

    old=read(RESULTS/"cf_observable_selection_final_20261207_v1/decision.json")
    library=load_library(RESULTS/"cf_tolerance_revision_20261207_v1/sa_response_library_160.csv")
    texture=read(RESULTS/"cf_scalar_spatial_size_20261202_v1/texture.json")["periods"]
    smooth=evaluate(solve,160,0.,0.,0.)
    high=evaluate(solve,160,0.,1.75,0.)
    exact=components(high,smooth,np.arange(5.,31.))
    predicted=library(1.75)
    result={"analytic":ibrahim_benchmark(),"SA_reference_critical_origin":old["direct_root"],
            "VO_SA":vo_representation(read(PAIR),solve,channel["height_plus"]),
            "upper_interval_holdout":{"origin":1.75,"direct":exact.tolist(),"PCHIP":predicted.tolist(),
                                      "absolute_error":abs(predicted-exact).tolist(),
                                      "SA_residual":high["max_SA_residual"]},
            "decisions":decision_checks(library,old,texture)}
    write(output,result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    run(args.output)
