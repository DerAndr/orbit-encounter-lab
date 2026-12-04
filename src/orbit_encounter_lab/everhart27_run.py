"""Run a 14-stage reconstructed Everhart-type collocation method on frozen SBDB orbits."""
from collections import Counter
import ctypes as ct
from decimal import Decimal as D, localcontext
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import assist
import rebound
from scipy.optimize import brentq

from .assist_reference import state,ASTEROIDS
from .apophis_forces_native import native as checked_assist_abi
from .everhart27_table import table,weights
from .everhart27_events import scan_minima
from .everhart27_adaptive import Budget, Controller
from .ias15_modes import inputs,model_for,PLANETS,SRC,EROS
from .modern_sbdb import J2000_OBLIQUITY
from .model_paths import AU, jd, CACHE
from .compiler import compile_shared

BASE=Path(__file__).resolve().parent
S=14
F64=ct.POINTER(ct.c_double)
LD=ct.POINTER(ct.c_longdouble)
SWITCH=jd(2028,11,25)
END={"Apophis":jd(2036,4,3),"Eros":jd(2012,2,5)}


def native():
    src=BASE/"everhart27_native.c"
    includes=Path(rebound.__file__).parent
    cache=CACHE/"native"
    assist_headers=CACHE/"assist-headers"
    key=hashlib.sha256(b"".join(p.read_bytes() for p in
        (src,includes/"rebound.h",assist_headers/"assist.h",assist_headers/"spk.h"))).hexdigest()[:16]
    cache.mkdir(parents=True,exist_ok=True)
    out=cache/("everhart27_native_"+key+".so")
    if not out.exists():
        compile_shared(src, out, includes, assist_headers, "-ffp-contract=off")
    lib=ct.CDLL(str(out))
    lib.radau_step.argtypes=[ct.POINTER(rebound.Simulation),ct.c_double,ct.c_double,LD,F64,F64,F64,F64,F64,
                             ct.POINTER(ct.c_int)]
    lib.radau_step.restype=ct.c_int
    lib.radau_rebase_ephemeris.argtypes=[ct.POINTER(assist.Extras),ct.c_double]
    lib.radau_rebase_ephemeris.restype=None
    return lib


class Rule:
    def __init__(self):
        c,self.poly,A,B=table()
        self.c,self.A,self.B=(np.ascontiguousarray(v,dtype=np.float64) for v in (c,A,B))
        self.acc=np.empty((S,3))
        self.ptrs=[v.ctypes.data_as(F64) for v in (self.c,self.A,self.B,self.acc)]
        self.last=ct.c_double()
        self.last_rhs_calls=ct.c_int()
        lib=native()
        self.step_fn=lib.radau_step
        self.rebase_ephemeris=lib.radau_rebase_ephemeris

    def step(self,model,t,h,y):
        return self.step_fn(ct.byref(model),t,h,y.ctypes.data_as(LD),*self.ptrs,ct.byref(self.last),
                            ct.byref(self.last_rhs_calls))

    def counted_step(self,model,t,h,y):
        return self.step(model,t,h,y), self.last_rhs_calls.value

    def dense_weights(self,offset,h):
        with localcontext() as ctx:
            ctx.prec=60
            a,b=weights(self.poly,D.from_float(offset)/D.from_float(h))
        return np.array(a,dtype=np.float64),np.array(b,dtype=np.float64)

    def dense(self,offset,h,start,coefficients=None):
        a,b=self.dense_weights(offset,h) if coefficients is None else coefficients
        va=a@self.acc
        qa=b@self.acc
        return np.r_[start[:3]+offset*start[3:]+h*h*qa,start[3:]+h*va].astype(float)


def analytic_native(rule):
    s=rebound.Simulation()
    s.add(x=1,vx=1)
    def acceleration(ptr):
        p=ptr.contents.particles[0]
        p.ax=(p.x+2*p.vx)/3
    s.additional_forces=acceleration
    y=np.array([1,0,0,1,0,0],dtype=np.longdouble)
    it=rule.step(s,0.,1.,y)
    error=float(max(abs(y[[0,3]]-np.exp(np.longdouble(1)))))
    if it<=0 or error>3e-15: raise ValueError(f"Native analytic regression failed {it=} {error=}")
    return {"iterations":it,"error_at_t1":error}


def compare_minima(scanned, isolated):
    """Match only reciprocal unique minima within one second, using split TDB."""
    nearby = [
        (i, j, delta)
        for i, a in enumerate(scanned)
        for j, b in enumerate(isolated)
        if abs(delta := 86400 * math.fsum((
            b["time_tdb"]["epoch_jd"] - a["time_tdb"]["epoch_jd"],
            b["time_tdb"]["offset_days"] - a["time_tdb"]["offset_days"],
        ))) <= 1.
    ]
    left = Counter(i for i, _, _ in nearby)
    right = Counter(j for _, j, _ in nearby)
    matches = [
        {"scan_index":i, "isolation_index":j, "isolation_minus_scan_s":delta,
         "isolation_minus_scan_km":isolated[j]["minimum_km"] - scanned[i]["minimum_km"]}
        for i, j, delta in nearby if left[i] == right[j] == 1
    ]
    return {
        "match_window_seconds":1.,
        "matched_minima":matches,
        "unmatched_scan_indices":sorted(set(range(len(scanned))) - {m["scan_index"] for m in matches}),
        "unmatched_isolation_indices":sorted(set(range(len(isolated))) - {m["isolation_index"] for m in matches}),
    }


def stitch_endpoint(previous, left_value, at, h, roots):
    """Confirm a step-end candidate on the positive-time side of the join."""
    record, left_probe = previous
    next_candidate = min((root.fraction for root in roots), default=1.)
    probe = h * min(2.**-20, next_candidate/2.)
    state = at(probe)
    right_probe = state[:3] @ state[3:]
    direction = 1 if record["direction"] == "minimum" else -1
    return probe > 0. and left_value == 0. and direction*left_probe < 0. < direction*right_probe


def run(body,init,rule,cap,fixed=None,*,progress=None,clock_mode="baseline",event_subdivisions=None,
        compare_event_locators=False,fixed_stop_jd=None,fixed_after_stop_days=None,
        post_stop_step_cap_days=None,step_control=None,step_profile_jd=None):
    sol,y0,rows,origin,_,refs=init
    local=clock_mode=="local"
    if step_control is not None and (not local or fixed is not None):
        raise ValueError("Step doubling requires local clocks and a wholly variable schedule")
    control=Controller(step_control,AU) if step_control is not None else None
    if compare_event_locators:
        if not local or event_subdivisions is None:
            raise ValueError("Locator comparison requires local clocks and a dense scan")
        from .everhart27_isolation import EarthSPK, dense_state_coefficients, isolate_step
        isolated, isolation_unresolved = [], []
        isolation_stats = {}
        pending_endpoint = None
        scan_seconds = isolation_seconds = 0.
        scan_queries = isolation_queries = 0
    epoch=sol.epoch if local else origin
    if local:
        checked_assist_abi()
    model=model_for(body,sol,epoch,"global",1e-10)
    if compare_event_locators:
        earth_spk=EarthSPK(PLANETS,au=model.ephem.AU)
    s,extra=model.setup(sol.epoch-epoch,y0)
    y=np.asarray(y0,dtype=np.longdouble).copy()
    end=END[body]-epoch
    switch=SWITCH-epoch
    fixed_stop=end if fixed_stop_jd is None else fixed_stop_jd-epoch
    if fixed_stop_jd is not None and not (body=="Apophis" and fixed is not None
                                          and switch < fixed_stop <= end):
        raise ValueError("The fixed-step stop must be inside the Apophis fixed segment")
    if fixed_after_stop_days is not None and not (
        fixed_stop_jd is not None and math.isfinite(fixed_after_stop_days) and fixed_after_stop_days>0
    ):
        raise ValueError("A positive post-stop fixed step requires a fixed-step stop")
    if post_stop_step_cap_days is not None and not (
        fixed_stop_jd is not None and fixed_after_stop_days is None
        and math.isfinite(post_stop_step_cap_days) and post_stop_step_cap_days>0
    ):
        raise ValueError("A positive post-stop step cap requires a return to variable steps")
    t=sol.epoch-epoch
    start_t=t
    # This geometric controller is part of the reconstruction. All ordinary sizes
    # are powers of two days, and all split/end dates and starts are exact midnights.
    total=evals=rejects=fixed_n=0
    stop_checkpoint=None
    durations={}
    profile=({}, {}, {}, {})
    step_digest=hashlib.sha256()
    found=[]
    unresolved=[]
    previous_boundary=None
    scan_weights={}
    rhs_hist={}
    ephemeris_epoch=epoch
    rebases=0
    max_stage_clock_days=0.
    earth_queries=0
    def earth_state(t):
        nonlocal earth_queries
        earth_queries+=1
        return state(model.ephem.get_particle("Earth",t))
    def geocentric(t,y):
        return np.asarray(y,float)-earth_state(t)
    def radial(rv):
        return rv[:3]@rv[3:]
    rv=geocentric(t,y)
    tic=perf_counter()
    while t<end:
        # Integer days preserve the fractional part of the SBDB epoch. The
        # small residual and stage offset stay separate from the absolute JD.
        day=math.floor(t) if local else 0
        step_epoch=epoch+day
        clock=t-day
        if ephemeris_epoch!=step_epoch:
            rule.rebase_ephemeris(ct.byref(extra),step_epoch)
            ephemeris_epoch=step_epoch
            rebases+=1
            # Keep both signs in a step's event bracket on its ASSIST epoch.
            rv=geocentric(clock,y)
        step_fixed=fixed if switch<=t<fixed_stop else fixed_after_stop_days if t>=fixed_stop else None
        constant=step_fixed is not None
        edge=min(end,switch) if fixed is not None and t<switch else fixed_stop if t<fixed_stop else end
        if constant:
            h=min(step_fixed,edge-t)
        else:
            sun=state(model.ephem.get_particle("Sun",clock))
            hv=np.asarray(y,float)-sun
            timescale=min(np.linalg.norm(rel[:3])/np.linalg.norm(rel[3:]) for rel in (hv,rv))
            step_cap=post_stop_step_cap_days if post_stop_step_cap_days is not None and t>=fixed_stop else cap
            h=min(step_cap,2.**np.floor(np.log2(.18*timescale)),edge-t)
        start=y.copy()
        if control is not None:
            max_stage_clock_days=max(max_stage_clock_days,abs(clock),abs(clock+min(h,control.next_h)))
            accepted=control.advance(rule.counted_step,s,clock,h,start,elapsed_days=t)
            h,y,it=accepted.h,accepted.state,accepted.iterations
            rejects=sum(control.rejections.values())
            evals=control.rhs_calls
        else:
            while True:
                if h<2.**-22: raise ArithmeticError("Step too small")
                max_stage_clock_days=max(max_stage_clock_days,abs(clock),abs(clock+h))
                it,rhs=rule.counted_step(s,clock,h,y)
                evals+=rhs
                if it>0: break
                if it!=-40 or constant: raise ArithmeticError(f"Stage failure {it=} {t=} {h=}")
                rejects+=1;h/=2
        total+=1;fixed_n+=int(constant)
        rhs_hist[it]=rhs_hist.get(it,0)+1
        durations[h]=durations.get(h,0)+1
        if step_profile_jd is not None:
            offset=t+h/2-(step_profile_jd-epoch)
            window=0 if offset < -7. else 3 if offset > 7. else 1
            counts=profile[window]
            counts[h]=counts.get(h,0)+1
            if abs(offset)<=.125:
                core=profile[2]
                core[h]=core.get(h,0)+1
        step_digest.update(struct.pack("<d",h))
        next_t=t+h
        if next_t<=t: raise ArithmeticError("Clock did not advance")
        next_rv=geocentric(clock+h,y)
        def event_record(u, encounter_rv):
            offset=clock+u
            reported=math.fsum((step_epoch-origin,offset))
            return {"t_days_from_origin":reported,"jd_tdb":step_epoch+offset,
                    "time_tdb":{"epoch_jd":step_epoch,"offset_days":offset},
                    "minimum_km":float(np.linalg.norm(encounter_rv[:3])*AU)}
        def append_event(u, encounter_rv):
            found.append(event_record(u,encounter_rv))
        if event_subdivisions is not None:
            if compare_event_locators:
                loc_start, query_start = perf_counter(), earth_queries
            if h not in scan_weights:
                offsets=(h*(i/event_subdivisions) for i in range(1,event_subdivisions))
                scan_weights[h]={u:rule.dense_weights(u,h) for u in offsets}
            samples={0.:rv,h:next_rv}
            def at(u):
                if u not in samples:
                    samples[u]=geocentric(clock+u,rule.dense(u,h,start,scan_weights[h].get(u)))
                return samples[u]
            scan=scan_minima(at,h,subdivisions=event_subdivisions)
            left_zero=0. in scan.zero_boundaries
            if previous_boundary is not None or left_zero:
                probe=at(h*(1/event_subdivisions))
                right_sign=radial(probe) if left_zero else None
                if previous_boundary is not None and left_zero and previous_boundary<0<right_sign:
                    append_event(0.,rv)
                elif previous_boundary is None or not left_zero or 0. in (previous_boundary,right_sign):
                    unresolved.append({"epoch_jd":step_epoch,"offset_days":clock,"type":"boundary"})
            previous_boundary=radial(at(h*((event_subdivisions-1)/event_subdivisions))) if h in scan.zero_boundaries else None
            for u in scan.offsets:
                append_event(u,at(u))
            for u,v in scan.unresolved_brackets:
                unresolved.append({"epoch_jd":step_epoch,"interval_days":[clock+u,clock+v],"type":"interior"})
            if compare_event_locators:
                scan_seconds += perf_counter() - loc_start
                scan_queries += earth_queries - query_start
                loc_start, query_start = perf_counter(), earth_queries
                def asteroid_at(u):
                    if u == 0.:
                        return start.astype(float)
                    if u == h:
                        return y.astype(float)
                    return rule.dense(u,h,start)
                def earth_at(u):
                    return earth_state(clock+u)
                result = isolate_step(
                    asteroid_at, earth_at, h,
                    initially_owns_left=total==1, endpoint_relative=(rv,next_rv),
                    asteroid_coefficients=dense_state_coefficients(rule.poly,rule.acc,start,h),
                    earth_pieces=earth_spk.pieces(step_epoch,clock,h),
                )
                for key, value in result.stats.items():
                    if key == "coefficient_source":
                        isolation_stats[key] = value
                    elif key.startswith("max_"):
                        isolation_stats[key] = max(isolation_stats.get(key, 0), value)
                    else:
                        isolation_stats[key] = isolation_stats.get(key, 0) + value
                if pending_endpoint is not None:
                    prior, _ = pending_endpoint
                    if stitch_endpoint(pending_endpoint, radial(rv),
                                       lambda u: asteroid_at(u)-earth_at(u), h, result.candidates):
                        isolated.append({**prior, "boundary":"joined_step"})
                    else:
                        isolation_unresolved.append({
                            "epoch_jd":prior["time_tdb"]["epoch_jd"], "interval_days":prior["interval_days"],
                            "accepted_step":prior["accepted_step"], "reason":"accepted_step_join_disagreement",
                        })
                    pending_endpoint = None
                for root in result.candidates:
                    u = h*root.fraction
                    if root.fraction == 0.:
                        encounter_rv = rv
                    elif root.fraction == 1.:
                        encounter_rv = next_rv
                    else:
                        encounter_rv = asteroid_at(u) - earth_at(u)
                    record = event_record(u,encounter_rv)
                    record["distance_km"] = record.pop("minimum_km")
                    record = {
                        **record, "direction":root.direction, "accepted_step":total,
                        "interval_days":[clock + h*f for f in root.bracket],
                        "step_fraction":root.fraction,
                    }
                    if root.fraction == 1. and next_t < end:
                        prior_fraction = max((r.fraction for r in result.candidates if r.fraction < 1.),default=0.)
                        probe = h * (1.-min(2.**-20,(1.-prior_fraction)/2.))
                        pending_endpoint = (record, radial(asteroid_at(probe)-earth_at(probe)))
                        continue
                    if root.fraction in (0.,1.):
                        record["boundary"] = "initial" if root.fraction == 0. else "terminal"
                    isolated.append(record)
                for left,right,reason in result.unresolved:
                    isolation_unresolved.append({
                        "epoch_jd":step_epoch,"interval_days":[clock+h*left,clock+h*right],
                        "accepted_step":total,"reason":reason,
                    })
                isolation_seconds += perf_counter() - loc_start
                isolation_queries += earth_queries - query_start
        elif radial(rv)<0<=radial(next_rv):
            def at(u): return geocentric(clock+u,rule.dense(u,h,start))
            def g(u): return radial(at(u))
            u=brentq(g,0.,h,xtol=2e-14)
            append_event(u,at(u))
        t,rv=next_t,next_rv
        if fixed_stop_jd is not None and t == fixed_stop:
            stop_checkpoint={"jd_tdb":fixed_stop_jd,"accepted_steps":total,"rhs_calls":evals,
                             "ordered_steps_sha256_f64le":step_digest.hexdigest(),
                             "ssb_icrf_au_aud":[np.format_float_scientific(v,unique=True) for v in y]}
        if progress is not None and (total%(64 if control is not None else 1024)==0 or t==end):
            progress((t-start_t)/(end-start_t))
    if previous_boundary is not None:
        unresolved.append({"epoch_jd":ephemeris_epoch,"offset_days":t-(ephemeris_epoch-epoch),"type":"boundary"})
    locator_comparison = {}
    if compare_event_locators:
        isolation_minima = [
            {**event,"minimum_km":event["distance_km"]}
            for event in isolated if event["direction"]=="minimum"
        ]
        locator_comparison["event_locator_comparison"] = {
            "common_propagation":True,
            "common_earth_queries":earth_queries-isolation_queries-scan_queries,
            "scan":{
                "seconds":scan_seconds, "earth_queries":scan_queries, "minima":found,
                "unresolved":unresolved,
            },
            "isolation":{
                "seconds":isolation_seconds, "earth_queries":isolation_queries, "roots":isolated,
                "minima":isolation_minima, "unresolved":isolation_unresolved, "stats":dict(isolation_stats),
            },
            **compare_minima(found,isolation_minima),
        }
        found, unresolved = isolation_minima, isolation_unresolved
    comparisons=[]
    missing_comparisons=[]
    for r in rows:
        if r["body"]!="Earth": continue
        if body=="Apophis" and not r["cd"].startswith(("2029-Apr-13","2036-Mar")): continue
        def minus_cad_days(v):
            if not local:
                return v["t_days_from_origin"]-float(D(r["jd"])-D(str(origin)))
            pair=v["time_tdb"]
            return float(D.from_float(pair["epoch_jd"])-D(r["jd"])+D.from_float(pair["offset_days"]))
        event=min(found,key=lambda v:abs(minus_cad_days(v)),default=None)
        if compare_event_locators and (event is None or abs(minus_cad_days(event))>1.):
            missing_comparisons.append(r["cd"])
            continue
        dt=minus_cad_days(event)*86400
        if abs(dt)>86400: raise RuntimeError(f"No detected encounter for {r['cd']}")
        ref=refs[r["cd"],"Earth"]
        correction=float(D.from_float(float(r["jd"]))-D(r["jd"]))*86400 if body=="Apophis" else 0.
        comparisons.append({**event,"date":r["cd"],"minus_CAD_km":event["minimum_km"]-float(r["dist"])*AU,
                            "minus_CAD_s":dt,"minus_independent_km":event["minimum_km"]-ref["km"],
                            "minus_independent_s":dt-ref["minus_CAD_s"]-correction})
    sun=model.ephem.get_particle("Sun",t-(ephemeris_epoch-epoch))
    xyz=np.asarray(y,dtype=float)-state(sun)
    c,si=math.cos(J2000_OBLIQUITY),math.sin(J2000_OBLIQUITY)
    for k in (0,3):
        yq,zq=xyz[k+1:k+3]
        xyz[k+1],xyz[k+2]=c*yq+si*zq,-si*yq+c*zq
    final=rebound.Particle(x=xyz[0],y=xyz[1],z=xyz[2],vx=xyz[3],vy=xyz[4],vz=xyz[5]).orbit(primary=rebound.Particle(m=sun.m),G=1.)
    if compare_event_locators:
        locator_comparison["missing_cad_comparisons"] = missing_comparisons
    if fixed_stop_jd is not None:
        locator_comparison["fixed_stop_jd_tdb"] = fixed_stop_jd
        locator_comparison["fixed_after_stop_days"] = fixed_after_stop_days
        locator_comparison["post_stop_step_cap_days"] = post_stop_step_cap_days
        locator_comparison["fixed_stop_checkpoint"] = stop_checkpoint
    if control is not None:
        locator_comparison["step_control"] = control.report()
    if step_profile_jd is not None:
        locator_comparison["step_profile"] = {
            "center_jd_tdb":step_profile_jd,
            "bin_reference":"accepted step midpoint in JD TDB",
            "h_days":dict(zip(("earlier_than_minus_7d","within_7d","within_3h","later_than_plus_7d"),
                              profile,strict=True)),
        }
    return dict(variable_step_cap_days=cap,fixed_after_switch_days=fixed,
                clock_mode=clock_mode,clock_epoch_jd=epoch,report_epoch_jd=origin,
                event_subdivisions=event_subdivisions,unresolved_event_brackets=unresolved,
                event_ephemeris_queries=earth_queries,
                ephemeris_epoch_rebases=rebases,max_abs_stage_clock_days=max_stage_clock_days,
                max_stage_addition_roundoff_bound_s=0.5*math.ulp(max_stage_clock_days)*86400,
                switch_jd=SWITCH if fixed else None,endpoint_jd_tdb=END[body],
                final_ssb_icrf_au_aud=y.astype(float).tolist(),
                final_heliocentric_osculating_eclipj2000=dict(a_au=final.a,e=final.e,
                    i_deg=np.rad2deg(final.inc),node_deg=np.rad2deg(final.Omega),peri_deg=np.rad2deg(final.omega),
                    M_deg=np.rad2deg(final.M)),
                accepted_steps=total,constant_segment_steps=fixed_n,rhs_calls=evals,rejected_steps=rejects,
                ordered_steps_sha256_f64le=step_digest.hexdigest(),
                step_histogram={str(h):n for h,n in sorted(durations.items())},iterations=rhs_hist,
                seconds=perf_counter()-tic,all_geocentric_minima=found,comparisons=comparisons,
                **locator_comparison)


def header(body,init,rule):
    sol,y,_,origin,_,_=init
    return {"body":body,"solution":sol.id,"epoch":sol.epoch,"origin_jd":origin,"a123":sol.nongrav(sol.mean),
            "initial_ssb_icrf_au_aud":y.tolist(),"native_analytic_check":analytic_native(rule),"long_double_significand_bits":int(np.finfo(np.longdouble).nmant+1),
            "stages":14,"endpoint_order":27,"iteration_tolerance_relative_acceleration":32*np.finfo(float).eps,
            "controller":"Reconstruction. Largest dyadic step <= 0.18 min(Sun,Earth relative distance/speed), capped; variable stages may halve on failed fixed-point convergence.",
            "switch_convention":"2028-11-25 00:00 TDB in two Apophis fixed-segment trials",
            "terminal_elements_axes":"Heliocentric ECLIPJ2000, solar GM, argument of perihelion and mean anomaly, common epoch.",
            "independent_reference":"Horizons geometric minimum" if body=="Eros" else "OSIRIS-APEX mission SPK minimum",
            "checksums":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (EROS if body=="Eros" else SRC,PLANETS,ASTEROIDS,BASE/"everhart27_native.c")},
            "runs":[]}


def run_nominal(body,*,variable_step_cap_days=8.,fixed_after_switch_days=None,progress=None,
                internal_origin_jd=None,clock_mode="baseline",event_subdivisions=None,compare_event_locators=False,
                fixed_stop_jd=None,fixed_after_stop_days=None,post_stop_step_cap_days=None,
                step_control=None,step_profile_jd=None):
    """One local nominal experiment with its metadata; no experiment archives are written."""
    if body not in END:
        raise ValueError("Supported nominal solutions: Eros or Apophis")
    if clock_mode not in ("baseline","local"):
        raise ValueError("Clock mode must be baseline or local")
    if event_subdivisions is not None and (not isinstance(event_subdivisions,int) or event_subdivisions<2):
        raise ValueError("Event subdivisions must be an integer of at least two")
    if not np.isfinite(variable_step_cap_days) or variable_step_cap_days<=0:
        raise ValueError("Step cap must be finite and positive")
    if fixed_after_switch_days is not None and (body!="Apophis" or not np.isfinite(fixed_after_switch_days) or fixed_after_switch_days<=0):
        raise ValueError("The fixed positive step after 2028-11-25 applies to Apophis only")
    rule=Rule()
    init=inputs(body)
    if internal_origin_jd is not None:
        if not math.isfinite(internal_origin_jd):
            raise ValueError("Internal time origin must be finite")
        # Preserve the identical physical six-vector generated at the SBDB epoch.
        init=(*init[:3],float(internal_origin_jd),*init[4:])
    report=header(body,init,rule)
    if compare_event_locators:
        for name in ("everhart27_run.py","everhart27_table.py","everhart27_events.py","everhart27_isolation.py"):
            report["checksums"][name]=hashlib.sha256((BASE/name).read_bytes()).hexdigest()
    if step_control is not None:
        report["controller"] += " Opt-in full versus two half steps with local physical discrepancy budgets."
        for name in ("everhart27_run.py","everhart27_adaptive.py"):
            report["checksums"][name]=hashlib.sha256((BASE/name).read_bytes()).hexdigest()
    report["runs"].append(run(body,init,rule,variable_step_cap_days,fixed_after_switch_days,
                              progress=progress,clock_mode=clock_mode,event_subdivisions=event_subdivisions,
                              compare_event_locators=compare_event_locators,fixed_stop_jd=fixed_stop_jd,
                              fixed_after_stop_days=fixed_after_stop_days,
                              post_stop_step_cap_days=post_stop_step_cap_days,
                              step_control=step_control,step_profile_jd=step_profile_jd))
    return report


def save_report(report,path):
    raw=json.dumps(report,indent=2,allow_nan=False)+"\n"
    tmp=None
    try:
        with NamedTemporaryFile(mode="w",dir=path.parent,prefix="everhart27_",suffix=".tmp",encoding="utf-8",delete=False) as handle:
            tmp=Path(handle.name)
            handle.write(raw)
        os.replace(tmp,path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def refinement(coarse,fine):
    if coarse["endpoint_jd_tdb"]!=fine["endpoint_jd_tdb"]:
        raise ValueError("Compare only common terminal epochs")
    key="final_heliocentric_osculating_eclipj2000"
    initial={k:coarse[key][k]-fine[key][k] for k in coarse[key]}
    delta={k:math.remainder(v,360.) if k.endswith("_deg") else v for k,v in initial.items()}
    ds=np.asarray(coarse["final_ssb_icrf_au_aud"])-np.asarray(fine["final_ssb_icrf_au_aud"])
    return {"sign":"coarser minus finer, shortest angular differences","terminal_jd_tdb":coarse["endpoint_jd_tdb"],
            "terminal_osculating_elements_delta":delta,"terminal_position_gap_km":float(np.linalg.norm(ds[:3])*AU),
            "terminal_velocity_gap_mm_s":float(np.linalg.norm(ds[3:])*AU*1e6/86400),
            "encounters":[{"date":a["date"],"minimum_distance_delta_km":a["minimum_km"]-b["minimum_km"],
                           "time_delta_s":a["minus_CAD_s"]-b["minus_CAD_s"]}
                           for a,b in zip(coarse["comparisons"],fine["comparisons"],strict=True)]}
