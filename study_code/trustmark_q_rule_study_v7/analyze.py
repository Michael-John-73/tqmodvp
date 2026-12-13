"""We compute fixed-denominator event counts, exact intervals, and paired comparisons on the device."""

import csv
import hashlib
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from collections import Counter
from pathlib import Path

import numpy as np
import torch


POPS = ("negative_natural", "negative_generated", "negative_other_watermark", "positive")
METRICS = (("negative_natural", "FA"), ("negative_generated", "FA"),
           ("negative_other_watermark", "FA"), ("positive", "WM"), ("positive", "ER"))
DEVICE = "cuda"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_out(path, rows):
    tmp = path.with_suffix(".tmp")
    if not rows:
        raise ValueError(f"Empty table: {path}")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def interval(k, n, alpha):
    # We invert both exact binomial tails for each distinct event count.
    uq, inv = torch.unique(k, return_inverse=True)
    kcol = uq.double().reshape(-1, 1)
    j = torch.arange(n + 1, device=DEVICE, dtype=torch.float64)[None, :]
    logcomb = torch.lgamma(torch.tensor(float(n + 1), device=DEVICE, dtype=torch.float64)) - torch.lgamma(j + 1) - torch.lgamma(n - j + 1)
    bounds = []
    for upper in (False, True):
        mask = j <= kcol if upper else j >= kcol
        lo = torch.zeros_like(kcol)
        hi = torch.ones_like(kcol)
        for _ in range(52):
            p = (lo + hi) * .5
            mass = logcomb + j * torch.log(p) + (n-j) * torch.log1p(-p)
            tail = torch.logsumexp(mass.masked_fill(~mask, -torch.inf), dim=1, keepdim=True)
            move = tail > np.log(alpha) if upper else tail < np.log(alpha)
            lo, hi = torch.where(move, p, lo), torch.where(move, hi, p)
        z = ((lo + hi) * .5).flatten()
        z = torch.where(uq == n, 1., z) if upper else torch.where(uq == 0, 0., z)
        bounds.append(z[inv])
    return bounds


def paired_p(gain, loss):
    total = (gain + loss).double().reshape(-1, 1)
    small = torch.minimum(gain, loss).reshape(-1, 1)
    j = torch.arange(int(total.max().item()) + 1, dtype=torch.float64, device=DEVICE)[None, :]
    lg = torch.lgamma(total + 1) - torch.lgamma(j + 1) - torch.lgamma((total-j).clamp_min(0) + 1) - total * np.log(2.)
    logcdf = torch.logsumexp(lg.masked_fill(j > small, -torch.inf), dim=1)
    return (2 * logcdf.exp()).clamp_max(1.)


def holm(p):
    values, perm = torch.sort(p, stable=True)
    factors = torch.arange(len(p), 0, -1, device=DEVICE)
    adjusted = torch.cummax(values * factors, dim=0).values.clamp_max(1.)
    out = torch.empty_like(adjusted)
    out[perm] = adjusted
    return out


def check_holm(raw):
    # We use independent host arithmetic and stable ordering for the final audit.
    ix = np.argsort(raw, kind="stable")
    p = np.minimum(1., np.maximum.accumulate(np.array(raw)[ix] * np.arange(len(ix),0,-1)))
    return p[np.argsort(ix)]


def scipy_reference(task, data):
    # We run the CUDA measurement and independent CPU check in separate interpreters.
    # We use the reference interpreter for the SciPy calculation.
    executable = sys.executable if find_spec("scipy") is not None else r"C:\Python313\python.exe"
    verify = """
import json, sys
import numpy as np
from scipy.stats import beta, binomtest
task, data = json.load(sys.stdin)
if task == "cp":
    values,n,alpha = data
    k = np.array(values)
    low = np.where(k==0,0.,beta.ppf(alpha,k,n-k+1))
    high = np.where(k==n,1.,beta.isf(alpha,k+1,n-k))
    result = [low.tolist(),high.tolist()]
else:
    result = [binomtest(g,g+l,.5).pvalue if g+l else 1. for g,l in zip(*data)]
json.dump(result,sys.stdout,allow_nan=False)
"""
    proc = subprocess.run([executable,"-B","-I","-c",verify], input=json.dumps([task,data]),
                          capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def nominal_status(low, high, metric):
    if metric == "ER":
        return "PASS" if low >= .90 else "FAIL" if high < .90 else "INCONCLUSIVE"
    return "PASS" if high <= .01 else "FAIL" if low > .01 else "INCONCLUSIVE"


def report(out, allrows, arms, conditions, primary, comparators):
    out = Path(out)
    reg = digest(out / "registration.json")
    arms, conditions = list(arms), list(conditions)
    A, C, P = len(arms), len(conditions), len(POPS)
    family = 2 * A * C * len(METRICS)
    alpha = .05 / family
    arm_ix = arms.index(primary)
    cond_ix = {c:i for i,c in enumerate(conditions)}
    metric_rows, paired_rows, joint_rows, transition_rows, external_rows = [], [], [], [], []
    summary = {"primary":primary, "comparators":list(comparators), "simultaneous_directions":family,
               "single_tail_alpha":alpha, "paired_tests_per_phase":len(comparators)*C*len(METRICS),
               "registration_sha256":reg, "phases":{}}
    for phase, roster in allrows.items():
        path = out / phase
        done = json.loads((path/"complete.json").read_text())
        if done["registration"] != reg or done["sources"] != len(roster):
            raise ValueError(f"Incomplete {phase}")
        expected = {r["source_id"]:r for r in roster}
        if len(expected) != len(roster):
            raise ValueError("Duplicate original")
        ext = phase == "external_generated"
        strata = sorted({(r["origin"],r["prompt_family"]) for r in roster}) if ext else []
        extcounts = torch.zeros((max(1,len(strata))*C, A),device=DEVICE,dtype=torch.long)
        extn = torch.zeros(max(1,len(strata))*C, device=DEVICE,dtype=torch.long)
        # We store outcomes b and p for comparator a and the primary rule within group g.
        transition = torch.zeros((C*P,A*9),device=DEVICE,dtype=torch.long)
        ref_counts = np.zeros((C*P,A,3,3), dtype=np.int64)
        sources = Counter()
        for row in roster:
            sources["negative_" + row["population"]] += 1
            if row["can_embed"]:
                sources["positive"] += 1
        parts = sorted(path.glob("part_*.npz"))
        expected_names = [f"part_{i:06d}.npz" for i in range(0,len(roster),32)]
        if [p.name for p in parts] != expected_names:
            raise ValueError(f"Part membership mismatch for {phase}")
        for i, part in enumerate(parts):
            receipt = json.loads(part.with_suffix(".json").read_text())
            if receipt["registration"] != reg or receipt["digest"] != digest(part):
                raise ValueError(f"Integrity check failed for {part.name}")
            with np.load(part, allow_pickle=False) as z:
                sid = z["sid"].tolist()
                cond = z["condition"].tolist()
                pops = z["population"].tolist()
                host_y = z["outcome"]
            want = {(r["source_id"], c, pop) for r in roster[32*i:32*(i+1)] for c in conditions
                    for pop in (["negative_"+r["population"],"positive"] if r["can_embed"] else ["negative_"+r["population"]])}
            if len(want)!=len(sid) or set(zip(sid,cond,pops))!=want or int(receipt["n"])!=len(sid):
                raise ValueError(f"Observation denominator mismatch in {part.name}")
            if host_y.shape != (len(sid),A) or not np.isin(host_y,(0,1,2)).all() or np.any(host_y[np.array(pops)!="positive"]==2):
                raise ValueError("Invalid outcome array")
            grp = np.asarray([cond_ix[c]*P+POPS.index(pop) for c,pop in zip(cond,pops)],dtype=np.int64)
            g = torch.as_tensor(grp,device=DEVICE)
            y = torch.as_tensor(host_y,device=DEVICE,dtype=torch.long)
            pair = 3*y + y[:,arm_ix,None]
            ai = torch.arange(A,device=DEVICE)
            code = ((g[:,None]*A+ai[None,:])*9+pair).flatten()
            transition += torch.bincount(code,minlength=C*P*A*9).reshape(C*P,A*9)
            # We count the archived categorical endpoints separately on the host.
            # We include all nine cells of the outcome transition table in that audit.
            for a in range(A):
                packed = grp*9 + 3*host_y[:,a].astype(np.int64) + host_y[:,arm_ix]
                ref_counts[:,a] += np.bincount(packed, minlength=C*P*9).reshape(C*P,3,3)
            if ext:
                group = torch.tensor([strata.index((expected[s]["origin"],expected[s]["prompt_family"]))*C+cond_ix[c]
                                      for s,c in zip(sid,cond)], device=DEVICE)
                extcounts.index_add_(0,group,(y==1).long())
                extn.index_add_(0,group,torch.ones_like(group))
        t = transition.reshape(C,P,A,3,3)
        host = t.cpu().numpy()
        if not np.array_equal(host,ref_counts.reshape(C,P,A,3,3)):
            raise AssertionError("Independent event recount disagrees")
        for pp, pop in enumerate(POPS):
            if not np.all(host[:,pp].sum(axis=(-1,-2))==sources[pop]):
                raise AssertionError("Per-cell source count diverges from independent roster")
        if ext:
            for ix,(origin,theme) in enumerate(strata):
                for c,condition in enumerate(conditions):
                    n = int(extn[ix*C+c].item())
                    for a,name in enumerate(arms):
                        k = int(extcounts[ix*C+c,a].item())
                        external_rows.append(dict(origin=origin,prompt_family=theme,condition=condition,
                                                  arm=name,fa=k,n=n,rate=k/n))
            summary["phases"][phase] = dict(originals=len(roster),status="DESCRIPTIVE",origin_families=len(strata))
            continue
        states = {}
        gains, losses, p_keys = [], [], []
        maxerr = 0.
        for m,(pop,metric) in enumerate(METRICS):
            n = sources[pop]
            if n<=0:
                raise ValueError(f"No {pop} originals in {phase}")
            index = 2 if metric=="ER" else 1
            cells = t[:,POPS.index(pop)]  # We index the tensor by condition, arm, comparator outcome, and primary outcome.
            k = cells[:,:,index,:].sum(-1)
            lo,hi = interval(k,n,alpha)
            ks,ls,us = (value.cpu().numpy() for value in (k,lo,hi))
            ref_lo,ref_hi = np.array(scipy_reference("cp",[ks.tolist(),n,alpha]))
            maxerr=max(maxerr,float(np.abs(ls-ref_lo).max()),float(np.abs(us-ref_hi).max()))
            if not (np.allclose(ls,ref_lo,rtol=0,atol=1e-9) and np.allclose(us,ref_hi,rtol=0,atol=1e-9)):
                raise AssertionError("GPU/SciPy Clopper-Pearson mismatch")
            for c,cond in enumerate(conditions):
                for a,name in enumerate(arms):
                    count,low,high=int(ks[c,a]),float(ls[c,a]),float(us[c,a])
                    status=nominal_status(low,high,metric)
                    if status!=nominal_status(ref_lo[c,a],ref_hi[c,a],metric):
                        raise AssertionError("Independent confidence-bound status mismatch")
                    states.setdefault((name,cond),[]).append(status)
                    metric_rows.append(dict(phase=phase,condition=cond,arm=name,population=pop,metric=metric,
                                            k=count,n=n,estimate=count/n,lower=low,upper=high,status=status))
            for anchor in comparators:
                ix = arms.index(anchor)
                peer_event = cells[:,ix,index,:].sum(-1)-cells[:,ix,index,index]
                primary_event = cells[:,ix,:,index].sum(-1)-cells[:,ix,index,index]
                g,l=(primary_event,peer_event) if metric=="ER" else (peer_event,primary_event)
                gains.append(g)
                losses.append(l)
                p_keys.extend((metric,pop,anchor,cond,n) for cond in conditions)
        gain,loss = torch.cat(gains),torch.cat(losses)
        raw = paired_p(gain,loss)
        adj = holm(raw)
        gg,ll,rr,aa = (v.cpu().numpy() for v in (gain,loss,raw,adj))
        scipy_p = scipy_reference("paired",[gg.tolist(),ll.tolist()])
        ref_adj = check_holm(scipy_p)
        if not np.allclose(rr,scipy_p,atol=1e-9,rtol=1e-9) or not np.allclose(aa,ref_adj,atol=1e-9,rtol=1e-9):
            raise AssertionError("GPU/SciPy exact paired test or Holm mismatch")
        for (metric,pop,anchor,cond,n),g,l,p,h,check in zip(p_keys,gg,ll,rr,aa,ref_adj):
            if (h<=.05)!=(check<=.05):
                raise AssertionError("Paired decision mismatch")
            paired_rows.append(dict(phase=phase,anchor=anchor,condition=cond,population=pop,metric=metric,
                                    n=n,gains=int(g),losses=int(l),favorable_rate_difference=(int(g)-int(l))/n,
                                    exact_p=float(p),holm_p=float(h),direction=("improved" if g>l else "worsened")
                                    if h<=.05 else "undetermined"))
        for (name,cond),labels in states.items():
            status = "FAIL" if "FAIL" in labels else "INCONCLUSIVE" if "INCONCLUSIVE" in labels else "PASS"
            joint_rows.append(dict(phase=phase,arm=name,condition=cond,pass_cells=labels.count("PASS"),
                                   inconclusive_cells=labels.count("INCONCLUSIVE"),fail_cells=labels.count("FAIL"),joint=status))
        for c,cond in enumerate(conditions):
            for pp,pop in enumerate(POPS):
                for a,name in enumerate(arms):
                    for before in range(3):
                        for after in range(3):
                            transition_rows.append(dict(phase=phase,condition=cond,population=pop,comparator=name,
                                primary=primary,comparator_outcome=before,primary_outcome=after,n=int(host[c,pp,a,before,after])))
        totals = {row["condition"]:row["joint"] for row in joint_rows if row["phase"]==phase and row["arm"]==primary}
        summary["phases"][phase] = dict(originals=len(roster),sources=dict(sources),primary_joint=totals,
                scope="confirmatory" if phase=="fresh" else "exploratory development",
                interval_cells=A*C*len(METRICS),verified_paired_tests=len(p_keys),
                max_abs_interval_error=maxerr,paired_decisions=dict(Counter(r["direction"] for r in paired_rows if r["phase"]==phase)))
    csv_out(out/"phase_metrics.csv",metric_rows)
    csv_out(out/"paired.csv",paired_rows)
    csv_out(out/"joint_status.csv",joint_rows)
    csv_out(out/"ablation_transitions.csv",transition_rows)
    if external_rows:
        csv_out(out/"external_generated.csv",external_rows)
    summary["audit"] = "PASS"
    summary["outcome_coding"] = "0 reject; 1 FA if negative or WM if positive; 2 exact"
    tmp=out/"summary.tmp"
    tmp.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    os.replace(tmp,out/"summary.json")
    return summary
