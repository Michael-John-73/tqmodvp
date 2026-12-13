"""We reanalyse the archived v7 records using paired originals within each population."""
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V7 = HERE.parents[1] / "trustmark_q_rule_study_v7"
sys.path.insert(0, str(V7))
from analyze import csv_out, digest, holm, interval, paired_p

SIX = ("clean", "jpeg85", "resize75", "rotate90", "crop90", "noise001")
ARMS = ("joint_evidence", "hard_only", "continue_schema")
PAIRS = ((0, 1), (0, 2), (1, 2))
ENDPOINTS = (("negative_natural", "FA"), ("negative_generated", "FA"),
             ("negative_other_watermark", "FA"), ("positive", "WM"), ("positive", "ER"))
SEAL = "a87b713c82b2677b813f158270b453bc8be4dab8f7eefaef2578e81cd857c90c"
TAIL = .05 / (30 * 4)
START = time.monotonic()
LAST = 0.


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def progress(done, total, stage, final=False):
    global LAST
    now_time = time.monotonic()
    if not final and done not in (0, total) and now_time - LAST < .8:
        return
    LAST = now_time
    now = datetime.now().astimezone()
    elapsed = now_time - START
    eta = now + timedelta(seconds=elapsed * (total-done) / max(1,done))
    slots = int(24*done/total)
    text = (f"[{'#'*slots}{'-'*(24-slots)}] {done}/{total} {stage}  "
            f"current {now:%H:%M:%S}  elapsed {elapsed:.1f}s  "
            f"ETA {eta.strftime('%H:%M:%S') if done else '--:--:--'}")
    print("\r" + text.ljust(114), end="\n" if final else "", flush=True)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def load_archive(contract, expected_hashes):
    manifest = V7 / "fresh.jsonl"
    check(digest(manifest) == contract["manifests"]["fresh"], "Fresh manifest hash mismatch")
    roster = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines()]
    source_ids = {r["source_id"] for r in roster}
    folder = V7 / "results" / "fresh"
    complete = read(folder / "complete.json")
    check(complete["registration"] == SEAL and len(source_ids) == len(roster) == complete["sources"],
          "Incomplete or duplicate source roster")
    conditions = contract["conditions"]
    check(len(conditions) == len(set(conditions)) == 16 and set(SIX) <= set(conditions),
          "Unexpected condition set")
    condition_id = {c: i for i, c in enumerate(conditions)}
    source_index, population_rows = {}, {}
    for pop in dict(ENDPOINTS):
        ids = [r["source_id"] for r in roster
               if ("negative_" + r["population"] == pop or (pop == "positive" and r["can_embed"]))]
        start = len(source_index)
        population_rows[pop] = slice(start, start + len(ids))
        source_index.update({(sid, pop): start+i for i, sid in enumerate(ids)})
    names = [f"part_{i:06d}.npz" for i in range(0,len(roster),32)]
    check(names == sorted(expected_hashes) == sorted(p.name for p in folder.glob("part_*.npz")),
          "Raw partitions do not match the sealed audit")
    keys, raw = [], []
    for packet_no, name in enumerate(names, 1):
        path = folder / name
        blob = path.read_bytes()
        sha = hashlib.sha256(blob).hexdigest()
        receipt = read(path.with_suffix(".json"))
        check(sha == receipt["digest"] == expected_hashes[name] and receipt["registration"] == SEAL,
              f"Broken partition seal: {name}")
        with np.load(io.BytesIO(blob), allow_pickle=False) as packet:
            ids, ps, cs = (packet[key].tolist() for key in ("sid", "population", "condition"))
            values = packet["outcome"]
        check(len(ids) == len(ps) == len(cs) == receipt["n"] and
              values.shape == (receipt["n"], len(contract["arms"])) and values.dtype == np.uint8,
              f"Invalid outcome array: {name}")
        # We handle strings, storage, and transfers on the host and calculate permutations and outcomes on CUDA.
        keys.append(np.fromiter((source_index[sid,pop]*len(conditions)+condition_id[c]
                                 for sid,pop,c in zip(ids,ps,cs)), dtype=np.int64, count=len(ids)))
        raw.append(values)
        progress(packet_no, len(names)+3, "sealed packet read")
    dev_key = torch.from_numpy(np.concatenate(keys)).to("cuda")
    dev_raw = torch.from_numpy(np.concatenate(raw)).to("cuda")
    sort_key, order = torch.sort(dev_key)
    total = len(source_index)*len(conditions)
    check(torch.equal(sort_key, torch.arange(total, device="cuda")), "Missing or duplicate source/condition")
    check(int(dev_raw.max()) <= 2, "Invalid raw outcome")
    dev_arms = torch.tensor([contract["arms"].index(a) for a in ARMS],device="cuda")
    outcomes = dev_raw.index_select(0,order).index_select(1,dev_arms).reshape(len(source_index),len(conditions),3)
    blocks = {p: outcomes[slc] for p,slc in population_rows.items()}
    check(all(not (x == 2).any().item() for p,x in blocks.items() if p != "positive"),
          "Correct returned payload on negative input")
    return blocks, conditions, len(names), len(dev_key)


def estimate(blocks, conditions):
    rows, gains, losses, illustrative = [], [], [], []
    for label, names in (("original6", SIX), ("all16", conditions)):
        cc = torch.tensor([conditions.index(c) for c in names], device="cuda")
        grouped = {p: block.index_select(1,cc) for p,block in blocks.items()}
        for pop, metric in ENDPOINTS:
            data = grouped[pop]
            good = (data == 2).all(1) if metric == "ER" else ~(data == 1).any(1)
            counts = good.sum(0)
            for a,b in PAIRS:
                g = (good[:,a] & ~good[:,b]).sum()
                l = (~good[:,a] & good[:,b]).sum()
                counts_event = counts if metric == "ER" else len(data)-counts
                rows.append(dict(family=label, population=pop, metric=metric, arm=ARMS[a], comparator=ARMS[b],
                                 n=len(data), a_events=int(counts_event[a]), b_events=int(counts_event[b])))
                gains.append(g)
                losses.append(l)
        # We assign equal weight to each original within a population and equal weight to each edit.
        # We compute expected utility from marginal rates while allowing dependence between edits.
        positive = grouped["positive"]
        er = (positive == 2).sum((0,1)).double()/(positive.shape[0]*positive.shape[1])
        wm = (positive == 1).sum((0,1)).double()/(positive.shape[0]*positive.shape[1])
        fa = torch.stack([(data == 1).sum((0,1)).double()/(data.shape[0]*data.shape[1])
                          for p,data in grouped.items() if p != "positive"]).mean(0)
        a,b=0,1
        delta_er, delta_wm, delta_fa = er[a]-er[b], wm[a]-wm[b], fa[a]-fa[b]
        for cost in (1,10,100):
            delta_positive = delta_er-cost*delta_wm
            neg_cost = cost*delta_fa
            total = delta_positive + neg_cost
            threshold = float(neg_cost/total) if total.item() > 0 and neg_cost.item() >= 0 and delta_positive.item() >= 0 else None
            for prevalence in (.01,.1,.5):
                change = prevalence*delta_positive-(1-prevalence)*neg_cost
                illustrative.append(dict(family=label, arm=ARMS[a], comparator=ARMS[b],
                                         error_cost=cost, positive_prevalence=prevalence,
                                         delta_ER=float(delta_er), delta_WM=float(delta_wm),
                                         delta_FA_three_equal_strata=float(delta_fa),
                                         delta_utility_per_10000=float(change*10000),
                                         break_even_positive_prevalence=threshold))
    g, l = torch.stack(gains), torch.stack(losses)
    p = paired_p(g,l)
    adj = holm(p)
    counts = torch.stack((g,l),1)
    nvec = torch.tensor([r["n"] for r in rows],device="cuda")
    diff, lower, upper = (g-l).double()/nvec, torch.zeros_like(p), torch.zeros_like(p)
    for n in sorted({r["n"] for r in rows}):
        keep = nvec == n
        k = counts[keep].flatten()
        lo, hi = interval(k,n,TAIL)
        lo, hi = lo.reshape(-1,2), hi.reshape(-1,2)
        lower[keep] = lo[:,0]-hi[:,1]
        upper[keep] = hi[:,0]-lo[:,1]
    results=torch.stack((g,l,diff,lower,upper,p,adj),dim=1).tolist()
    for row,(good,bad,point,lo,hi,praw,pholm) in zip(rows,results):
        check(lo-1e-12<=point<=hi+1e-12, "Interval missing point estimate")
        row.update(gains=int(good),losses=int(bad),favorable_difference=point,
                   simultaneous_lower=lo,simultaneous_upper=hi,exact_mcnemar_p=praw,holm_p=pholm)
    return rows,illustrative


def independent_audit(rows):
    audited = V7 / "results" / "source_risk.csv"
    paired = V7 / "results" / "source_risk_paired.csv"
    seal = read(V7 / "results" / "source_risk_audit.json")
    check(all(seal["tables"][p.name] == digest(p) for p in (audited,paired)), "Prior results seal mismatch")
    with audited.open(newline="",encoding="utf-8-sig") as f:
        marginal = {(r["family"],r["population"],r["metric"],r["arm"]):int(r["k"]) for r in csv.DictReader(f)}
    with paired.open(newline="",encoding="utf-8-sig") as f:
        duplicate = {(r["family"],r["population"],r["metric"],r["comparator"]):r for r in csv.DictReader(f)}
    for r in rows:
        prefix=(r["family"],r["population"],r["metric"])
        for name,events in (("arm","a_events"),("comparator","b_events")):
            check(marginal[(*prefix,r[name])]==r[events], "V7 independent source marginal mismatch")
        if r["arm"]=="joint_evidence" and r["comparator"]=="continue_schema":
            z=duplicate[(*prefix,r["comparator"])]
            check((r["gains"],r["losses"]) == (int(z["gains"]),int(z["losses"])), "Prior paired counts differ")
    code = """
import json,sys
from scipy.stats import beta,binomtest
data,alpha=json.load(sys.stdin)
p=[]
errors=[]
for r in data:
    n,g,l=r["n"],r["gains"],r["losses"]
    def bd(k):
        return (beta.ppf(alpha,k,n-k+1) if k else 0.,
                beta.isf(alpha,k+1,n-k) if k<n else 1.)
    gl,gu=bd(g)
    ll,lu=bd(l)
    v=binomtest(g,g+l,.5).pvalue if g+l else 1.
    p.append(v)
    errors.extend([abs(gl-lu-r["simultaneous_lower"]),abs(gu-ll-r["simultaneous_upper"]),abs(v-r["exact_mcnemar_p"])])
prev=0.
for i,j in enumerate(sorted(range(len(p)),key=lambda j:p[j])):
    prev=max(prev,min(1.,p[j]*(len(p)-i)))
    errors.append(abs(prev-data[j]["holm_p"]))
print(max(errors))
"""
    python = Path(r"C:\Python313\python.exe")
    ref = subprocess.run([str(python),"-B","-c",code],input=json.dumps([rows,TAIL]),text=True,
                         check=True,capture_output=True)
    error = float(ref.stdout.strip())
    check(error<1e-9,"SciPy validation discrepancy")
    return error


def main():
    plan=read(HERE/"plan.json")
    check(plan["analysis_sha256"]==digest(Path(__file__)) and plan["registration_sha256"]==SEAL,
          "Reviewer plan/source seal mismatch")
    check(torch.cuda.is_available() and "RTX 5080" in torch.cuda.get_device_name(), "Local RTX 5080 required")
    output=HERE/"results"
    output.mkdir(exist_ok=True)
    print("PowerShell command > & '"+sys.executable+"' -B -u '"+str(Path(__file__).resolve())+"'",flush=True)
    print(f"Start {datetime.now().astimezone().isoformat(timespec='seconds')} | {torch.cuda.get_device_name()}",flush=True)
    torch.cuda.reset_peak_memory_stats()
    free_before,total_mem=torch.cuda.mem_get_info()
    parent=V7/"results"
    reg=parent/"registration.json"
    check(digest(reg)==SEAL, "v7 parent registration changed")
    seal=read(parent/"source_risk_audit.json")
    check(seal["registration"] == SEAL and seal["status"] == "PASS", "v7 source risk not verified")
    blocks,conditions,part_count,observations=load_archive(read(reg)["contract"],seal["parts"])
    progress(part_count+1, part_count+3,"paired CUDA effects")
    rows,cost=estimate(blocks,conditions)
    check(len(rows)==30 and len(cost)==18, "Unexpected analysis family")
    progress(part_count+2,part_count+3,"independent audit")
    err=independent_audit(rows)
    csv_out(output/"paired_effects.csv",rows)
    csv_out(output/"utility_sensitivity.csv",cost)
    torch.cuda.synchronize()
    receipt=dict(status="PASS",phase="post hoc on previously inspected v7 fresh cohort",
                 plan_sha256=digest(HERE/"plan.json"),registration_sha256=SEAL,
                 rechecked_partitions=part_count,observations=observations,
                 device=torch.cuda.get_device_name(),device_total_bytes=total_mem,free_before_bytes=free_before,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                 sources_by_population={p:len(x) for p,x in blocks.items()},simultaneous_tail_alpha=TAIL,
                 effects=len(rows),holm_tests=len(rows),both_sided_directions=120,
                 posterior_selection_limitation=plan["scope"],
                 independent_scipy_max_absolute_error=err,
                 results_sha256={p:digest(output/p) for p in ("paired_effects.csv","utility_sensitivity.csv")},
                 finished=datetime.now().astimezone().isoformat(),elapsed_s=time.monotonic()-START)
    write_json(output/"receipt.json",receipt)
    progress(part_count+3,part_count+3,"COMPLETE PASS",True)
    print("Completed "+receipt["finished"],flush=True)


if __name__=="__main__":
    main()
