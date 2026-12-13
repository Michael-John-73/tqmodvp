"""We compare success across retained crop sizes using the same marked generated originals."""
import csv
import itertools
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXT = HERE.parent / "external"
V7 = HERE.parents[1] / "trustmark_q_rule_study_v7"
sys.path.insert(0, str(V7))
from analyze import csv_out, digest, holm, interval, paired_p

PLAN = "Secondary analysis defined during capture before inspecting external outcomes; 2 fixed rules, 2 adjacent crop contrasts. Positive differences indicate loss as cropping increases. Exact paired McNemar-Holm family of four. 95% simultaneous conservative signed differences using CP marginals at .05/16 per tail. Eight exact-response patterns reported without significance testing."
ARMS = ("hard_only","joint_evidence")
CROPS = ("crop90","crop825","crop75")


@torch.inference_mode()
def main():
    start = datetime.now().astimezone()
    tick = time.monotonic()
    print(f"start {start.isoformat(timespec='seconds')}", flush=True)
    if "5080" not in torch.cuda.get_device_name():
        raise RuntimeError("Requires RTX 5080")
    reg = json.loads((EXT/"registration.json").read_text())
    reg_sha = digest(EXT/"registration.json")
    finish = json.loads((EXT/"complete.json").read_text())
    if finish["registered"] != reg_sha or digest(EXT/"condition_results.csv") != finish["condition_results_sha256"]:
        raise ValueError("External panel receipt changed")
    roster_file = EXT/"sources.jsonl"
    if digest(roster_file) != reg["source_sha256"]:
        raise ValueError("Cohort changed")
    roster = [json.loads(s)["source_id"] for s in roster_file.read_text().splitlines()]
    cases, ids = [], []
    files = sorted((EXT/"parts").glob("part_*.npz"))
    for j,f in enumerate(files,1):
        receipt = json.loads(f.with_suffix(".json").read_text())
        if receipt["registration"] != reg_sha or digest(f) != receipt["sha256"]:
            raise ValueError("Source archive mismatch")
        with np.load(f,allow_pickle=False) as z:
            ids.extend(z["ids"].tolist())
            cases.append(torch.as_tensor(z["outcomes"],device="cuda"))
        frac = j/(len(files)+1)
        now = datetime.now().astimezone()
        eta = now + timedelta(seconds=(time.monotonic()-tick)*(1-frac)/frac)
        print(f"\r[{'#'*int(frac*24):.<24}] {j}/{len(files)+1} now {now:%H:%M:%S} elapsed {time.monotonic()-tick:.1f}s ETA {eta:%H:%M:%S}    ",end="",flush=True)
    if ids != roster or len(set(ids)) != reg["n"]:
        raise ValueError("Panel membership differs from the frozen roster")
    outcomes = torch.cat(cases)[:,:,1,:]
    flags = (outcomes[:,[reg["conditions"].index(c) for c in CROPS]][:,:,[reg["arms"].index(a) for a in ARMS]] == 2)
    labels = (flags.long()*torch.tensor([4,2,1],device="cuda")[None,:,None]).sum(1)
    pat = torch.stack([torch.bincount(col,minlength=8) for col in labels.T]).tolist()
    n=len(ids)
    with (EXT/"condition_results.csv").open(encoding="utf-8-sig",newline="") as stream:
        ref={(r["condition"],r["arm"]):int(r["ER"]) for r in csv.DictReader(stream)}
    marg=flags.sum(0).tolist()
    if any(marg[c][a]!=ref[name,arm] for c,name in enumerate(CROPS) for a,arm in enumerate(ARMS)):
        raise AssertionError("Original marginal counts differ")
    lost=(flags[:,:2,:] & ~flags[:,1:,:]).sum(0).flatten()
    gained=(~flags[:,:2,:] & flags[:,1:,:]).sum(0).flatten()
    bounds=interval(torch.stack([lost,gained]),n,.05/16)
    lower,upper=[z.reshape(2,-1) for z in bounds]
    p=paired_p(lost,gained)
    results=torch.stack([lost,gained,(lost-gained).double()/n,lower[0]-upper[1],upper[0]-lower[1],p,holm(p)],1).tolist()
    rows=[]
    for (c,a),r in zip(itertools.product(range(2),range(2)),results,strict=True):
        rows.append(dict(arm=ARMS[a],from_crop=CROPS[c],to_crop=CROPS[c+1],n=n,lost=int(r[0]),gained=int(r[1]),
                         delta_drop=r[2],lower=r[3],upper=r[4],p=r[5],holm_p=r[6]))
    csv_out(HERE/"crop_pairs.csv",rows)
    csv_out(HERE/"patterns.csv",[dict(arm=arm,exact90_825_75=format(mask,'03b'),n=pat[i][mask]) for i,arm in enumerate(ARMS) for mask in range(8)])
    tmp=HERE/"receipt.tmp"
    tmp.write_text(json.dumps(dict(plan=PLAN,reg_sha256=reg_sha,analysis_sha256=digest(Path(__file__)),n=n,marginals_ok=True,
        completed=datetime.now().astimezone().isoformat(),outputs={p:digest(HERE/p) for p in ("crop_pairs.csv","patterns.csv")}),indent=2))
    os.replace(tmp,HERE/"receipt.json")
    print(f"\r[{'#'*24}] {len(files)+1}/{len(files)+1} finished {datetime.now():%H:%M:%S} elapsed {time.monotonic()-tick:.1f}s                    ")


if __name__ == "__main__":
    main()
