"""We independently recount the sealed transfer packets on the CPU to check the paired results."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent

def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()

def main():
    complete=json.loads((HERE/"complete.json").read_text(encoding="utf-8"))
    if complete["status"]!="COMPLETE" or complete["registered"]!=digest(HERE/"registration.json"):
        raise RuntimeError("Experiment not complete or registration changed")
    roster=[json.loads(line)["source_id"] for line in (HERE/"sources.jsonl").read_text(encoding="utf-8").splitlines()]
    arms=complete["arms"]
    left,right=arms.index("hard_only"),arms.index("joint_evidence")
    conditions=complete["conditions"]
    outcome_mismatch=np.zeros(len(conditions),dtype=np.int64)
    packet_mismatch=np.zeros_like(outcome_mismatch)
    ids=[]
    for part in sorted((HERE/"parts").glob("part_*.npz")):
        receipt=json.loads(part.with_suffix(".json").read_text(encoding="utf-8"))
        if receipt["registration"]!=complete["registered"] or receipt["sha256"]!=digest(part):
            raise RuntimeError(f"Shard changed: {part.name}")
        with np.load(part,allow_pickle=False) as data:
            ids.extend(data["ids"].tolist())
            outcome=data["outcomes"]
            packets=data["returned"]
            outcome_mismatch+=(outcome[...,left]!=outcome[...,right]).sum((0,2))
            packet_mismatch+=(packets[...,left,:]!=packets[...,right,:]).any(-1).sum((0,2))
    if ids!=roster or len(set(ids))!=complete["originals"] or digest(HERE/"condition_results.csv")!=complete["condition_results_sha256"]:
        raise ValueError("Roster or published aggregate changed")
    checked=len(ids)*len(conditions)*2
    if checked!=complete["input_rows"]:
        raise RuntimeError("Mismatch in input count")
    result=dict(check="Independent read-only source/packet comparison on CPU after CUDA sign-off.",
                registered=complete["registered"], script_sha256=digest(Path(__file__)),
                conditions=conditions, original_count=len(ids),inputs=checked,
                denominator_per_condition=len(ids)*2,
                hard_vs_joint_category_discordance=outcome_mismatch.tolist(),
                hard_vs_joint_full_packet_discordance=packet_mismatch.tolist(),
                condition_results_sha256=complete["condition_results_sha256"])
    out=HERE/"paired_return_audit.json"
    text=json.dumps(result,indent=2)+"\n"
    if out.exists() and out.read_text(encoding="utf-8")!=text:
        raise RuntimeError("Earlier paired audit differs")
    if not out.exists():
        temp=out.with_suffix(".tmp")
        temp.write_text(text,encoding="utf-8")
        os.replace(temp,out)
    print(json.dumps(result))

if __name__=="__main__":
    main()
