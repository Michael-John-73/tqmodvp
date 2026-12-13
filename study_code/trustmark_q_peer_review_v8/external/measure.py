"""We measure the independent generated positive-negative pairs on a local RTX 5080."""
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import json
import os
import sys
import time
import traceback
import msvcrt

import numpy as np
import torch
from prepare import HERE, ROOT, V7, REG, ROSTER, N, CONDITIONS, ARMS, prepare, obj, lines, sha
from gpu_observations import TraceReader, transform_image, targets, encode_positive, load_rgb_cuda_batch, pixel_hashes
from rules import apply_rules
from analyze import interval, csv_out, scipy_reference
from run_study import ARMS as V7_ARMS

PARTS = HERE / "parts"
START = datetime.now().astimezone()
MONO = time.monotonic()

def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    os.replace(tmp, path)

def echo(phase, done, total, tick):
    now = datetime.now().astimezone()
    elapsed = time.monotonic() - MONO
    eta = now + timedelta(seconds=(time.monotonic()-tick)*(total-done)/done) if done else None
    state = dict(phase=phase, done=done, total=total, start=START.isoformat(timespec="seconds"),
                 current=now.isoformat(timespec="seconds"), elapsed=round(elapsed,1),
                 estimated_completion=eta.isoformat(timespec="seconds") if eta else None)
    save(HERE/"progress.json", state)
    widths = int(24*done/total)
    eta_text = eta.strftime("%H:%M:%S") if eta else "--:--:--"
    print(f"\r{phase:19} [{'#'*widths}{'.'*(24-widths)}] {done:4}/{total}  now {now:%H:%M:%S}  elapsed {elapsed:.0f}s  finish {eta_text}   ",
          end="\n" if done == total else "", flush=True)

def edit(image, condition, seed):
    if condition != "crop825":
        return transform_image(image, condition, seed)
    height, width = image.shape[:2]
    h, w = max(1,round(height*33/40)), max(1,round(width*33/40))
    top, left = (height-h)//2, (width-w)//2
    return image[top:top+h, left:left+w].contiguous()

@torch.inference_mode()
def evaluate(reader, group, batch):
    ids = [r["source_id"] for r in group]
    target, _, seeds = targets(ids, reader.seed, CONDITIONS, reader.device)
    covers = load_rgb_cuda_batch(group, reader.device)
    samples = []
    for row, cover, bits in zip(group, covers, target, strict=True):
        positive = encode_positive(reader.backend, cover, bits, reader.decoder.ecc)
        for c in CONDITIONS:
            seed = seeds[row["source_id"], c]
            samples.extend([edit(cover,c,seed),edit(positive,c,seed)])
    f = reader._feature_chunks(samples, batch)
    packets = apply_rules(f["views"], f["correction_count"], f["soft_cost"], f["bits"])
    selected = torch.stack([packets[a] for a in ARMS], dim=1).reshape(len(group),len(CONDITIONS),2,len(ARMS),-1)
    accepted = selected[...,0].bool()
    exact = (selected[:,:,1,:,2:63] == target[:,None,None,:]).all(-1) & (selected[:,:,1,:,1] == 1) & accepted[:,:,1]
    outcome = accepted.to(torch.uint8)
    outcome[:,:,1] += exact.to(torch.uint8)
    return dict(ids=np.asarray(ids), target=target.cpu().numpy(),
                observed=np.asarray(pixel_hashes(samples)).reshape(len(group),len(CONDITIONS),2),
                outcomes=outcome.cpu().numpy(), returned=selected.cpu().numpy(),
                views=f["views"].reshape(len(group),len(CONDITIONS),2,4,77).cpu().numpy(),
                bits=np.packbits(f["bits"].reshape(len(group),len(CONDITIONS),2,4,100).cpu().numpy(),axis=-1),
                distances=f["correction_count"].reshape(len(group),len(CONDITIONS),2,4).cpu().numpy(),
                soft_cost=f["soft_cost"].reshape(len(group),len(CONDITIONS),2,4).cpu().numpy())

def safe_evaluate(reader, group, batch):
    try:
        return evaluate(reader,group,batch)
    except torch.OutOfMemoryError:
        if len(group) == 1:
            raise
    torch.cuda.empty_cache()
    mid = len(group)//2
    left, right = (safe_evaluate(reader,g,batch) for g in (group[:mid],group[mid:]))
    return {k:np.concatenate([v,right[k]]) for k,v in left.items()}

def check_previous(data):
    by_id = {sid:i for i,sid in enumerate(data["ids"])}
    cindex = {c:i for i,c in enumerate(CONDITIONS) if c != "crop825"}
    checked = 0
    for f in sorted((V7/"results/development").glob("part_*.npz")):
        with np.load(f,allow_pickle=False) as snap:
            sid, cond, pop = snap["sid"], snap["condition"], snap["population"]
            selected=[(k,by_id[s],cindex[c]) for k,(s,c,p) in enumerate(zip(sid,cond,pop,strict=True))
                      if s in by_id and c in cindex and p=="negative_generated"]
            if not selected:
                continue
            if sha(f) != obj(f.with_suffix(".json"))["digest"]:
                raise RuntimeError("Historical archive checksum mismatch")
            fields={k:snap[k] for k in ("observed","outcome","views","packet")}
            indices=[V7_ARMS.index(a) for a in ARMS]
            for k,i,c in selected:
                if (fields["observed"][k] != data["observed"][i,c,0] or
                    not np.array_equal(fields["outcome"][k,indices],data["outcomes"][i,c,0]) or
                    not np.array_equal(fields["views"][k],data["views"][i,c,0]) or
                    not np.array_equal(fields["packet"][k],data["bits"][i,c,0])):
                    raise ValueError(f"Historical four-view mismatch {i},{c}")
                checked += 1
    if checked != len(by_id)*len(cindex):
        raise ValueError("Missing registered preflight comparisons")
    return checked

def calibrate(reader):
    technical=[r for r in lines(V7/"development.jsonl") if r["population"]=="generated"][:54]
    safe_evaluate(reader, technical[:1], 64)
    best, peak, reference = defaultdict(list), {}, None
    initial = time.monotonic()
    for i,batch in enumerate((384,640,640,384)):
        echo("batch calibration",i,4,initial)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        got = safe_evaluate(reader, technical, batch)
        torch.cuda.synchronize()
        best[batch].append(time.monotonic()-tick)
        peak[batch]=max(peak.get(batch,0),torch.cuda.max_memory_reserved())
        if reference is None:
            checked=check_previous(got)
            reference=got
        else:
            for key in ("ids","observed","views","returned","outcomes","bits","distances","target"):
                if not np.array_equal(got[key],reference[key]):
                    raise RuntimeError(f"Development decision/input changed across GPU schedules: {key}")
    echo("batch calibration",4,4,initial)
    batch=min(best,key=lambda k:sum(best[k]))
    return dict(batch=batch, trials_seconds=best, peak_reserved_bytes=peak,
                equal_archived_negative_inputs=checked, paired_development_sources=len(technical),
                dose_selection="Lower mean full-path runtime in counterbalanced 384/640 development runs; identical sealed negative views/return and positive outcomes across all four schedules.",
                roster_sha256=sha(ROSTER), registration=sha(REG))

def summarize(paths, expected, registration):
    loaded = []
    for path in paths:
        receipt=obj(path.with_suffix(".json"))
        if sha(path)!=receipt["sha256"] or receipt["registration"] != registration:
            raise ValueError("Shard seal mismatch")
        with np.load(path,allow_pickle=False) as f:
            rows=f["ids"].tolist()
            outcomes=torch.from_numpy(f["outcomes"]).cuda()
            ret=torch.from_numpy(f["returned"]).cuda()
            payload=torch.from_numpy(f["target"]).cuda()
            decoded=ret[...,0].bool()
            rebuilt=decoded.to(torch.uint8)
            rebuilt[:,:,1] += (decoded[:,:,1] & (ret[:,:,1,:,1]==1)
                                & (ret[:,:,1,:,2:63]==payload[:,None,None,:]).all(-1))
            if not torch.equal(rebuilt,outcomes):
                raise RuntimeError("Independent scoring of recorded return failed")
            if rows != expected[len(loaded):len(loaded)+len(rows)]:
                raise ValueError("Shard IDs/order differ from sealed manifest")
            loaded.extend(rows)
            yield outcomes
    if loaded != expected:
        raise RuntimeError("Incomplete transfer panel")

def finish(paths, rows, registration):
    expected=[r["source_id"] for r in rows]
    tensor=torch.cat(list(summarize(paths,expected,registration)))
    if tensor.shape != (N,len(CONDITIONS),2,len(ARMS)):
        raise ValueError(f"Unexpected panel shape {tensor.shape}")
    counts=torch.stack([(tensor[:,:,0]==1).sum(0),(tensor[:,:,1]==1).sum(0),(tensor[:,:,1]==2).sum(0)],-1)
    alpha=.05/(counts.numel()*2)
    lower,upper=interval(counts.flatten(),N,alpha)
    lo_ref,hi_ref=scipy_reference("cp",[counts.flatten().cpu().tolist(),N,alpha])
    if max(np.max(np.abs(lower.cpu().numpy()-lo_ref)),np.max(np.abs(upper.cpu().numpy()-hi_ref)))>2e-10:
        raise RuntimeError("Independent exact interval check failed")
    lower,upper=lower.reshape_as(counts).cpu().tolist(),upper.reshape_as(counts).cpu().tolist()
    counts=counts.cpu().tolist()
    detailed=[]
    for c,condition in enumerate(CONDITIONS):
        for a,arm in enumerate(ARMS):
            k=counts[c][a]; lo,hi=lower[c][a],upper[c][a]
            passed=hi[0]<=.01 and hi[1]<=.01 and lo[2]>=.90
            failed=lo[0]>.01 or lo[1]>.01 or hi[2]<.90
            detailed.append(dict(condition=condition,arm=arm,n=N,FA=k[0],WM=k[1],ER=k[2],
                                 FA_low=lo[0],FA_high=hi[0],WM_low=lo[1],WM_high=hi[1],
                                 ER_low=lo[2],ER_high=hi[2],decision="PASS" if passed else "FAIL" if failed else "INCONCLUSIVE"))
    csv_out(HERE/"condition_results.csv",detailed)
    return detailed

def main():
    if not torch.cuda.is_available() or "5080" not in torch.cuda.get_device_name():
        raise RuntimeError("Local NVIDIA RTX 5080 required")
    print(f"start {START.isoformat(timespec='seconds')} ", flush=True)
    echo("roster seal",0,1,MONO)
    rows=prepare()
    registration=sha(REG)
    echo("roster seal",1,1,MONO)
    print("sealed fixed sample and registered study",registration,flush=True)
    PARTS.mkdir(exist_ok=True)
    reader=TraceReader()
    calpath=HERE/"batch_calibration.json"
    if calpath.exists():
        calibration=obj(calpath)
        if calibration["registration"]!=registration:
            raise RuntimeError("Calibrated different registration")
    else:
        calibration=calibrate(reader)
        save(calpath,calibration)
    batch=calibration["batch"]
    stride=64
    tick=time.monotonic()
    echo("new generated pairs",0,N,tick)
    paths=[]
    torch.cuda.reset_peak_memory_stats()
    for i in range(0,N,stride):
        path=PARTS/f"part_{i:04d}.npz"
        group=rows[i:i+stride]
        receipt=path.with_suffix(".json")
        if receipt.exists():
            r=obj(receipt)
            if r["sha256"]!=sha(path) or r["registration"]!=registration:
                raise RuntimeError("Resume failed validation")
        else:
            data=safe_evaluate(reader,group,batch)
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez(stream,**data)
            os.replace(path.with_suffix(".tmp"),path)
            save(receipt,dict(registration=registration,sha256=sha(path), sources=len(group)))
        paths.append(path)
        echo("new generated pairs",i+len(group),N,tick)
    detailed=finish(paths,rows,registration)
    save(HERE/"complete.json",dict(status="COMPLETE",registered=registration, originals=N, input_rows=N*12,
                                  arms=ARMS, conditions=CONDITIONS, rows=len(detailed), condition_results_sha256=sha(HERE/"condition_results.csv"),
                                  fixture_inputs_checked=calibration["equal_archived_negative_inputs"],
                                  new_study_reserved_bytes=torch.cuda.max_memory_reserved(), gpu=torch.cuda.get_device_name(),
                                  completed=datetime.now().astimezone().isoformat(timespec="seconds")))
    echo("complete",N,N,tick)
    print("finish",datetime.now().astimezone().isoformat(timespec="seconds"),flush=True)

if __name__ == "__main__":
    with (HERE/"worker.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            raise SystemExit("A transfer experiment is already active.")
        try:
            main()
        except Exception as exc:
            (HERE/"last_error.txt").write_text(traceback.format_exc(),encoding="utf-8")
            save(HERE/"progress.json",dict(phase="failed",error=str(exc),start=START.isoformat(),current=datetime.now().astimezone().isoformat()))
            raise
