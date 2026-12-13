"""We compare fixed Hamming radii on archived Q observations in a post hoc analysis."""
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V7 = HERE.parents[1] / "trustmark_q_rule_study_v7"
ARCHIVE = V7 / "results"
sys.path.insert(0, str(V7))
from analyze import METRICS, POPS, csv_out, digest, interval, nominal_status

RADII = tuple(range(6))
DIRECTIONS = 1920
FIELDS = ("views", "distance", "expected")
START = datetime.now().astimezone()
TICK = time.monotonic()


def progress(done, total, stage, final=False):
    now = datetime.now().astimezone()
    elapsed = time.monotonic() - TICK
    eta = (now + timedelta(seconds=elapsed * (total - done) / done)).strftime("%H:%M:%S") if done else "--:--:--"
    filled = int(26 * done / total)
    print(f"\r[{'#' * filled}{'.' * (26 - filled)}] {done}/{total} {stage:<12} "
          f"start {START:%H:%M:%S} now {now:%H:%M:%S} elapsed {elapsed:.1f}s ETA {eta}   ",
          end="\n" if final else "", flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_part(job, reg_hash, conditions, hard_index):
    part, sources = job
    receipt = read_json(part.with_suffix(".json"))
    if receipt["digest"] != digest(part) or receipt["registration"] != reg_hash:
        raise ValueError(f"Broken receipt: {part}")
    expected_keys = {(r["source_id"], c, p) for r in sources for c in conditions
                     for p in (("negative_" + r["population"], "positive") if r["can_embed"]
                               else ("negative_" + r["population"],))}
    with np.load(part, allow_pickle=False) as data:
        keys = list(zip(data["sid"].tolist(), data["condition"].tolist(), data["population"].tolist()))
        if set(keys) != expected_keys or len(keys) != len(expected_keys) or len(keys) != receipt["n"]:
            raise ValueError(f"Incorrect observation membership: {part}")
        groups = np.fromiter((conditions.index(c) * len(POPS) + POPS.index(p) for _, c, p in keys),
                             dtype=np.int64, count=len(keys))
        return tuple(data[k] for k in FIELDS) + (groups, data["outcome"][:, hard_index])


def select_messages(views, distances):
    # We pack 61 payload bits losslessly into int64 and compute eligibility before consulting truth.
    weights = 1 << torch.arange(61, device="cuda", dtype=torch.int64)
    ids = (views[:, :, 2:63].long() * weights).sum(-1)
    valid = (views[:, :, 0] == 1) & (views[:, :, 1] == 1)
    cuts = torch.arange(6, device="cuda", dtype=distances.dtype)
    ok = valid[:, None, :] & (distances[:, None, :] <= cuts[None, :, None])
    first = ok.to(torch.uint8).argmax(2)
    reported = ids.gather(1, first)
    conflict = (ok & (ids[:, None, :] != reported[:, :, None])).any(2)
    return reported, ok.any(2) & ~conflict, weights


@torch.inference_mode()
def run():
    if not torch.cuda.is_available() or "5080" not in torch.cuda.get_device_name():
        raise RuntimeError("RTX 5080 CUDA required")
    torch.cuda.reset_peak_memory_stats()
    regfile = ARCHIVE / "registration.json"
    reg_hash = digest(regfile)
    contract = read_json(regfile)["contract"]
    phase = ARCHIVE / "fresh"
    roster_file = V7 / "fresh.jsonl"
    marker = read_json(phase / "complete.json")
    if reg_hash != marker["registration"] or digest(roster_file) != contract["manifests"]["fresh"]:
        raise ValueError("Frozen input mismatch")
    if read_json(ARCHIVE / "summary.json")["audit"] != "PASS":
        raise ValueError("Incomplete primary analysis")
    roster = [json.loads(line) for line in roster_file.read_text(encoding="utf-8-sig").splitlines()]
    if len(roster) != marker["sources"] or len({r["source_id"] for r in roster}) != len(roster):
        raise ValueError("Original count or identity failed")
    conditions = contract["conditions"]
    hard_index = contract["arms"].index("hard_only")
    jobs = [(phase / f"part_{i:06d}.npz", roster[i:i+32]) for i in range(0, len(roster), 32)]
    if [p for p, _ in jobs] != sorted(phase.glob("part_*.npz")):
        raise ValueError("Archive membership changed")
    parts = []
    total = len(jobs) + 3
    progress(0, total, "read")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, part in enumerate(pool.map(lambda j: load_part(j, reg_hash, conditions, hard_index), jobs), 1):
            parts.append(part)
            if i % 16 == 0:
                progress(i, total, "read")
    inputs = [np.concatenate(series) for series in zip(*parts)]
    del parts
    row_count = len(inputs[3])
    free, capacity = torch.cuda.mem_get_info()
    # We estimate per-row workspace conservatively for the int64 products, masks, and histogram buffers.
    batch = min(row_count, int(max(0, free - 768 * 1024**2) // 12288))
    if batch < 1:
        raise RuntimeError("Insufficient free dedicated memory")
    strata_count = len(conditions) * len(POPS)
    cnt = torch.zeros((strata_count, 6, 3), dtype=torch.int64, device="cuda")
    mismatch = torch.zeros((), dtype=torch.int64, device="cuda")
    rix = torch.arange(6, device="cuda")
    for start in range(0, row_count, batch):
        sl = slice(start, start + batch)
        views, distance, expected, groups, audit = [torch.as_tensor(x[sl], device="cuda") for x in inputs]
        reported, keep, weights = select_messages(views, distance)
        truth = (expected.long() * weights).sum(1)
        positive = groups.remainder(len(POPS)) == POPS.index("positive")
        correct = positive[:, None] & (reported == truth[:, None])
        outcomes = keep.byte() * (1 + correct.byte())
        mismatch += (outcomes[:, 3] != audit).sum()
        ix = (groups[:, None] * 6 + rix) * 3 + outcomes
        cnt += torch.bincount(ix.flatten(), minlength=cnt.numel()).reshape_as(cnt)
    differences = mismatch.item()
    if differences:
        raise AssertionError(f"Radius 3 disagrees in {differences} archived outcomes")
    progress(len(jobs) + 1, total, "CUDA bounds")
    sizes = Counter("negative_" + r["population"] for r in roster)
    sizes["positive"] = sum(r["can_embed"] for r in roster)
    per_metric = []
    states = {(c, radius): [] for c in conditions for radius in RADII}
    alpha = .05 / DIRECTIONS
    for pop, metric in METRICS:
        counts = cnt.view(len(conditions), len(POPS), 6, 3)[:, POPS.index(pop)]
        if not torch.all(counts.sum(2) == sizes[pop]).item():
            raise AssertionError(f"Incorrect per-source denominator for {pop}")
        observed = counts[:, :, 2 if metric == "ER" else 1]
        low, high = interval(observed.flatten(), sizes[pop], alpha)
        ks = observed.cpu().tolist()
        ls, us = low.reshape_as(observed).cpu().tolist(), high.reshape_as(observed).cpu().tolist()
        for i, condition in enumerate(conditions):
            for radius in RADII:
                l, u = ls[i][radius], us[i][radius]
                decision = nominal_status(l, u, metric)
                states[condition, radius].append(decision)
                per_metric.append(dict(condition=condition, radius=radius, population=pop, metric=metric,
                                       k=ks[i][radius], n=sizes[pop], lower=l, upper=u, status=decision))
    with (ARCHIVE / "phase_metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        reference = {(r["condition"], r["population"], r["metric"]):r for r in csv.DictReader(f)
                     if r["phase"] == "fresh" and r["arm"] == "hard_only"}
    audit_cells = [r for r in per_metric if r["radius"] == 3]
    if len(reference) != len(audit_cells):
        raise AssertionError("Lost registered cells")
    for r in audit_cells:
        prev = reference[r["condition"], r["population"], r["metric"]]
        if (int(prev["k"]) != r["k"] or int(prev["n"]) != r["n"] or prev["status"] != r["status"]
                or max(abs(float(prev[k]) - r[k]) for k in ("lower", "upper")) > 1e-9):
            raise AssertionError(f"Registered radius 3 reference changed: {r}")
    progress(len(jobs) + 2, total, "save")
    grid = []
    for (condition, radius), values in states.items():
        status = "FAIL" if "FAIL" in values else "PASS" if all(v == "PASS" for v in values) else "INCONCLUSIVE"
        grid.append(dict(condition=condition, radius=radius, status=status))
    csv_out(HERE / "radius_metrics.csv", per_metric)
    csv_out(HERE / "radius_map.csv", grid)
    receipt = dict(design="exploratory_replay_on_previously_opened_v7_fresh", source_count=len(roster),
                   rows=row_count, alpha_per_tail=alpha, directions=DIRECTIONS, repeated_r3_cells=len(audit_cells),
                   radius3_outcome_mismatch=differences, registration_sha256=reg_hash,
                   code_sha256=digest(Path(__file__)), gpu=torch.cuda.get_device_name(), rows_per_batch=batch,
                   free_at_start=free, capacity=capacity, peak_reserved=torch.cuda.max_memory_reserved(),
                   elapsed_sec=round(time.monotonic()-TICK, 3),
                   statuses={r:dict(Counter(x["status"] for x in grid if x["radius"] == r)) for r in RADII},
                   outputs={p:digest(HERE/p) for p in ("radius_metrics.csv","radius_map.csv")})
    tmp = HERE / "radius_receipt.tmp"
    tmp.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    os.replace(tmp, HERE/"radius_receipt.json")
    progress(total, total, "complete", final=True)
    print(json.dumps(receipt["statuses"]), flush=True)


if __name__ == "__main__":
    run()
