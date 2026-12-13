"""We replay archived observations to diagnose the frozen v9 comparison after the registered analysis."""
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORK = STUDY / "work"
ARCHIVE = WORK / "observations" / "test"
sys.path.insert(0, str(STUDY))
import decisions as receiver


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def progress(done, total, begin):
    elapsed = time.monotonic() - begin
    now = datetime.now().astimezone()
    remaining = elapsed * (total - done) / done if done else None
    eta = datetime.fromtimestamp(now.timestamp() + remaining).strftime("%H:%M:%S") if done else "--:--:--"
    filled = 28 * done // total
    print(f"\r[{'#' * filled}{'-' * (28 - filled)}] {done:2}/{total}  now {now:%H:%M:%S}  elapsed {elapsed:5.1f}s  ETA {eta}", end="", flush=True)


def read_receipts():
    final = read(STUDY / "logs/stage23-final-verification.json")
    require(final["status"] == "PASS", "stage 23 must have passed")
    for filename, key in (("registration", "registration_sha256"), ("scored_test", "test_sha256"), ("audit", "audit_sha256")):
        require(digest(WORK / (filename + ".json")) == final[key], f"stage 23 hash mismatch: {filename}")
    reg = read(WORK / "registration.json")["payload"]
    require(digest(STUDY / "decisions.py") == reg["code"]["experiment"]["decisions.py"], "receiver code changed")
    measured = read(WORK / "scored_test.json")["payload"]
    for name in ("freeze", "observed_test"):
        require(digest(WORK / (name + ".json")) == measured["parents"][name], f"changed {name}")
    frozen = read(WORK / "freeze.json")["payload"]["frozen"]
    policies = [frozen[key]["name"] for key in ("fixed", "scheduled")]
    require(policies == ["fixed_3", "relax_234"] and all(row["k"] == 6 for row in frozen.values()), "unexpected comparison")
    observed = read(WORK / "observed_test.json")["payload"]
    seal = read(ARCHIVE / "complete.json")
    require(digest(ARCHIVE / "complete.json") == observed["complete_sha256"], "collection not linked")
    require(sorted(seal["parts"]) == sorted(p.name for p in ARCHIVE.glob("*.npz")), "shard list differs")
    manifest = WORK / "cohorts/test.jsonl"
    require(digest(manifest) == seal["manifest_sha256"], "wrong roster")
    require(seal["conditions"] == list(receiver.CONDITIONS), "incorrect round order")
    return seal, policies, measured["evaluation"], receiver._roster(manifest)


@torch.inference_mode()
def replay(seal, names, roster):
    # We hold group and source labels on the host and pass views and distances to the receiver.
    # We consult truth after fixing the decisions for both rules.
    chunks = {key: [] for key in ("group", "choices", "exact", "min_correct", "released_distance")}
    seen = set()
    begin = time.monotonic()
    parts = seal["parts"]
    progress(0, len(parts), begin)
    for part_no, (name, hash_value) in enumerate(sorted(parts.items()), 1):
        path = ARCHIVE / name
        require(digest(path) == hash_value, f"shard hash mismatch: {name}")
        with np.load(path, allow_pickle=False) as part:
            keys = list(zip(part["sid"].tolist(), part["condition"].tolist(), part["population"].tolist()))
            indices = {key: i for i, key in enumerate(keys)}
            ids = list(dict.fromkeys(s for s, _, _ in keys))
            require(len(keys) == len(indices) and not seen.intersection(ids), "duplicate measurement")
            seen.update(ids)
            panels = [(sid, pop) for sid in ids for pop in roster[sid]]
            order = [[indices[s, c, p] for c in receiver.CONDITIONS] for s, p in panels]
            require(len(order) * 6 == len(keys), "unexpected measurement")
            gather = torch.tensor(order, device="cuda")
            views = torch.as_tensor(part["views"], device="cuda")[gather]
            distance = torch.as_tensor(part["distance"], device="cuda")[gather]
            receiver._validate_packets(views, distance)
            choices = torch.stack([receiver.blind_returns(views, distance, receiver.RADII[n]) for n in names], 1)
            truth = torch.as_tensor(part["expected"], device="cuda")[gather]
            require(torch.all(truth == truth[:, :1]).item(), "inconsistent target")
            pop = torch.tensor([receiver.POPS.index(p) for _, p in panels], device="cuda")
            valid = (views[..., 0] == 1) & (views[..., 1] == 1)
            correct = valid & (views[..., 2:63] == truth[:, :, None, :]).all(-1) & (pop == 3)[:, None, None]
            row = torch.arange(len(order), device="cuda")[:, None, None]
            safe = choices.clamp_min(0)
            exact = (choices >= 0) & correct.flatten(1)[row, safe]
            dist_choice = distance.flatten(1)[row, safe]
            chunks["group"].append(pop)
            chunks["choices"].append(choices)
            chunks["exact"].append(exact)
            chunks["min_correct"].append(distance.masked_fill(~correct, 97).amin(-1))
            chunks["released_distance"].append(dist_choice)
        progress(part_no, len(parts), begin)
    print()
    require(seen == set(roster) and len(seen) == seal["original_count"], "incomplete cohort")
    return {key: torch.cat(value) for key, value in chunks.items()}


@torch.inference_mode()
def summarize(data, names, scored):
    pop, choices, exact = (data[key] for key in ("group", "choices", "exact"))
    pos = pop == 3
    count = lambda mask: int(mask.sum().item())
    n = count(pos)
    # We compare the new replay with each frozen absolute and paired exact result.
    # We read the primary results with their original multiplicity correction.
    for policy, name in enumerate(names):
        for cap, cells in scored["metrics"][name].items():
            k = int(cap) - 1
            accepted = choices[:, policy, k] >= 0
            correct = exact[:, policy, k]
            for j, metric in enumerate(receiver.METRICS):
                group = pop == min(j, 3)
                event = correct if metric == "ER" else accepted & ~correct
                require(count(event & group) == cells[metric]["count"] and count(group) == cells[metric]["n"], f"changed {name}/{cap}/{metric}")
    a, b = exact[pos, 0], exact[pos, 1]
    for k, row in enumerate(scored["paired_ER"]["selected_fixed"]):
        require(count(b[:, k] & ~a[:, k]) == row["gains"] and count(a[:, k] & ~b[:, k]) == row["losses"], "pair totals differ")
    # We use 1 through 6 for the first exact round and 7 for censoring through cap six.
    rounds = torch.arange(1, 7, device="cuda")
    first = torch.where(exact[pos], rounds, 7).amin(-1)
    fixed, scheduled = first.unbind(1)
    transitions = torch.bincount((fixed - 1) * 7 + scheduled - 1, minlength=49).reshape(7, 7)
    delayed = (scheduled > fixed) & (scheduled <= 6)
    idx = torch.arange(n, device="cuda")
    correct_distance = data["min_correct"][pos]
    min_delayed = correct_distance[idx[delayed], fixed[delayed] - 1]
    hist_delayed = torch.bincount(min_delayed.long(), minlength=98).tolist()
    both_missed = (fixed == 7) & (scheduled == 7)
    miss_rows, miss_counts = correct_distance[both_missed].unique(dim=0, return_counts=True)
    profiles = [{"minimum_correct_schema1_distance": [None if d == 97 else d for d in vals], "originals": qty}
                for vals, qty in zip(miss_rows.tolist(), miss_counts.tolist())]

    # We count strata separately and record the distance for the committed view.
    fa = []
    for j, group in enumerate(receiver.POPS[:3]):
        mask = pop == j
        sel = choices[mask, :, -1]
        dist = data["released_distance"][mask, :, -1]
        # We encode abstention through cap six as round 0 and distance -1.
        state = torch.stack((torch.where(sel >= 0, sel // 4 + 1, 0), torch.where(sel >= 0, dist, -1)), -1)
        patterns, freq = state.reshape(-1, 4).unique(dim=0, return_counts=True)
        for pattern, num in zip(patterns.tolist(), freq.tolist()):
            fk, fd, sk, sd = pattern
            fa.append(dict(population=group, fixed_round=fk, fixed_distance=None if fk == 0 else fd,
                           scheduled_round=sk, scheduled_distance=None if sk == 0 else sd, originals=num))

    legacy = receiver._legacy()
    discordant = (a[:, -1] != b[:, -1]).sum().reshape(1)
    upper = legacy.interval(discordant, n, 0.05)[1].item()
    misses = (~a[:, -1]).sum().reshape(1)
    best_p = legacy.paired_p(misses, torch.zeros_like(misses)).item()
    return {
        "classification": "post hoc diagnostic on frozen independent observations",
        "source_unit": "original", "denominator_positive": n, "caps": list(range(1,7)),
        "policies_in_order": names, "first_exact_labels": ["1","2","3","4","5","6","none_by_6"],
        "first_exact_joint_matrix_fixed_rows_scheduled_columns": transitions.tolist(),
        "delayed_correct_originals": count(delayed),
        "earlier_correct_originals": count((scheduled < fixed) & (fixed <= 6)),
        "delayed_minimum_correct_distance_at_fixed_release": {str(d): m for d, m in enumerate(hist_delayed) if m},
        "common_miss_distance_profiles": profiles, "negative_first_release_profiles": fa,
        "cap6_discordance": discordant.item(), "cap6_discordance_one_sided_pointwise_95_upper": upper,
        "observed_max_gain_count_vs_fixed": misses.item(), "perfect_candidate_exact_mcnemar_p": best_p,
        "paired_reference": scored["paired_ER"]["selected_fixed"], "registered_verdict": scored["comparison"]["verdict"],
        "hashes": {k: digest(WORK / f"{k}.json") for k in ("freeze","scored_test","audit")},
        "test_shards_sha256_manifest": digest(ARCHIVE / "complete.json"),
    }


def main():
    print(f"START {datetime.now().astimezone().isoformat(timespec='seconds')}", flush=True)
    require(torch.cuda.is_available() and "5080" in torch.cuda.get_device_name(), "RTX 5080 CUDA required")
    seal, names, scored, roster = read_receipts()
    out = summarize(replay(seal, names, roster), names, scored)
    destination = HERE / "paired_diagnostics.json"
    temp = destination.with_suffix(".json.tmp")
    temp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(destination)
    print(f"PASS {len(seal['parts'])} shard digests, 60 endpoints, 6 paired rows. END {datetime.now().astimezone().isoformat(timespec='seconds')}")
    print(destination)


if __name__ == "__main__":
    main()
