"""We reconstruct the registered decisions from archived observations to quantify the acceptance mechanisms.

We keep the confirmatory endpoints and receiver fixed and use separate code to reconstruct outcomes."""

from collections import Counter
from datetime import datetime, timedelta
import time
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
POPS = ("negative_natural", "negative_generated", "negative_other_watermark", "positive")
ROUTES = ("no_eligible_view", "conflicting_eligible_payloads", "strong_only",
          "strong_and_rescue", "rescue_duplicate_only", "rescue_raw_only", "rescue_both")
POINTS = {"joint_evidence": (3, .035, 20), "joint_strict": (2, .022, 17),
          "joint_relaxed": (4, .050, 23)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def payload_number(x):
    powers = 1 << torch.arange(61, dtype=torch.int64, device=x.device)
    return (x.long() * powers).sum(-1)


def decode_outcomes(views, distance, cost, hard_packet, expected, positive, arms):
    """We reconstruct each mask's outcome using the exact 61-bit payload as an integer."""
    accept = views[:, :, 0].bool()
    schema_one = views[:, :, 1] == 1
    valid = accept & schema_one
    code = views[:, :, 2:63].bool()
    reported = payload_number(code)
    truth = payload_number(expected)
    exact = positive[:, None] & schema_one & (reported == truth[:, None])
    nearest = torch.full_like(distance, 62)
    duplicate = torch.zeros_like(valid)
    for shift in (1, 2, 3):
        other = hard_packet[:, :, :61].roll(shift, dims=1)
        nearest = torch.minimum(nearest, (code ^ other).sum(-1).to(nearest.dtype))
        duplicate |= valid.roll(shift, dims=1) & (reported == reported.roll(shift, dims=1))
    indices = torch.arange(4, device=views.device)[None, :]

    def outcome(mask, reject_conflict=True):
        first = torch.where(mask, indices, 4).amin(1)
        has = first < 4
        first4 = first.clamp_max(3)[:, None]
        conflict = (mask & (reported != reported.gather(1, first4))).any(1)
        keep = has & ~conflict if reject_conflict else has
        is_exact = exact.gather(1, first4).squeeze(1)
        return keep.byte() * (1 + is_exact.byte()), (has & conflict), first4

    raw, _, first = outcome(accept, reject_conflict=False)
    results = {
        "official_first": raw,
        "base_schema": (valid[:, 0].byte() * (1 + exact[:, 0].byte())),
        "first_schema_gate": raw * valid.gather(1, first).squeeze(1).byte(),
        "continue_schema": outcome(valid, reject_conflict=False)[0],
        "unique_schema": outcome(valid)[0],
    }
    under_budget = valid & (distance <= 5) & (cost <= .080)
    route = None
    for name, (hard_cut, mass_cut, mismatch_cut) in POINTS.items():
        hard = valid & (distance <= hard_cut)
        strong = hard & (cost <= mass_cut)
        raw_support = nearest <= mismatch_cut
        extra = under_budget & ~strong & (duplicate | raw_support)
        y, conflict, _ = outcome(strong | extra)
        results[name] = y
        if name != "joint_evidence":
            continue
        results.update(hard_only=outcome(hard)[0], evidence_only=outcome(strong)[0],
                       agreement_only=outcome(valid & (duplicate | raw_support))[0],
                       relaxed_evidence_only=outcome(under_budget)[0])
        # We assign mutually exclusive categories to each image-edit input.
        # We accept a message when the eligible views agree on its payload.
        has_strong = strong.any(1)
        has_extra = extra.any(1)
        dup_extra = (extra & duplicate).any(1)
        raw_extra = (extra & raw_support).any(1)
        accepted = y > 0
        route = torch.zeros_like(y, dtype=torch.long)
        route[conflict] = 1
        route[accepted & has_strong & ~has_extra] = 2
        route[accepted & has_strong & has_extra] = 3
        pure_rescue = accepted & ~has_strong
        route[pure_rescue & dup_extra & ~raw_extra] = 4
        route[pure_rescue & ~dup_extra & raw_extra] = 5
        route[pure_rescue & dup_extra & raw_extra] = 6
        if not torch.equal(route >= 2, accepted):
            raise AssertionError("Incomplete acceptance decomposition")
    if set(arms) != set(results):
        raise AssertionError("Unexpected registered arms")
    return torch.stack([results[name] for name in arms], 1), route


def atomic_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def mechanical_gate():
    reg_path = OUT / "registration.json"
    contract = read_json(reg_path)["contract"]
    reg_hash = file_sha(reg_path)
    for phase in contract["manifests"]:
        marker = read_json(OUT / phase / "complete.json")
        if marker["registration"] != reg_hash or marker["sources"] != sum(contract["counts"][phase].values()):
            raise ValueError(f"Incomplete registered phase {phase}")
    # We verify the completed primary report before opening the diagnostic observations.
    if read_json(OUT / "summary.json")["audit"] != "PASS":
        raise ValueError("Primary outcome audit must be complete")
    return contract, reg_hash


@torch.inference_mode()
def main():
    contract, reg_hash = mechanical_gate()
    device = torch.device("cuda", torch.cuda.current_device())
    gpu_path = ROOT / "trustmark_q_feasibility_v6/gpu_optimization"
    sys.path.insert(0, str(gpu_path))
    from gpu_ecc_exact import GpuBCH
    bch = GpuBCH(device)
    arms = contract["arms"]
    conditions = contract["conditions"]
    primary = arms.index("joint_evidence")
    strong_arm = arms.index("evidence_only")
    report, coupled = [], []
    started = datetime.now().astimezone()
    tick = last_update = time.monotonic()
    part_count = sum((sum(counts.values()) + 31) // 32 for counts in contract['counts'].values())
    done = 0
    assessment = {"post_hoc": True, "registration_sha256": reg_hash, "rules_checked": len(arms),
                  "approach": "Independent reconstruction from stored hard views, systematic data, codeword distances and recorded normalized logit costs. Recompute BCH_5 re-encoding distances. Unstored raw logits cannot independently regenerate the normalized costs.",
                  "phase_rows": {}, "source_files": {}, "strata": {}}
    ns = len(conditions) * len(POPS)
    shifts = torch.arange(7, -1, -1, device=device)
    for phase, manifest_sha in contract["manifests"].items():
        manifest = HERE / (phase + ".jsonl")
        if file_sha(manifest) != manifest_sha:
            raise ValueError("Changed roster")
        roster = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line]
        counts = torch.zeros(ns * len(ROUTES) * 3, device=device, dtype=torch.int64)
        pairs = torch.zeros(ns * 9, device=device, dtype=torch.int64)
        total = 0
        files = sorted((OUT / phase).glob("part_*.npz"))
        expected_names = [f"part_{i:06d}.npz" for i in range(0, len(roster), 32)]
        if [p.name for p in files] != expected_names:
            raise ValueError("Missing or unexpected trace chunks")
        for part, path in enumerate(files):
            receipt = read_json(path.with_suffix(".json"))
            block = roster[32*part:32*(part + 1)]
            if receipt["registration"] != reg_hash or receipt["digest"] != file_sha(path) or receipt["sources"] != len(block):
                raise ValueError(f"Trace receipt mismatch {path}")
            with np.load(path, allow_pickle=False) as arrays:
                cid = arrays["condition"].tolist()
                pop = arrays["population"].tolist()
                sid = arrays["sid"].tolist()
                expected_keys = {(r["source_id"], c, p) for r in block for c in conditions for p in
                                 (("negative_" + r["population"], "positive") if r["can_embed"] else ("negative_" + r["population"],))}
                if len(cid) != receipt["n"] or len(cid) != len(expected_keys) or set(zip(sid, cid, pop)) != expected_keys:
                    raise ValueError("Unexpected original, condition or population in trace")
                strata = torch.tensor([conditions.index(c)*len(POPS) + POPS.index(p)
                                       for c,p in zip(cid, pop)], device=device)
                pos = strata.remainder(len(POPS)) == POPS.index("positive")
                def tensor(name):
                    return torch.as_tensor(arrays[name], device=device)
                views, distance, cost = tensor("views"), tensor("distance"), tensor("cost")
                packet = tensor("packet")
                bits = (((packet[..., None].long() >> shifts) & 1).bool().flatten(2))[:, :, :100]
                payload = views[:, :, 2:63].reshape(-1, 61).contiguous()
                rebuilt = bch.encode_payload_bits(payload, schema=1).reshape(-1, 4, 100).bool()
                ok = (views[:, :, 0] == 1) & (views[:, :, 1] == 1)
                computed = torch.where(ok, (rebuilt[:, :, :96] ^ bits[:, :, :96]).sum(-1), 97)
                if not torch.equal(computed, distance.long()):
                    raise AssertionError("Codeword Hamming discrepancy differs from trace")
                if not ((torch.isfinite(cost) & (cost >= 0) & (cost <= 1)).all().item()
                        and (cost[~ok] == 1).all().item()):
                    raise ValueError("Invalid recorded normalized logit mass")
                results, route = decode_outcomes(views, distance, cost, bits, tensor("expected"), pos, arms)
                if not torch.equal(tensor("outcome"), results):
                    raise AssertionError(f"Independent rule outcomes disagree at {path}")
                joint = results[:, primary].long()
                single = results[:, strong_arm].long()
                counts.add_(torch.bincount((strata*len(ROUTES) + route)*3 + joint, minlength=counts.numel()))
                pairs.add_(torch.bincount(strata*9 + single*3 + joint, minlength=pairs.numel()))
                total += len(sid)
            done += 1
            now = time.monotonic()
            if done == 1 or done == part_count or now - last_update >= 1.0:
                elapsed = now - tick
                clock = datetime.now().astimezone()
                eta = clock + timedelta(seconds=(part_count-done) * elapsed / done)
                bars = (24 * done) // part_count
                print(f'\rMechanism [{"#"*bars}{"."*(24-bars)}] {done}/{part_count} start {started:%H:%M:%S} '
                      f'now {clock:%H:%M:%S} elapsed {int(elapsed)}s ETA {eta:%H:%M:%S}   ',
                      end='\n' if done == part_count else '', flush=True)
                last_update = now
        by = counts.reshape(len(conditions), len(POPS), len(ROUTES), 3).cpu().tolist()
        paired = pairs.reshape(len(conditions), len(POPS), 3, 3).cpu().tolist()
        population_sizes = Counter("negative_" + r["population"] for r in roster)
        population_sizes["positive"] = sum(bool(r["can_embed"]) for r in roster)
        for c, condition in enumerate(conditions):
            for p, population in enumerate(POPS):
                n = population_sizes[population]
                if sum(sum(x) for x in by[c][p]) != n or sum(sum(x) for x in paired[c][p]) != n:
                    raise AssertionError("Decomposed denominator disagrees with roster")
                if not n:
                    continue
                for z, name in enumerate(ROUTES):
                    rejected, wrong, exact = by[c][p][z]
                    report.append(dict(phase=phase, condition=condition, population=population, n=n, route=name,
                                       count=rejected+wrong+exact, rejected=rejected, exact=exact,
                                       wrong_positive=wrong if population=="positive" else 0,
                                       false_accept=wrong if population!="positive" else 0))
                for single in range(3):
                    for joint in range(3):
                        coupled.append(dict(phase=phase, condition=condition, population=population, n=n,
                                            evidence_only=single, joint_evidence=joint, count=paired[c][p][single][joint]))
        assessment["phase_rows"][phase] = total
        assessment["source_files"][phase] = len(files)
        assessment["strata"][phase] = dict(population_sizes)
    write_csv(OUT/"mechanism.csv", report)
    write_csv(OUT/"mechanism_strong_vs_joint.csv", coupled)
    assessment["outcomes_reconstructed"] = sum(assessment["phase_rows"].values()) * len(arms)
    assessment["outputs_sha256"] = {p:file_sha(OUT/p) for p in ("mechanism.csv", "mechanism_strong_vs_joint.csv")}
    assessment["audit"] = "PASS"
    atomic_text(OUT/"mechanism.json", json.dumps(assessment, indent=2) + "\n")
    print(json.dumps(assessment, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
