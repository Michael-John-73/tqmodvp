"""We calibrate and score six-round TrustMark-Q decisions per original."""

import hashlib
import importlib.util
import json
import os

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


CONDITIONS = ("jpeg60", "resize75_jpeg85", "crop90", "rotate90_jpeg85", "noise001", "clean")
POPS = ("negative_natural", "negative_generated", "negative_other_watermark", "positive")
METRICS = ("FA_natural", "FA_generated", "FA_other_watermark", "WM", "ER")
FIXED = ("fixed_3", "fixed_2", "fixed_4")  # We fix the tie order with the prior reference first.
SCHEDULED = ("relax_234", "tighten_432", "late_tighten", "late_relax")
RADII = {
    "fixed_3": (3,) * 6, "fixed_2": (2,) * 6, "fixed_4": (4,) * 6,
    "relax_234": (2, 2, 3, 3, 4, 4), "tighten_432": (4, 4, 3, 3, 2, 2),
    "late_tighten": (3, 3, 3, 2, 2, 2), "late_relax": (3, 3, 3, 4, 4, 4),
}
ALPHA_ABSOLUTE = .025
ALPHA_PAIRED = .025


def contract():
    return {
        "conditions": list(CONDITIONS), "angles_ccw": [0, 90, 180, 270], "schema": 1,
        "radii": {key: list(value) for key, value in RADII.items()},
        "fixed_tie_order": list(FIXED), "scheduled_tie_order": list(SCHEDULED),
        "radius_definition": "Hamming distance on the first 96 protected hard bits vs re-encoded BCH_5 candidate",
        "within_round": "eligible if ECC returns schema1 and distance<=radius; abstain on conflicting eligible payloads",
        "across_rounds": "stop permanently at first nonconflicting return; every edited input derives from the same original",
        "thresholds": {"FA_each_negative": .01, "WM_all_positive": .01, "ER_all_positive": .90},
        "operating_range": "largest contiguous passing prefix from cap 1; largest isolated passing cap is descriptive",
        "selection": "for each class maximize passing prefix, then ER lower bound at that cap, then minimize worst error upper bound there, then candidate order; stop if either class has no passing prefix",
        "absolute_family": {"alpha": ALPHA_ABSOLUTE, "tails": 2, "caps": 6, "metrics": 5,
                            "calibration_arms": 7, "test_arm_roles": 3},
        "paired_family": {"alpha": ALPHA_PAIRED, "method": "two-sided exact McNemar then Holm",
                          "caps": 6, "comparators": ["selected_fixed", "fixed_3"], "endpoint": "ER"},
        "comparison": "candidate must reproduce its frozen prefix. Confirm a larger range vs the calibration-selected fixed rule only on a larger frozen K with a simultaneous fixed FAIL by that cap, plus reproduction of the selected fixed prefix. At equal frozen K require both passing prefixes and positive adjusted paired ER difference. Other comparisons are diagnostic.",
    }


@lru_cache(maxsize=1)
def _legacy():
    root = Path(os.environ.get("TMQ_V9_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    path = root / "trustmark_q_rule_study_v7" / "analyze.py"
    spec = importlib.util.spec_from_file_location("v9_registered_v7_stats", path)
    if not spec or not spec.loader:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _valid_radii(radii):
    if len(radii) != len(CONDITIONS) or any(type(r) is not int or not 0 <= r <= 96 for r in radii):
        raise ValueError("Invalid six-round radius schedule")


@torch.inference_mode()
def blind_returns(views, distance, radii):
    """We score N x 6 x 4 views and BCH distances and return a selected index or -1 per cap.

    We base acceptance only on the observations. Indices 0 through 23 identify the registered
    round and angle for the payload and abstention audit."""
    _valid_radii(radii)
    if not views.is_cuda or distance.device != views.device:
        raise ValueError("CUDA receiver inputs required")
    if views.shape[1:] != (6, 4, 77) or distance.shape != views.shape[:-1]:
        raise ValueError("Invalid receiver tensor layout")
    cut = torch.tensor(radii, device=views.device)[None, :, None]
    eligible = (views[..., 0] == 1) & (views[..., 1] == 1) & (distance <= cut)
    angle = eligible.to(torch.uint8).argmax(-1)
    payload = views[..., 2:63]
    first = payload.gather(2, angle[:, :, None, None].expand(-1, -1, 1, 61))
    conflict = (eligible & (payload != first).any(-1)).any(-1)
    round_ok = eligible.any(-1) & ~conflict
    indices = 4 * torch.arange(6, device=views.device) + angle
    earliest = torch.cummin(torch.where(round_ok, indices, 24), dim=1).values
    return torch.where(earliest == 24, -1, earliest)


def _roster(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    roster = {}
    for row in rows:
        sid, population = row["source_id"], row["population"]
        if not isinstance(sid, str) or not sid or sid in roster or population not in ("natural", "generated", "other_watermark"):
            raise ValueError("Invalid manifest source identifier or population")
        if row["can_embed"] is not (population == "natural"):
            raise ValueError("Only the paired natural population is embedded")
        roster[sid] = ("negative_" + population, "positive") if row["can_embed"] else ("negative_" + population,)
    if {p for values in roster.values() for p in values} != set(POPS):
        raise ValueError("All four registered populations are required")
    return roster


def _tensor(array, dtype):
    if array.dtype != dtype:
        raise ValueError(f"Invalid array dtype {array.dtype}, expected {dtype}")
    return torch.as_tensor(array, device="cuda")


def _validate_packets(views, distance):
    success, schema = views[..., 0], views[..., 1]
    # We use the ECC success flag because failed views can retain an attempted schema.
    # We retain distances only for successful schema-1 packets.
    valid = (success == 1) & (schema == 1)
    invalid = ((success > 1) | ((success == 1) & (schema > 3)) |
               ((views[..., 2:] > 1).any(-1)) |
               (valid & ((distance < 0) | (distance > 96))) | (~valid & (distance != 97)))
    if invalid.any().item():
        raise ValueError("Malformed decoded byte record or inconsistent BCH distance")


@torch.inference_mode()
def _events(shards, manifest, names, progress=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    roster = _roster(manifest)
    seen = set()
    by_pop = {p: [] for p in POPS}
    shards = list(shards)
    if not shards:
        raise ValueError("No sealed shards")
    for part_index, path in enumerate(shards):
        with np.load(path, allow_pickle=False) as z:
            sid, condition, population, observed = (z[key] for key in ("sid", "condition", "population", "observed"))
            n = len(sid)
            if not n or any(a.shape != (n,) or a.dtype.kind != "U" for a in (sid, condition, population, observed)):
                raise ValueError("Invalid shard labels")
            if any(len(h) != 64 or any(c not in "0123456789abcdef" for c in h) for h in observed.tolist()):
                raise ValueError("Invalid observed pixel digest")
            keys = list(zip(sid.tolist(), condition.tolist(), population.tolist()))
            lookup = {key: i for i, key in enumerate(keys)}
            ids = list(dict.fromkeys(sid.tolist()))
            if len(lookup) != n or any(s in seen or s not in roster for s in ids):
                raise ValueError("Duplicate or undeclared original or round")
            expected_keys = {(s, c, p) for s in ids for c in CONDITIONS for p in roster[s]}
            if set(lookup) != expected_keys:
                raise ValueError("Missing or unregistered source/round/population")
            seen.update(ids)
            panels = [(s, p) for s in ids for p in roster[s]]
            order = torch.tensor([[lookup[s, c, p] for c in CONDITIONS] for s, p in panels], device="cuda")
            v = _tensor(z["views"], np.uint8)
            d = _tensor(z["distance"], np.int16)
            if z["expected"].dtype not in (np.uint8, np.bool_):
                raise ValueError("Expected binary target payloads")
            truth = torch.as_tensor(z["expected"], device="cuda")
            if v.shape != (n, 4, 77) or d.shape != (n, 4) or truth.shape != (n, 61):
                raise ValueError("Invalid shard dimensions")
            v, d, truth = v[order], d[order], truth[order].to(torch.uint8)
            _validate_packets(v, d)
            groups = torch.tensor([POPS.index(p) for s, p in panels], device="cuda")
            if (truth > 1).any().item() or (truth != truth[:, :1]).any().item() or truth[groups != 3].any().item():
                raise ValueError("Ground truth changed within source or negative had a target")
            # We classify the returned payload after we commit to the blind decisions.
            traces = torch.stack([blind_returns(v, d, RADII[name]) for name in names], dim=1)
            payload = v[..., 2:63].reshape(len(panels), 24, 61)
            selected = payload[torch.arange(len(panels), device="cuda")[:, None, None], traces.clamp_min(0)]
            accepted = traces >= 0
            exact = accepted & (groups == 3)[:, None, None] & (selected == truth[:, None, 0:1, :]).all(-1)
            y = accepted.to(torch.uint8) + exact.to(torch.uint8)
            for g, pop in enumerate(POPS):
                by_pop[pop].append(y[groups == g])
        if progress:
            progress(part_index + 1, len(shards))
    if seen != roster.keys():
        raise ValueError("Phase shards do not cover the sealed roster")
    return {p: torch.cat(chunks) for p, chunks in by_pop.items()}


def _maps(states):
    prefix = 0
    for k, state in enumerate(states, 1):
        if state != "PASS":
            break
        prefix = k
    passed = [k for k, state in enumerate(states, 1) if state == "PASS"]
    return {"by_cap": states, "certified_prefix": prefix, "largest_passing_cap": max(passed, default=0),
            "passing_caps": passed}


def _summarize(events, names, family_roles):
    legacy = _legacy()
    alpha = ALPHA_ABSOLUTE / (2 * family_roles * 6 * 5)
    metrics = {name: {str(k): {} for k in range(1, 7)} for name in names}
    mechanism = {name: {} for name in names}
    for i, metric in enumerate(METRICS):
        pop = POPS[min(i, 3)]
        y = events[pop]  # We index the array by original, policy, and cap.
        n = y.size(0)
        counts = (y == (2 if metric == "ER" else 1)).sum(0)
        lo, hi = legacy.interval(counts, n, alpha)
        # We use the same original-level denominator at every cap.
        # We keep the first released payload fixed, so the cumulative event counts telescope.
        add = torch.diff(counts, dim=1, prepend=torch.zeros_like(counts[:, :1]))
        if (add < 0).any().item():
            raise AssertionError("Absorbing release lost events")
        counts_h, lo_h, hi_h, add_h = (t.tolist() for t in (counts, lo, hi, add))
        for a, name in enumerate(names):
            mechanism[name].setdefault(pop, {})[metric + "_new_by_round"] = add_h[a]
            for j in range(6):
                value, low, high = counts_h[a][j], lo_h[a][j], hi_h[a][j]
                metrics[name][str(j+1)][metric] = {
                    "count": value, "n": n, "rate": value/n, "lower": low, "upper": high,
                    "status": legacy.nominal_status(low, high, "ER" if metric == "ER" else "error"),
                }
        if i != 4:
            accepted = (y != 0).sum(0)
            reached = n - torch.cat((torch.zeros_like(accepted[:, :1]), accepted[:, :-1]), dim=1)
            calls = reached.cumsum(1).double() / n
            for a, (new, cumulative) in enumerate(zip(reached.tolist(), calls.tolist())):
                mechanism[names[a]][pop]["originals_reaching_round"] = new
                mechanism[names[a]][pop]["mean_rounds_used_by_cap"] = cumulative
    qualification = {}
    for name in names:
        states = []
        for cap in metrics[name].values():
            labels = {cell["status"] for cell in cap.values()}
            states.append("FAIL" if "FAIL" in labels else "INCONCLUSIVE" if "INCONCLUSIVE" in labels else "PASS")
        qualification[name] = _maps(states)
    return {"metrics": metrics, "qualification": qualification, "mechanism": mechanism,
            "denominators": {p: y.size(0) for p, y in events.items()}, "single_tail_alpha": alpha}


def _pick(summary, priority):
    best_key, winner = None, None
    for name in priority:
        k = summary["qualification"][name]["certified_prefix"]
        if not k:
            continue
        cells = summary["metrics"][name][str(k)]
        rank = (k, cells["ER"]["lower"], -max(cells[m]["upper"] for m in METRICS[:-1]))
        if best_key is None or rank > best_key:
            best_key = rank
            winner = {"name": name, "k": k}
    return winner


def calibration(shards, manifest, progress=None):
    names = list(RADII)
    out = _summarize(_events(shards, manifest, names, progress), names, len(names))
    selected_fixed, selected_scheduled = _pick(out, FIXED), _pick(out, SCHEDULED)
    choices = {"fixed": selected_fixed, "scheduled": selected_scheduled}
    out["nomination"] = choices
    out["frozen"] = dict(choices) if all(choices.values()) else None
    out["status"] = "NOMINATED" if out["frozen"] else "NO_JOINT_NOMINATION"
    out["manifest_sha256"] = _hash(manifest)
    return out


def _validate_frozen(frozen):
    if not isinstance(frozen, dict) or set(frozen) != {"fixed", "scheduled"}:
        raise ValueError("Invalid signed nomination")
    for role, admissible in (("fixed", FIXED), ("scheduled", SCHEDULED)):
        row = frozen[role]
        if (not isinstance(row, dict) or set(row) != {"name", "k"} or row["name"] not in admissible
                or type(row["k"]) is not int or not 1 <= row["k"] <= 6):
            raise ValueError("Invalid frozen policy or cap")


def _paired(positive, names, scheduled, fixed):
    candidate = positive[:, names.index(scheduled), :] == 2
    gains, losses = [], []
    for anchor in (fixed, "fixed_3"):
        peer = positive[:, names.index(anchor), :] == 2
        gains.append((candidate & ~peer).sum(0))
        losses.append((peer & ~candidate).sum(0))
    gains, losses = torch.cat(gains), torch.cat(losses)
    legacy = _legacy()
    p = legacy.paired_p(gains, losses)
    adj = legacy.holm(p)
    result = {}
    for a, role in enumerate(("selected_fixed", "reference_d3")):
        rows = []
        for g, l, raw, adjusted in zip(*(v[a*6:(a+1)*6].tolist() for v in (gains, losses, p, adj))):
            rows.append({"cap": len(rows)+1, "gains": g, "losses": l, "n": len(positive),
                         "difference": (g-l)/len(positive), "exact_p": raw, "holm_p": adjusted})
        result[role] = rows
    return result


def _compare(frozen, qualification, paired):
    fixed, scheduled = frozen["fixed"], frozen["scheduled"]
    fk, sk = fixed["k"], scheduled["k"]
    fs, ss = qualification[fixed["name"]], qualification[scheduled["name"]]
    fpass, spass = fs["certified_prefix"] >= fk, ss["certified_prefix"] >= sk
    witness = [j for j in range(fk + 1, sk + 1) if fs["by_cap"][j-1] == "FAIL"]
    pair = paired["selected_fixed"][sk-1]
    result = "NO_DEMONSTRATED_SUPERIORITY"
    if fpass and spass:
        if sk > fk and witness:
            result = "LARGER_VALIDATED_OPERATING_RANGE"
        elif sk == fk and pair["gains"] > pair["losses"] and pair["holm_p"] <= ALPHA_PAIRED:
            result = "HIGHER_EXACT_RECOVERY_AT_MATCHED_VALIDATED_CAP"
    return {"verdict": result, "scheduled_prefix_reproduced": spass, "selected_fixed_prefix_reproduced": fpass,
            "scheduled_frozen_k": sk, "selected_fixed_frozen_k": fk, "fixed_failure_witness_caps": witness,
            "matched_cap_paired_ER": pair if sk == fk else None,
            "reference_d3_realized_prefix": qualification["fixed_3"]["certified_prefix"],
            "scope": "registered schedule versus calibration-selected fixed rule for the declared ordered stream"}


def independent(shards, manifest, frozen, progress=None):
    _validate_frozen(frozen)
    fixed, scheduled = frozen["fixed"]["name"], frozen["scheduled"]["name"]
    names = list(dict.fromkeys(["fixed_3", fixed, scheduled]))
    events = _events(shards, manifest, names, progress)
    out = _summarize(events, names, 3)
    out["paired_ER"] = _paired(events["positive"], names, scheduled, fixed)
    out["frozen"] = frozen
    out["comparison"] = _compare(frozen, out["qualification"], out["paired_ER"])
    out["manifest_sha256"] = _hash(manifest)
    out["status"] = "MEASURED"
    return out


def verify_intervals_and_pairs(report):
    """We independently verify the reported results on the CPU with SciPy."""
    import importlib.util
    import subprocess
    import sys

    cells = [(metric, cell) for caps in report["metrics"].values()
             for cap in caps.values() for metric, cell in cap.items()]
    pairs = [r for series in report.get("paired_ER", {}).values() for r in series]
    inputs = [[(cell["count"], cell["n"]) for _, cell in cells],
              [(r["gains"], r["losses"]) for r in pairs], report["single_tail_alpha"]]
    code = """
import json, sys
import numpy as np
from scipy.stats import beta, binomtest
counts, pairs, tail = json.load(sys.stdin)
k, n = np.asarray(counts).T
lo = np.where(k == 0, 0., beta.ppf(tail, k, n-k+1))
hi = np.where(k == n, 1., beta.isf(tail, k+1, n-k))
p = [binomtest(g, g+l, .5).pvalue if g+l else 1. for g,l in pairs]
json.dump([lo.tolist(), hi.tolist(), p], sys.stdout, allow_nan=False)
"""
    executable = os.environ.get("TMQ_V9_REFERENCE_PYTHON") or (
        sys.executable if importlib.util.find_spec("scipy") else r"C:\Python313\python.exe")
    run = subprocess.run([executable, "-B", "-E", "-P", "-c", code], input=json.dumps(inputs),
                         capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError("Independent SciPy reference failed: " + run.stderr)
    lows, highs, raw = json.loads(run.stdout)
    max_discrepancy = 0.0
    legacy = _legacy()
    for (metric, cell), low, high in zip(cells, lows, highs, strict=True):
        max_discrepancy = max(max_discrepancy, abs(low-cell["lower"]), abs(high-cell["upper"]))
        status = legacy.nominal_status(low, high, "ER" if metric == "ER" else "error")
        if status != cell["status"] or max_discrepancy > 1e-9:
            raise AssertionError("Exact interval reference mismatch")
    for r, pp, aa in zip(pairs, raw, legacy.check_holm(raw) if raw else [], strict=True):
        if (abs(pp-r["exact_p"]) > 1e-9 or abs(aa-r["holm_p"]) > 1e-9
                or (aa <= ALPHA_PAIRED) != (r["holm_p"] <= ALPHA_PAIRED)):
            raise AssertionError("Exact paired reference mismatch")
    return {"verified_interval_cells": len(cells), "max_bound_discrepancy": max_discrepancy,
            "verified_paired_tests": len(pairs)}
