"""We score the registered BCH_5 receiving experiment from paired records, with 3,000 originals per population."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trustmark_q_protocol/src"))
from trustmark_audit.data import make_payload
from trustmark_audit.statistics import clopper_pearson
from plan_independent import binomial_lower_tail
from schema_policy import accept_bch5

N = 3000
FAMILY = 144
TAIL = 0.05 / FAMILY
SETTINGS = ("base", "rotation")
CONDITIONS = ("clean", "jpeg85", "resize75", "rotate90", "crop90", "noise001")
NEGATIVES = ("negative_natural", "negative_generated", "negative_other_watermark")
POPS = (*NEGATIVES, "positive")
HEX = re.compile(r"[0-9a-f]{64}")
BITS = re.compile("[01]+")
CAPACITY = {0: 40, 1: 61, 2: 68, 3: 75}
SEED = 20261008


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def joint(statuses):
    statuses = tuple(statuses)
    require(bool(statuses), "Missing decision components")
    if "FAIL" in statuses:
        return "FAIL"
    return "PASS" if all(s == "PASS" for s in statuses) else "INCONCLUSIVE"


@lru_cache(maxsize=9003)
def interval(k):
    return clopper_pearson(k, N, TAIL)


def metric_decision(metric, k):
    low, high = interval(k)
    if metric == "ER":
        limit = .90
        errors, risk = N-k, .10
        status = "PASS" if low >= limit else "FAIL" if high < limit else "INCONCLUSIVE"
    else:
        limit = .01
        errors, risk = k, .01
        status = "PASS" if high <= limit else "FAIL" if low > limit else "INCONCLUSIVE"
    # We independently invert the shorter tail at the prespecified boundary.
    exact = "INCONCLUSIVE"
    if errors < N*risk and binomial_lower_tail(errors, N, risk) <= TAIL:
        exact = "PASS"
    if errors > N*risk and binomial_lower_tail(N-errors, N, 1-risk) < TAIL:
        exact = "FAIL"
    require(status == exact, f"CP and exact binomial status disagree at {metric}={k}/{N}")
    return dict(metric=metric, k=k, n=N, estimate=k/N, lower=low, upper=high,
                limit=limit, status=status)


def validate_return(res):
    require(isinstance(res, dict), "Missing decoder return")
    present, route, bits = res["accepted"], res["schema"], res["payload"]
    require(type(present) is bool and type(route) is int and isinstance(bits, str), "Invalid official tuple")
    if present:
        require(route in CAPACITY and len(bits) == CAPACITY[route] and BITS.fullmatch(bits), "Invalid accepted payload")
    else:
        require(route == -1 and bits == "", "Unexpected public reject tuple")
    return present, route, bits


def score_phase(records_path: Path, phase: str):
    require(phase in ("calibration", "test"), "Unknown independent phase")
    ids = defaultdict(set)
    positive_truth = {}
    events = defaultdict(Counter)
    native_events = defaultdict(Counter)
    registrations = set()
    hasher = hashlib.sha256()
    row_count = 0
    with Path(records_path).open("rb") as stream:
        for line in stream:
            hasher.update(line)
            row = json.loads(line)
            require(row["split"] == phase and row["phase"] == phase and row["error"] is None, "Invalid split, phase or error")
            reg = row["registration_hash"]
            require(isinstance(reg, str) and HEX.fullmatch(reg), "Invalid registration identity")
            registrations.add(reg)
            require(len(registrations) == 1, "Mixed registration hashes")
            sid, pop, condition = row["source_id"], row["population"], row["condition_id"]
            require(isinstance(sid,str) and HEX.fullmatch(sid) and pop in POPS and condition in CONDITIONS,
                    "Invalid source, population or condition")
            seen = ids[condition,pop]
            require(sid not in seen and len(seen) < N, "Duplicate or excess source in cell")
            seen.add(sid)
            schema, payload = row["expected_schema"], row["expected_payload"]
            if pop == "positive":
                if sid not in positive_truth:
                    positive_truth[sid] = make_payload(sid, "BCH_5", SEED)
                require(type(schema) is int and schema == 1 and payload == positive_truth[sid], "Invalid positive ground truth")
            else:
                require(schema is None and payload is None, "Non-null negative truth")
            require(set(row["settings"]) == set(SETTINGS), "Missing or extra raw setting")
            filtered = row.get("filtered_settings")
            if filtered is not None:
                require(isinstance(filtered,dict) and set(filtered) == set(SETTINGS), "Missing or extra filtered setting")
            for setting in SETTINGS:
                raw = row["settings"][setting]
                accepted, route, bits = validate_return(raw)
                if setting == "base" and accepted:
                    rot = row["settings"]["rotation"]
                    require((rot["accepted"], rot["schema"], rot["payload"]) == (accepted,route,bits),
                            "First-success rotation and base disagree on initial acceptance")
                keep = accept_bch5(accepted, route)
                if filtered is not None:
                    expected = (keep, route if keep else -1, bits if keep else "")
                    require(validate_return(filtered[setting]) == expected, "Stored policy decision differs from replay")
                correct = schema == route and payload == bits
                for counts, present in [(events, keep), (native_events, accepted)]:
                    tally = counts[setting,condition,pop]
                    if pop == "positive":
                        tally["ER"] += int(present and correct)
                        tally["WM"] += int(present and not correct)
                    else:
                        tally["FA"] += int(present)
            row_count += 1
    require(row_count == 72000 and len(ids) == 24, "Expected paired decisions at 72,000 input rows")
    groups = {p: ids["clean",p] for p in POPS}
    for condition in CONDITIONS:
        for p in POPS:
            require(len(ids[condition,p]) == N and ids[condition,p] == groups[p], "Unbalanced panel across conditions")
    require(groups["positive"] == groups["negative_natural"], "Positive and natural groups are not paired")
    require(len(set.union(*(groups[p] for p in NEGATIVES))) == 3*N, "Negative populations overlap")

    cells, summary = [], {}
    for setting in SETTINGS:
        summary[setting] = {}
        for condition in CONDITIONS:
            sub = {"H1": [], "H2": []}
            for p in POPS:
                key = setting,condition,p
                for m in (("WM","ER") if p == "positive" else ("FA",)):
                    cell = metric_decision(m, events[key][m])
                    cell.update(setting=setting, condition=condition, population=p, official_k=native_events[key][m])
                    cells.append(cell)
                    sub["H2" if p == "positive" else "H1"].append(cell["status"])
            h1, h2 = joint(sub["H1"]), joint(sub["H2"])
            summary[setting][condition] = {"H1":h1,"H2":h2,"joint":joint([h1,h2])}
    candidate = {k:joint(row[k] for row in summary["rotation"].values()) for k in ("H1","H2","joint")}
    h3 = {c:(summary["rotation"][c]["joint"] if summary["base"][c]["joint"] == "PASS"
             else "BASELINE_NOT_VALIDATED") for c in CONDITIONS}
    h4 = candidate["joint"] if phase == "test" else "NOT_RUN"
    return {
        "split":phase, "candidate_setting":"rotation", "reference_setting":"base", "n_per_population":N,
        "paired_rows":row_count, "setting_decisions":2*row_count, "independent_originals":3*N,
        "family_size":FAMILY, "single_tail_alpha":TAIL, "records_sha256":hasher.hexdigest(),
        "registration_hash":next(iter(registrations)), "candidate_status":candidate["joint"],
        "candidate_H1":candidate["H1"], "candidate_H2":candidate["H2"], "H3_by_condition":h3,
        "H4":h4, "cells":cells, "setting_condition_statuses":summary,
        "decision_rule":"Candidate alone must pass all three FA populations, WM and ER in every condition.",
    }
