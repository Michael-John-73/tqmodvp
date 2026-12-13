"""We estimate the probability that one candidate passes all criteria using development source profiles."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


STUDY = Path(__file__).resolve().parents[1]
RUN = STUDY / "local_5080/experiments/trustmark-q-h1-h4-v5/runs/development/rotation"
RECORDS_SHA256 = "7b208023267fb482b8721166e3872c6135f4bff26f748a80cc909961a5e79867"
RUN_SHA256 = "ef90201e187833ccb8e4ddb6b5f288c365a209c65b6dffdcfeb8ef0888f3d83d"
CONDITIONS = ("clean", "crop90", "jpeg85", "noise001", "resize75", "rotate90")
NAMES = ("natural", "other_watermark", "generated")
SEED = 2605
TRIALS = 50000
FAMILY = 144
TAIL = .05 / FAMILY
OUTPUT = Path(__file__).with_name("independent_planning.json")


def require(test, message):
    if not test:
        raise ValueError(message)


def binomial_lower_tail(k, n, p):
    """We compute Pr[X <= k] at a design boundary by summing positive masses in log space."""
    log_comb = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    term = math.exp(log_comb + k * math.log(p) + (n - k) * math.log1p(-p))
    total = term
    for count in range(k, 0, -1):
        term *= count / (n - count + 1) * ((1 - p) / p)
        total += term
    return total


def last_passing_error_count(n, p):
    # We invert the Clopper-Pearson upper bound at the prespecified error limit.
    low, high = -1, int(n * p) + 1
    while high - low > 1:
        mid = (low + high) // 2
        if binomial_lower_tail(mid, n, p) <= TAIL:
            low = mid
        else:
            high = mid
    require(low >= 0 and binomial_lower_tail(low, n, p) <= TAIL < binomial_lower_tail(low + 1, n, p),
            "Exact count boundary did not bracket the one-sided tail allocation")
    return low


def profiles():
    metadata = (RUN / "run.json").read_bytes()
    require(hashlib.sha256(metadata).hexdigest() == RUN_SHA256, "Unexpected development run metadata")
    meta = json.loads(metadata)
    require(meta["records_sha256"] == RECORDS_SHA256 and meta["records"] == 96000
            and meta["mode"] == "real" and meta["split"] == "development" and meta["state"] == "complete",
            "Input must be the frozen development rotation run")
    source_rows = {name: {} for name in NAMES}
    sha = hashlib.sha256()
    row_count = 0
    with (RUN / "records.jsonl").open("rb") as handle:
        for line in handle:
            sha.update(line)
            row = json.loads(line)
            row_count += 1
            require(row["split"] == "development" and row["setting_id"] == "rotation" and row["error"] is None,
                    "Unexpected split, setting, or inference error")
            positive = row["population"] == "positive"
            group = "natural" if positive else row["population"].removeprefix("negative_")
            idx = CONDITIONS.index(row["condition_id"])
            source = source_rows[group]
            key = row["source_id"]
            if key not in source:
                source[key] = np.full(18 if group == "natural" else 6, -1, dtype=np.int8)
            profile = source[key]
            # We base the decision on the fixed protocol scheme and public output.
            accepted = row["accepted"] and row["returned_schema"] == 1
            if positive:
                require(row["expected_schema"] == 1 and profile[6 + idx] == -1, "Duplicate/invalid positive")
                correct = accepted and row["returned_payload"] == row["expected_payload"]
                require(correct == bool(row["correct"]), "Registered correct-return event is inconsistent")
                profile[6 + idx] = int(accepted and not correct)
                profile[12 + idx] = int(not correct)
            else:
                require(profile[idx] == -1, "Duplicate negative")
                profile[idx] = int(accepted)
    require(row_count == 96000 and sha.hexdigest() == RECORDS_SHA256, "Input SHA-256/row count changed")
    groups = {}
    observed = {}
    independent_ids = set()
    for name, source in source_rows.items():
        require(len(source) == 4000 and independent_ids.isdisjoint(source), "Population denominator/overlap")
        independent_ids.update(source)
        matrix = np.stack(list(source.values()))
        require(np.all(matrix >= 0), "Incomplete set of observations on an original")
        types, frequencies = np.unique(matrix, axis=0, return_counts=True)
        groups[name] = types, frequencies / len(matrix)
        observed[name] = {"originals": len(source), "unique_profiles": len(types),
                          "error_counts_by_condition": matrix.sum(axis=0).tolist()}
    return groups, observed


def simulate(n, groups):
    max_event = last_passing_error_count(n, .01)
    max_miss = last_passing_error_count(n, .10)
    rng = np.random.default_rng(SEED)
    all_pass = np.ones(TRIALS, dtype=bool)
    population_rates = {}
    for name, (patterns, probabilities) in groups.items():
        group_pass = np.zeros(TRIALS, dtype=bool)
        limits = np.full(patterns.shape[1], max_event)
        if name == "natural":
            limits[12:] = max_miss
        for start in range(0, TRIALS, 500):
            stop = min(start + 500, TRIALS)
            draws = rng.multinomial(n, probabilities, size=stop-start)
            group_pass[start:stop] = ((draws @ patterns) <= limits).all(axis=1)
        population_rates[name] = float(group_pass.mean())
        all_pass &= group_pass
    rate = float(all_pass.mean())
    return {"originals_per_negative_population": n, "natural_positives_paired_to_negative_natural": n,
            "total_independent_originals_per_stage": 3*n, "max_FA_per_group_and_max_WM_per_condition": max_event,
            "min_ER_count_per_condition": n-max_miss, "candidate_joint_pass_trials": int(all_pass.sum()),
            "single_stage_conditional_frequency": rate, "simulation_standard_error_only": math.sqrt(rate*(1-rate)/TRIALS),
            "two_independent_identical_stages_product_illustration": rate**2,
            "simulated_population_pass_frequencies": population_rates}


def main():
    groups, observed = profiles()
    result = {
        "purpose": "Exploratory point-distribution sample-size sensitivity for rotation plus a fixed returned BCH_5 gate",
        "input_records_sha256": RECORDS_SHA256, "run_metadata_sha256": RUN_SHA256,
        "records_relative_to_project": (RUN/"records.jsonl").relative_to(STUDY).as_posix(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "software": {"python": sys.version.split()[0], "numpy": np.__version__}, "conditions_in_order": CONDITIONS,
        "seed_per_scenario": SEED, "trials_per_scenario": TRIALS, "family_size": FAMILY, "single_tail_alpha": TAIL,
        "family_definition": "Two configurations x six conditions x 12 registered directional bounds. The joint event applies only to the named candidate.",
        "method": "Within each population sample original profiles with replacement. All six conditions stay together. Natural negative and corresponding positive observations stay on the same original.",
        "profile_columns": "All groups first six FA. Natural additionally has six WM followed by six 1-ER.",
        "assumptions": [
            "Development empirical profile frequencies are assumed to be the population probabilities. Parameter uncertainty, model selection optimism and distribution shift are omitted.",
            "Simulated originals are i.i.d. across originals within each population; populations and the two future stage samples are independent draws from these same distributions.",
            "Two-stage product assumes unaltered candidate, scope, N and rule and nonoverlapping independent future datasets. No independent result records have been accessed.",
            "All sizes are sensitivity scenarios. A larger N requires a separate prospective design and sufficient disjoint sources; this calculation does not change a registered N. The larger samples extrapolate from only 4,000 development originals per population.",
            "MC standard error describes simulation noise only. It is not a confidence interval for actual prospective PASS probability."
        ],
        "observed_profile_counts": observed, "scenarios": [simulate(n, groups) for n in (3000, 4000, 6000)],
    }
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if OUTPUT.exists():
        require(OUTPUT.read_text(encoding="utf-8") == content, "Existing result differs from this calculation")
    else:
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    for case in result["scenarios"]:
        print(case["originals_per_negative_population"], case["max_FA_per_group_and_max_WM_per_condition"],
              case["min_ER_count_per_condition"], case["candidate_joint_pass_trials"],
              case["single_stage_conditional_frequency"], flush=True)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
