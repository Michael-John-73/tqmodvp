"""We verify sequential calibration, Table 5, and the registered decisions from the archived observations."""
import argparse
import csv
import io
import json
import math
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import beta, binomtest


HERE = Path(__file__).resolve().parent
METRICS = ("FA_natural", "FA_generated", "FA_other_watermark", "WM", "ER")


def check(condition, name):
    if not condition:
        raise ValueError(f"Verification failed: {name}")


def csv_rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(f"S7/{name}.csv").decode("utf-8-sig"))))


def json_value(archive, name):
    return json.loads(archive.read(f"S7/{name}.json"))


def decide(candidate, distance, radii):
    """We release the first nonconflicting payload using only the candidate observations."""
    eligible = (candidate > 0) & (distance <= np.array(radii)[None, :, None])
    first_angle = eligible.argmax(axis=2)
    first_id = np.take_along_axis(candidate, first_angle[:, :, None], axis=2)
    unambiguous = eligible.any(axis=2) & ~((candidate != first_id) & eligible).any(axis=2)
    first_round = np.where(unambiguous.any(axis=1), unambiguous.argmax(axis=1), 6)
    angle = first_angle[np.arange(len(candidate)), np.minimum(first_round, 5)]
    return first_round, angle


def score(records, radii):
    pop = records["population"]
    first, angle = decide(records["candidate"], records["distance"], radii)
    row = np.arange(len(pop))
    # We score ground truth after we fix the first return.
    correct = records["truth_match"][row, np.minimum(first, 5), angle] & (pop == 3)
    accepted = first[:, None] <= np.arange(6)
    events = [accepted[pop == j] for j in range(3)]
    for mask in (~correct, correct):
        events.append((accepted & mask[:, None])[pop == 3])
    return dict(zip(METRICS, events, strict=True))


@lru_cache(maxsize=None)
def bounds(x, n, tail):
    lo = 0.0 if x == 0 else beta.ppf(tail, x, n-x+1)
    hi = 1.0 if x == n else beta.isf(tail, x+1, n-x)
    return float(lo), float(hi)


def qualification(metric, lo, hi, limits):
    if metric == "ER":
        limit = limits["ER_all_positive"]
        return "PASS" if lo >= limit else "FAIL" if hi < limit else "INCONCLUSIVE"
    limit = limits["WM_all_positive"] if metric == "WM" else limits["FA_each_negative"]
    return "PASS" if hi <= limit else "FAIL" if lo > limit else "INCONCLUSIVE"


def check_phase(archive, phase, names, contract, family_size):
    ref = {(r["policy"], int(r["cap"]), r["metric"]): r for r in csv_rows(archive, "endpoints") if r["phase"] == phase}
    caps = {(r["policy"], int(r["cap"])): r for r in csv_rows(archive, "caps") if r["phase"] == phase}
    family = contract["absolute_family"]
    tail = family["alpha"] / (family["tails"] * family["caps"] * family["metrics"] * family_size)
    with np.load(HERE / "records" / f"{phase}.npz", allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    pop = data["population"]
    ordinal = data["ordinal"]
    check(data["candidate"].shape == data["distance"].shape == data["truth_match"].shape == (8000,6,4), "record dimensions")
    check(len(np.unique(ordinal)) == 6000 and all((pop == p).sum() == 2000 for p in range(4)), "cohort sizes")
    group_ids = [{*ordinal[pop == p]} for p in range(4)]
    check(group_ids[0] == group_ids[3] and sum(map(len, group_ids[:3])) == len(set.union(*group_ids[:3])), "source matching")
    metrics, ranking = {}, {}
    visited = set()
    for name in names:
        events = score(data, contract["radii"][name])
        metrics[name] = events
        contiguous = 0
        best_lower, worst_error = 0., 1.
        for k in range(1, 7):
            cells, values = [], {}
            for m, event in events.items():
                count, n = int(event[:, k-1].sum()), len(event)
                lower, upper = bounds(count, n, tail)
                status = qualification(m, lower, upper, contract["thresholds"])
                key = (name, k, m)
                ref_cell = ref[key]
                visited.add(key)
                check((count, n, status) == (int(ref_cell["count"]), int(ref_cell["n"]), ref_cell["status"]), key)
                check(math.isclose(lower, float(ref_cell["lower"]), abs_tol=1e-11) and
                      math.isclose(upper, float(ref_cell["upper"]), abs_tol=1e-11), f"interval {key}")
                values[m] = (lower, upper)
                cells.append(status)
            joint = "FAIL" if "FAIL" in cells else "PASS" if all(v == "PASS" for v in cells) else "INCONCLUSIVE"
            check(joint == caps[name,k]["state"], f"qualification {name} {k}")
            if contiguous == k-1 and joint == "PASS":
                contiguous = k
                best_lower = values["ER"][0]
                worst_error = max(values[m][1] for m in METRICS[:-1])
        check(contiguous == int(caps[name,6]["certified_prefix"]), f"prefix {name}")
        ranking[name] = (contiguous, best_lower, -worst_error)
    check(set(ref) == visited, "endpoint coverage")
    return metrics, ranking


def holm(values):
    out = [0.] * len(values)
    peak = 0.
    for i, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        peak = max(peak, min(1., values[index] * (len(values)-i)))
        out[index] = peak
    return out


def main(supplement):
    with ZipFile(supplement) as archive:
        contract = json_value(archive, "registration")["payload"]["contract"]
        frozen = json_value(archive, "freeze")["payload"]["frozen"]
        diag = json_value(archive, "paired_diagnostics")
        family = contract["absolute_family"]
        _, ranks = check_phase(archive, "calibration", contract["radii"], contract, family["calibration_arms"])
        for role, order in (("fixed","fixed_tie_order"), ("scheduled","scheduled_tie_order")):
            selected = max(contract[order], key=ranks.__getitem__)
            check(frozen[role] == {"name": selected, "k": ranks[selected][0]}, f"freeze {role}")
        fixed, schedule = [frozen[role]["name"] for role in ("fixed","scheduled")]
        names = list(dict.fromkeys([fixed, schedule, "fixed_3"]))
        test, test_ranks = check_phase(archive, "test", names, contract, family["test_arm_roles"])
        a, b = test[fixed]["ER"], test[schedule]["ER"]
        rows, raw = [], []
        for role, name in (("selected_fixed", fixed), ("reference_d3", "fixed_3")):
            peer = test[name]["ER"]
            for k in range(6):
                gain, loss = int((b[:,k] & ~peer[:,k]).sum()), int((~b[:,k] & peer[:,k]).sum())
                p = binomtest(gain, gain+loss).pvalue if gain+loss else 1.
                rows.append((role, k+1, gain, loss))
                raw.append(p)
        adjusted = holm(raw)
        reference = {(r["comparator"], int(r["cap"])): r for r in csv_rows(archive, "paired_ER")}
        print("Cap  Fixed ER  Scheduled ER  Gains  Losses  Holm p")
        for i, (role, k, g, l) in enumerate(rows):
            r = reference[role, k]
            check((g,l,len(b)) == (int(r["gains"]),int(r["losses"]),int(r["n"])), f"paired {role}/{k}")
            check(math.isclose(raw[i], float(r["exact_p"]), rel_tol=1e-10) and
                  math.isclose(adjusted[i], float(r["holm_p"]), rel_tol=1e-10), f"exact/Holm {role}/{k}")
            if role == "selected_fixed":
                print(f"{k:>3}  {int(a[:,k-1].sum()):>8}  {int(b[:,k-1].sum()):>12}  {g:>5}  {l:>6}  {adjusted[i]:.8g}")
        first_a = np.where(a.any(1), a.argmax(1), 6)
        first_b = np.where(b.any(1), b.argmax(1), 6)
        matrix = np.bincount(7*first_a+first_b, minlength=49).reshape(7,7)
        check(matrix.tolist() == diag["first_exact_joint_matrix_fixed_rows_scheduled_columns"], "first exact recovery")
        n, discordant = len(a), int((a[:,-1] != b[:,-1]).sum())
        check(discordant == 0 == diag["cap6_discordance"], "observed discordance")
        bound = -math.expm1(math.log(.05)/n)
        check(math.isclose(bound, diag["cap6_discordance_one_sided_pointwise_95_upper"]), "discordance bound")
        matched_k = frozen["fixed"]["k"]
        check(frozen["scheduled"]["k"] == matched_k == 6, "frozen equal-cap comparison")
        reproduced = all(test_ranks[frozen[role]["name"]][0] >= frozen[role]["k"] for role in frozen)
        _, _, gains, losses = rows[matched_k-1]
        superior = reproduced and gains > losses and adjusted[matched_k-1] <= contract["paired_family"]["alpha"]
        check(reproduced and not superior and diag["registered_verdict"] == "NO_DEMONSTRATED_SUPERIORITY", "R1/R2")
        print(f"R1: both frozen prefixes reproduced through {matched_k}. R2: superiority not demonstrated.")
        print(f"First exact recovery, scheduled later: {np.triu(matrix[:6,:6],1).sum()}; earlier: {np.tril(matrix[:6,:6],-1).sum()}.")
        print(f"Cap-six discordance: {discordant}/{n}; one-sided pointwise 95% upper bound {100*bound:.4f}%.")
        print("Verified 210 calibration and 60 test endpoint cells, 54 joint classifications, 12 paired tests and the positive transition matrix.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement", type=Path, help="Path to the companion Supplementary_Data.zip")
    main(parser.parse_args().supplement)
