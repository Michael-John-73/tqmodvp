"""We replay submission order on the same originals after the frozen primary test."""
import json
from pathlib import Path

import numpy as np
import torch

from decisions import CONDITIONS, FIXED, METRICS, POPS, RADII, SCHEDULED, blind_returns


ORDERS = {"swap_first_two": (1, 0, 2, 3, 4, 5), "reverse_six": (5, 4, 3, 2, 1, 0)}


def _test_panels(manifest):
    panels = {}
    for line in Path(manifest).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        s, population = row["source_id"], row["population"]
        negative = "negative_" + population
        if row["split"] != "test" or s in panels or negative not in POPS[:3]:
            raise ValueError("Order replay requires distinct sealed test originals")
        if row["can_embed"] is not (population == "natural"):
            raise ValueError("Mismatched natural pair eligibility")
        panels[s] = (negative, "positive") if row["can_embed"] else (negative,)
    if {p for ps in panels.values() for p in ps} != set(POPS):
        raise ValueError("Incomplete test populations")
    return panels


def _frozen_names(frozen):
    if not isinstance(frozen, dict) or set(frozen) != {"fixed", "scheduled"}:
        raise ValueError("A locked calibration nomination is required")
    for role, allowed in (("fixed", FIXED), ("scheduled", SCHEDULED)):
        row = frozen[role]
        if (not isinstance(row, dict) or set(row) != {"name", "k"} or row["name"] not in allowed
                or type(row["k"]) is not int or row["k"] not in range(1, 7)):
            raise ValueError("Unknown frozen policy or operating cap")
    return list(dict.fromkeys(("fixed_3", frozen["fixed"]["name"], frozen["scheduled"]["name"])))


def _outcomes(v, distance, names, truth, positive):
    # We keep radius[j] fixed to position j as we permute the edits.
    decisions = torch.stack([blind_returns(v, distance, RADII[n]) for n in names], dim=1)
    payload = v[..., 2:63].reshape(len(v), 24, 61)
    chosen = payload[torch.arange(len(v), device=v.device)[:, None, None], decisions.clamp_min(0)]
    accepted = decisions >= 0
    exact = accepted & positive[:, None, None] & (chosen == truth[:, None, None, :]).all(-1)
    return accepted.byte() + exact.byte()


@torch.inference_mode()
def compute(paths, manifest, frozen, progress=None):
    """We score two specified sensitivity orders on the same complete originals and CUDA packets."""
    names = _frozen_names(frozen)
    roster = _test_panels(manifest)
    seen = set()
    paths = list(paths)
    # We index this array by order, metric, arm, cap, then registered, alternate, added, and removed events.
    counts = torch.zeros(len(ORDERS), len(METRICS), len(names), 6, 4, dtype=torch.long, device="cuda")
    denominators = torch.zeros(len(METRICS), dtype=torch.long, device="cuda")
    for part_index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as z:
            keys = list(zip(*(z[key].tolist() for key in ("sid", "population", "condition")), strict=True))
            lookup = {key: i for i, key in enumerate(keys)}
            sources = list(dict.fromkeys(s for s, _, _ in keys))
            if (not sources or len(lookup) != len(keys) or any(s in seen or s not in roster for s in sources)):
                raise ValueError("Duplicate, unregistered or missing observations")
            panels = [(s, p) for s in sources for p in roster[s]]
            if set(lookup) != {(s, p, c) for s, p in panels for c in CONDITIONS}:
                raise ValueError("Incomplete source/population/condition panel")
            seen.update(sources)
            index = torch.tensor([[lookup[s, p, c] for c in CONDITIONS] for s, p in panels], device="cuda")
            v, d, truth = (torch.as_tensor(z[k], device="cuda")[index] for k in ("views", "distance", "expected"))
            pop = torch.tensor([POPS.index(p) for _, p in panels], device="cuda")
            if v.shape[1:] != (6, 4, 77) or d.shape[1:] != (6, 4) or truth.shape[1:] != (6, 61):
                raise ValueError("Malformed source packet shapes")
            if (truth != truth[:, :1]).any().item() or (truth > 1).any().item() or truth[pop != 3].any().item():
                raise ValueError("Mismatched scoring payload")
            truth = truth[:, 0, :]
            canonical = _outcomes(v, d, names, truth, pop == 3)
            for order_ix, permutation in enumerate(ORDERS.values()):
                perm = list(permutation)
                alternative = _outcomes(v[:, perm], d[:, perm], names, truth, pop == 3)
                for metric_ix, metric in enumerate(METRICS):
                    members = pop == min(metric_ix, 3)
                    before = canonical[members] == (2 if metric == "ER" else 1)
                    after = alternative[members] == (2 if metric == "ER" else 1)
                    if order_ix == 0:
                        denominators[metric_ix] += members.sum()
                    counts[order_ix, metric_ix] += torch.stack(
                        (before.sum(0), after.sum(0), (~before & after).sum(0), (before & ~after).sum(0)), -1)
        if progress:
            progress(part_index + 1, len(paths))
    if seen != roster.keys():
        raise ValueError("Order replay omitted sealed sources")
    counts, denominators = counts.tolist(), denominators.tolist()
    output = {"analysis": "descriptive_order_sensitivity", "frozen": frozen,
              "canonical_conditions": list(CONDITIONS),
              "radius_assignment": "same frozen radius at each ordinal position for every order",
              "scope": "same test sources; all six caps are diagnostic; no selection, inferential bounds or hypothesis verdict",
              "orders": {}}
    for o, (order_name, permutation) in enumerate(ORDERS.items()):
        policies = {}
        for a, name in enumerate(names):
            by_cap = {}
            for j in range(6):
                cells = {}
                for m, metric in enumerate(METRICS):
                    base, alternate, added, removed = counts[o][m][a][j]
                    gains, losses = (added, removed) if metric == "ER" else (removed, added)
                    cells[metric] = {"n": denominators[m], "canonical_count": base, "alternate_count": alternate,
                                     "favorable_gains": gains, "favorable_losses": losses,
                                     "alternate_minus_canonical": alternate-base}
                by_cap[str(j+1)] = cells
            policies[name] = by_cap
        output["orders"][order_name] = {"conditions": [CONDITIONS[i] for i in permutation], "policies": policies}
    return output


def verify_against_primary(sensitivity, independent):
    """We check the repeated registered-order counts against the completed primary score."""
    if independent.get("status") != "MEASURED" or sensitivity["frozen"] != independent["frozen"]:
        raise ValueError("Frozen primary score missing or differs")
    if (set(sensitivity["orders"]) != set(ORDERS) or sensitivity["canonical_conditions"] != list(CONDITIONS)
            or set(independent["metrics"]) != set(_frozen_names(independent["frozen"]))):
        raise ValueError("Unregistered primary policy or sensitivity order")
    count = 0
    for order_name, sequence in sensitivity["orders"].items():
        if sequence["conditions"] != [CONDITIONS[i] for i in ORDERS[order_name]]:
            raise ValueError("Order permutation differs")
        if sequence["policies"].keys() != independent["metrics"].keys():
            raise ValueError("Sensitivity policy membership differs")
        for policy, caps in sequence["policies"].items():
            if set(caps) != {str(k) for k in range(1, 7)}:
                raise ValueError("Incomplete sensitivity caps")
            for cap, cells in caps.items():
                if set(cells) != set(METRICS):
                    raise ValueError("Incomplete sensitivity metrics")
                for metric, cell in cells.items():
                    primary = independent["metrics"][policy][cap][metric]
                    n, before, after = cell["n"], cell["canonical_count"], cell["alternate_count"]
                    gains, losses = cell["favorable_gains"], cell["favorable_losses"]
                    added, removed = (gains, losses) if metric == "ER" else (losses, gains)
                    delta = after - before
                    if (n != primary["n"] or before != primary["count"] or not 0 <= removed <= before <= n
                            or not 0 <= added <= n-before or after != before+added-removed
                            or delta != cell["alternate_minus_canonical"]):
                        raise ValueError("Order replay disagrees with primary counts or paired accounting")
                    count += 1
    return {"verified_cells_across_orders": count, "result": "PASS"}
