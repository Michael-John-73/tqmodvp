"""We recalculate the post hoc order table from the anonymized test records."""

import argparse
import csv
import io
from itertools import permutations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from reproduce_sequential import decide, json_value


def verify(data_path):
    records_path = Path(__file__).resolve().parent / "records" / "test.npz"
    with np.load(records_path, allow_pickle=False) as records:
        candidate, distance, truth, group = (
            records[k] for k in ("candidate", "distance", "truth_match", "population")
        )
    with ZipFile(data_path) as archive:
        contract = json_value(archive, "registration")["payload"]["contract"]
        frozen = json_value(archive, "freeze")["payload"]["frozen"]
        with io.TextIOWrapper(archive.open("S7/posthoc_order_replay.csv"), encoding="utf-8-sig") as table:
            rows = {(r["policy"], int(r["order_id"])): r for r in csv.DictReader(table)}
    masks = [group == i for i in range(4)]
    versions = contract["conditions"]
    source = np.arange(len(group))
    targets = [("fa", suffix, mask) for suffix, mask in zip(
        ("natural", "generated", "other_watermark"), masks[:3], strict=True
    )] + [("wm", "", masks[3]), ("er", "", masks[3])]
    for name in (frozen["fixed"]["name"], frozen["scheduled"]["name"]):
        radii = contract["radii"][name]
        for order_id, order in enumerate(permutations(range(len(versions))), 1):
            first, angle = decide(candidate[:, order, :], distance[:, order, :], radii)
            actual_version = np.asarray(order)[np.minimum(first, 5)]
            # We score truth after the blind decision fixes the first return.
            correct = masks[3] & truth[source, actual_version, angle]
            expected = rows.pop((name, order_id))
            observed_order = " > ".join(versions[i] for i in order)
            if expected["version_order"] != observed_order:
                raise ValueError((name, order_id, observed_order))
            if expected["last_version"] != versions[order[-1]] or expected["registered_order"] != str(order_id == 1):
                raise ValueError((name, order_id, "order labels"))
            for key, mask in zip(("natural", "generated", "other_watermark", "positive"), masks, strict=True):
                if int(mask.sum()) != int(expected[f"n_{key}"]):
                    raise ValueError((name, order_id, key, "denominator"))
            for metric, suffix, panel in targets:
                if metric == "er":
                    panel = panel & correct
                if metric == "wm":
                    panel = panel & ~correct
                early = (first < 3) & panel
                final = (first < 6) & panel
                key_suffix = f"_{suffix}" if suffix else ""
                values = {f"{metric}3{key_suffix}": early.sum(), f"{metric}6{key_suffix}": final.sum()}
                if metric == "er":
                    if order_id == 1:
                        registered = final
                    values.update(late_er_gains=(final & ~early).sum(), late_er_losses=(early & ~final).sum(),
                                  er6_gains_vs_registered=(final & ~registered).sum(),
                                  er6_losses_vs_registered=(registered & ~final).sum())
                else:
                    values[f"late_{metric}{key_suffix}"] = (final & ~early).sum()
                for key, actual in values.items():
                    if actual != int(expected[key]):
                        raise ValueError((name, order_id, key, int(actual), expected[key]))
    if rows:
        raise ValueError("Replay table contains extra rows")
    print("All 1,440 policy–order rows match the archived test records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_zip", type=Path)
    verify(parser.parse_args().data_zip)
