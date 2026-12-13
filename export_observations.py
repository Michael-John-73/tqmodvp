"""We generate portable decision records from the sealed observation packets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


POPS = ["negative_natural", "negative_generated", "negative_other_watermark", "positive"]


def export(archive, destination):
    receipt = json.loads((archive / "complete.json").read_bytes())
    conditions = receipt["conditions"]
    panels = {}
    for name, expected_hash in receipt["parts"].items():
        path = archive / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Shard digest mismatch for {name}")
        with np.load(path, allow_pickle=False) as data:
            packets, distances, targets = (data[k] for k in ("views", "distance", "expected"))
            labels = zip(data["sid"].tolist(), data["population"].tolist(), data["condition"].tolist(), strict=True)
            for n, (source, pop, condition) in enumerate(labels):
                eligible = (packets[n, :, 0] == 1) & (packets[n, :, 1] == 1)
                if not np.all(eligible == (distances[n] < 97)):
                    raise ValueError("Unexpected schema/distance coding")
                # We preserve payload equality within each inspection with local pseudonyms.
                codes = np.zeros(4, dtype=np.uint8)
                matches = np.zeros(4, dtype=bool)
                candidates = {}
                for view in np.flatnonzero(eligible):
                    bits = packets[n, view, 2:63].tobytes()
                    codes[view] = candidates.setdefault(bits, len(candidates) + 1)
                    matches[view] = pop == "positive" and np.array_equal(packets[n, view, 2:63], targets[n])
                row = panels.setdefault((source, pop), {})
                if condition in row:
                    raise ValueError("Duplicate round in a source-population panel")
                row[condition] = (codes, distances[n].astype(np.uint8), matches)
    unique = sorted({key[0] for key in panels})
    if len(unique) != receipt["original_count"] or len(panels) * len(conditions) != receipt["image_edits"]:
        raise ValueError("Source coverage differs from collection receipt")
    # We assign local row numbers independently within each exported split.
    random_order = np.random.default_rng(921).permutation(len(unique))
    source_number = dict(zip(unique, random_order, strict=True))
    ordered = sorted(panels, key=lambda key: (source_number[key[0]], POPS.index(key[1])))
    codes, distances, matches = [], [], []
    for key in ordered:
        if set(panels[key]) != set(conditions):
            raise ValueError("Incomplete source-population panel")
        packet_codes, packet_distances, packet_matches = zip(*(panels[key][c] for c in conditions), strict=True)
        codes.append(packet_codes)
        distances.append(packet_distances)
        matches.append(packet_matches)
    np.savez_compressed(destination,
                        ordinal=np.array([source_number[s] for s, _ in ordered], dtype=np.uint16),
                        population=np.array([POPS.index(p) for _, p in ordered], dtype=np.uint8),
                        candidate=np.array(codes, dtype=np.uint8),
                        distance=np.array(distances, dtype=np.uint8),
                        truth_match=np.array(matches, dtype=bool))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path, help="One original study collection directory")
    parser.add_argument("output", type=Path, help="Output .npz file")
    args = parser.parse_args()
    export(args.collection, args.output)
