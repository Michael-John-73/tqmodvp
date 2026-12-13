"""We audit decision boundaries, view order, archived packets, and raw logits."""
from datetime import datetime, timedelta
from itertools import permutations
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V7 = ROOT / "trustmark_q_rule_study_v7"
sys.path.insert(0, str(V7))
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
from audit_scalar_packets import DataLayer, scalar_rules
from gpu_observations import CONDITIONS, TraceReader
from rules import apply_rules, RULE_NAMES

PHASES = ("development", "fresh", "external_generated")
BOUNDS = (17, 20, 23)
REG = V7 / "results" / "registration.json"
START = time.monotonic()
STAMP = datetime.now().astimezone()
last_progress = -10.0


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def progress(task, done, total, tick):
    global last_progress
    now = datetime.now().astimezone()
    elapsed = time.monotonic() - tick
    if time.monotonic() - last_progress < 1 and 0 < done < total:
        return
    last_progress = time.monotonic()
    ratio = done / total
    eta = (now + timedelta(seconds=elapsed * (1-ratio) / ratio)).strftime("%H:%M:%S") if done else "--:--:--"
    width = int(18 * ratio)
    print(f"\r{task:<15} [{'#'*width}{'.'*(18-width)}] {done}/{total} start {STAMP:%H:%M:%S} "
          f"now {now:%H:%M:%S} elapsed {time.monotonic()-START:.1f}s ETA {eta}    ", end="", flush=True)


def fixtures():
    # We specify expected outcomes by hand for the primary rule in the initial view order.
    # We check the typed decision interface here and check receiver-reachable patterns on archived packets.
    def view(schema=1, key=0, hard=3, cost=.035):
        row = np.zeros(77, dtype=np.uint8)
        row[0:2] = [int(schema >= 0), max(0, schema)]
        if schema >= 0:
            row[2:2+(40, 61, 68, 75)[schema]] = key
        return row, hard, np.float32(cost)

    def make(name, items, nearest, primary):
        data = [view(-1, hard=97, cost=1)] * 4
        for index, value in enumerate(items):
            data[index] = value
        raw = np.ones((4, 100), dtype=np.uint8)
        for j, (wire, _, _) in enumerate(data):
            if wire[0]:
                raw[j, :61] = wire[2:63]
        if nearest is not None:
            raw[1, :61] = 0
            raw[1, :nearest] = 1
        return (name, np.stack([x[0] for x in data]), np.array([x[1] for x in data], np.int16),
                np.array([x[2] for x in data], np.float32), raw, primary)

    cases = [make("empty", [], None, None), make("one_non_target", [view(0)], None, None),
             make("self_does_not_support", [view(hard=4, cost=.04)], None, None),
             make("other_schema_first", [view(0,1), view()], None, 0),
             make("conflicting_qualified_payloads", [view(), view(key=1)], None, None),
             make("qualified_duplicate", [view(), view()], None, 0),
             make("ineligible_competitor", [view(), view(key=1, hard=6, cost=.12)], None, 0)]
    for hard in range(1, 7):
        cases.append(make(f"hard_{hard}", [view(hard=hard, cost=.001)], None, 0 if hard <= 3 else None))
    for boundary in (.022,.035,.050,.080):
        val = np.float32(boundary)
        for mark, c in (("below", np.nextafter(val, np.float32(0))), ("equal", val),
                        ("above", np.nextafter(val, np.float32(1)))):
            with_support = boundary == .080
            soft_limit = np.float32(.080 if with_support else .035)
            cases.append(make(f"soft_{boundary}_{mark}", [view(hard=5 if with_support else 2, cost=c)],
                              20 if with_support else None, 0 if c <= soft_limit else None))
    for boundary in BOUNDS:
        for dis in (boundary-1, boundary, boundary+1):
            cases.append(make(f"support_{boundary}_{dis}", [view(hard=5, cost=.080)], dis,
                              0 if dis <= 20 else None))
    return cases


def fixture_audit():
    cases = fixtures()
    invariant = set(RULE_NAMES) - {"official_first", "base_schema", "first_schema_gate", "continue_schema"}
    arrays = [[], [], [], []]
    expected = []
    tags = []
    for name, views, distances, costs, raw, primary in cases:
        for perm in permutations(range(4)):
            order = list(perm)
            cur = views[order]
            bitstrings = ["".join(map(str, x[:61].tolist())) for x in raw[order]]
            routes = [None if not v[0] else (int(v[1]), "".join(map(str, v[2:2+(40,61,68,75)[v[1]]].tolist()))) for v in cur]
            cand = [r[1] if r is not None and r[0] == 1 else None for r in routes]
            ref = scalar_rules(routes,cand,bitstrings,distances[order],costs[order])
            if ref["joint_evidence"] != (None if primary is None else (1, str(primary)*61)):
                raise AssertionError(f"Hand-coded boundary disagrees with scalar reference: {name} {perm}")
            wanted = np.zeros((len(RULE_NAMES), 77), dtype=np.uint8)
            wanted[:,1] = 255
            for j,arm in enumerate(RULE_NAMES):
                if ref[arm] is not None:
                    schema,bits = ref[arm]
                    wanted[j,0:2] = 1,schema
                    wanted[j,2:2+len(bits)] = np.frombuffer(bits.encode(), dtype=np.uint8)-48
            expected.append(wanted)
            tags.append(f"{name}/{perm}")
            for out,arr in zip(arrays,(cur,distances[order],costs[order],raw[order])):
                out.append(arr)
    args = [torch.as_tensor(np.stack(arr), device="cuda") for arr in arrays]
    actual = torch.stack(list(apply_rules(*args).values()), dim=1)
    if not torch.equal(actual, torch.as_tensor(np.stack(expected),device="cuda")):
        bad = (actual != torch.as_tensor(np.stack(expected),device="cuda")).any(-1).nonzero()[0].tolist()
        raise AssertionError(f"Receiver boundary mismatch {tags[bad[0]]}/{RULE_NAMES[bad[1]]}")
    arrays_actual = actual.reshape(len(cases),24,len(RULE_NAMES),77)
    diff_order = (arrays_actual != arrays_actual[:, :1]).any(-1).sum((0,1)).tolist()
    order_changes = dict(zip(RULE_NAMES, diff_order))
    if any(order_changes[a] for a in invariant) or any(order_changes[a] == 0 for a in set(RULE_NAMES)-invariant):
        raise AssertionError("Order-sensitive/insensitive control failed")
    return dict(cases=len(cases), case_names=[row[0] for row in cases], permutations=24, rules=len(RULE_NAMES),
                compared_output_records=len(tags)*len(RULE_NAMES), mismatch_records=0,
                full_bytes_per_record=77, order_variations_vs_canonical=order_changes)


def archive_audit():
    stats = {}
    masks = ~torch.eye(4, dtype=torch.bool, device="cuda")[None]
    reg = sha(REG)
    for phase in PHASES:
        folder = V7 / "results" / phase
        if json.loads((folder/"complete.json").read_bytes())["registration"] != reg:
            raise ValueError("Unregistered phase")
        paths = sorted(folder.glob("part_*.npz"))
        total = torch.zeros(7, dtype=torch.int64, device="cuda")
        high = torch.zeros((), dtype=torch.int64, device="cuda")
        tick = time.monotonic()
        progress(phase,0,len(paths),tick)
        for j,path in enumerate(paths,1):
            receipt = json.loads(path.with_suffix(".json").read_bytes())
            if receipt["registration"] != reg or receipt["digest"] != sha(path):
                raise ValueError(f"Receipt mismatch at {path}")
            with np.load(path,allow_pickle=False) as part:
                views = torch.as_tensor(part["views"],device="cuda")
                packet = torch.as_tensor(part["packet"],device="cuda")
            shifts = torch.arange(7,-1,-1, device="cuda", dtype=torch.uint8)
            raw = ((packet.unsqueeze(-1) >> shifts) & 1).flatten(-2)[:,:,:61]
            valid = views[:,:,0].bool() & (views[:,:,1] == 1)
            candidate = views[:,:,2:63]
            match = (candidate[:,:,None] == candidate[:,None,:]).all(-1)
            near = (candidate[:,:,None] != raw[:,None,:]).sum(-1)
            duplicate = valid & (match & valid[:,None,:] & masks).any(-1)
            nearest = near.masked_fill(~masks,62).amin(-1)
            own_distance = (candidate != raw).sum(-1)
            high = torch.maximum(high, own_distance.masked_fill(~valid,0).amax())
            total += torch.stack([torch.full((),len(views),device="cuda",dtype=torch.long),
                                  valid.sum(), duplicate.sum(), (valid & (own_distance > 9)).sum(),
                                  *((duplicate & (nearest > cut)).sum() for cut in BOUNDS)])
            progress(phase,j,len(paths),tick)
        counts = total.tolist()
        stats[phase] = dict(input_rows=counts[0],valid_schema1_views=counts[1],duplicate_candidate_views=counts[2],
                            own_payload_max_distance=int(high),own_distance_above_9=counts[3],
                            duplicate_without_raw_support_by_cut=dict(zip(map(str,BOUNDS),counts[4:])))
        if any(counts[3:]):
            raise AssertionError(f"Duplicate-support bound contradicted in {phase}: {stats[phase]}")
    return stats


class RawLogitReader(TraceReader):
    @torch.inference_mode()
    def features(self, images):
        # We capture the four registered outputs before computing hard bits or reductions.
        saved = []
        previous = self.decoder._logits
        def capture(sample):
            logits = previous(sample)
            saved.append(logits.detach())
            return logits
        self.decoder._logits = capture
        try:
            features = super().features(images)
        finally:
            self.decoder._logits = previous
        if len(saved) != 4:
            raise AssertionError("Missing exact orientation logits")
        features["raw_logit"] = torch.stack(saved, 1)
        return features


def separate_recode(views, logits, layer):
    flat = views.reshape(-1,77)
    valid = flat[:,0].bool() & (flat[:,1] == 1)
    unique, indices = torch.unique(flat[:,2:63], dim=0, return_inverse=True)
    # We use the CPU reference for the algebra on unique messages and CUDA for row comparisons and sums.
    messages = ["".join(map(str,x)) for x in unique.cpu().tolist()]
    codewords = torch.as_tensor(layer.encode_binary(messages), device="cuda").bool()[indices,:96]
    z = logits.reshape(-1,100)[:,:96].double()
    mismatch = (z > 0) != codewords
    absolute = z.abs()
    denominator = absolute.sum(1)
    numerator = torch.where(mismatch,absolute,0).sum(1)
    costs = torch.where(valid & (denominator>0), numerator / denominator.clamp_min(1.e-290), 1)
    hard = torch.where(valid, mismatch.sum(1), 97)
    return hard.view(views.shape[:2]), costs.view(views.shape[:2])


def replay():
    path = V7/"results/development/part_000000.npz"
    receipt = json.loads(path.with_suffix(".json").read_bytes())
    reg = json.loads(REG.read_bytes())["contract"]
    manifest = V7/"development.jsonl"
    if sha(manifest)!=reg["manifests"]["development"] or sha(path)!=receipt["digest"] or receipt["registration"]!=sha(REG):
        raise ValueError("Unregistered replay inputs")
    rows = [json.loads(x) for x in manifest.read_text(encoding="utf-8-sig").splitlines()[:receipt["sources"]]]
    for row in rows:
        if sha(Path(row["path"]))!=row["sha256"]:
            raise ValueError("Source image digest changed")
    batch = json.loads((V7/"preflight.json").read_bytes())["batch"]
    reader = RawLogitReader()
    layer = DataLayer(100, False, 1)
    all_logits = []
    mismatch_counts = {}
    offset = 0
    peak_reference_error = 0.0
    near_threshold = 0
    tick=time.monotonic()
    npfile=HERE/"development_first_shard_raw_logits.npz"
    progress("raw-logit",0,receipt["n"],tick)
    with np.load(path,allow_pickle=False) as original:
        archived = {name:original[name] for name in original.files}
    for block in reader.device_blocks(rows,CONDITIONS,batch_size=batch):
        m = block["meta"]
        end = offset+len(m)
        sl = slice(offset,end)
        def count(name, neq):
            mismatch_counts[name] = mismatch_counts.get(name,0) + int(neq)
        for field,key in (("sid","source_id"),("population","population"),("condition","condition_id"),("observed","observed_sha256")):
            count(field, np.count_nonzero(archived[field][sl]!=np.array([row[key] for row in m])))
        def ref(key):
            return torch.as_tensor(archived[key][sl],device=reader.device)
        v,b,z=block["views"],block["bits"],block["raw_logit"]
        if not bool(torch.isfinite(z).all()):
            raise ValueError("Nonfinite neural outputs")
        all_logits.append(z.detach().cpu().numpy())
        h,c=separate_recode(v,z,layer)
        cost,distance=block["soft_cost"],block["correction_count"]
        count("stored_views", (v!=ref("views")).any(-1).sum())
        shifts=torch.arange(7,-1,-1,device=reader.device,dtype=torch.uint8)
        raw=((ref("packet").unsqueeze(-1)>>shifts)&1).flatten(-2)[:,:,:100]
        count("stored_packet", ((z>0)!=raw).any(-1).sum())
        count("stored_distance", (distance!=ref("distance")).sum())
        count("stored_targets", (block["expected_bits"]!=ref("expected")).any(-1).sum())
        count("raw_sign_vs_staged", ((z>0)!=b).any(-1).sum())
        count("official_reencoded_distance", (h!=distance).sum())
        count("stored_cost_beyond_tolerance", ((cost-ref("cost")).abs()>2.e-7).sum())
        err=(cost.double()-c).abs()
        peak_reference_error=max(peak_reference_error,float(err.max()))
        count("fp64_cost_beyond_tolerance", (err>2.e-7).sum())
        for cut in (.022,.035,.050,.080):
            rounded=float(np.float32(cut))
            count("threshold_side_fp64", ((cost<=rounded)!=(c<=rounded)).sum())
            count("threshold_side_stored", ((cost<=rounded)!=(ref("cost")<=rounded)).sum())
            near_threshold+=int(((cost-rounded).abs()<=2.e-7).sum())
        outputs=torch.stack(list(apply_rules(v,distance,cost,b).values()),1)
        correct=(outputs[:,:,1]==1) & (outputs[:,:,2:63]==block["expected_bits"][:,None]).all(-1)
        positive=torch.tensor([x["population"]=="positive" for x in m],device=reader.device)
        accepted=outputs[:,:,0].bool()
        labels=accepted.to(torch.uint8)+(accepted & positive[:,None] & correct).to(torch.uint8)
        count("stored_decision_events", (labels!=ref("outcome")).sum())
        offset=end
        progress("raw-logit",offset,receipt["n"],tick)
    if offset!=receipt["n"]:
        raise AssertionError("Incomplete shard replay")
    with npfile.with_suffix(".part").open("wb") as stream:
        np.savez(stream,raw_logits=np.concatenate(all_logits), **{key:archived[key] for key in ("sid","condition","population","observed","views","expected","cost","distance")})
    os.replace(npfile.with_suffix(".part"),npfile)
    return dict(scope="Development first fixed registered shard; natural unmarked and paired Q-marked; not a population performance sample.",
                independent_sources=len(rows),input_rows=offset,orientations=4,logits_per_orientation=100,
                original_part_sha256=receipt["digest"], raw_logit_archive=npfile.name, raw_logit_sha256=sha(npfile),
                batch=batch, tolerance_abs=2.e-7, max_fp64_reference_error=peak_reference_error,
                views_within_tolerance_of_cut_summed_over_four_cuts=near_threshold, mismatch_counts=mismatch_counts)


def main():
    print(f"Command: & '{sys.executable}' -B -u '{Path(__file__).resolve()}'\nStart {STAMP.isoformat(timespec='seconds')}",flush=True)
    if not torch.cuda.is_available() or "5080" not in torch.cuda.get_device_name():
        raise RuntimeError("This run requires local CUDA RTX 5080")
    registered=json.loads(REG.read_bytes())["contract"]["source_sha256"]
    for path in (V7/"rules.py", V7/"gpu_observations.py", ROOT/"trustmark_q_feasibility_v6/gpu_optimization/gpu_ecc_exact.cu",
                 V7/"preflight.json", ROOT/"local_5080/models/decoder_Q.ckpt", ROOT/"local_5080/models/encoder_Q.ckpt"):
        if sha(path)!=registered[str(path.relative_to(ROOT))]:
            raise ValueError(f"Registered dependency changed: {path.name}")
    torch.cuda.reset_peak_memory_stats()
    info=dict(started=STAMP.isoformat(), cuda_device=torch.cuda.get_device_name(),
              torch=torch.__version__, total_vram_bytes=torch.cuda.get_device_properties(0).total_memory,
              registration_sha256=sha(REG), engineering_script_sha256=sha(Path(__file__)),
              scalar_reference_sha256=sha(V7/"audit_scalar_packets.py"))
    tick=time.monotonic()
    progress("boundaries",0,1,tick)
    info["boundaries"]=fixture_audit()
    progress("boundaries",1,1,tick)
    info["archive_duplicate"]=archive_audit()
    info["raw_replay"]=replay()
    info["status"]="FAIL" if any(info["raw_replay"]["mismatch_counts"].values()) else "PASS"
    info["peak_torch_reserved_bytes"]=torch.cuda.max_memory_reserved()
    info["completed"]=datetime.now().astimezone().isoformat(timespec="seconds")
    dump(HERE/"engineering_results.json",info)
    print(f"\nCompleted {info['completed']} {info['status']}",flush=True)
    if info["status"]!="PASS":
        raise SystemExit(1)


if __name__=="__main__":
    import msvcrt
    import traceback
    with (HERE/"engineering.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise SystemExit("Engineering audit is already running") from exc
        try:
            main()
        except Exception:
            (HERE/"engineering_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
