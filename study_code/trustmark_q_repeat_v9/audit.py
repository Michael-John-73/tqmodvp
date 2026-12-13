"""We independently recount and export the frozen result on the CPU."""
import csv
import io
import os
from pathlib import Path

import numpy as np

from decisions import CONDITIONS, METRICS, RADII, verify_intervals_and_pairs


def recount(paths, result, progress=None):
    """We use a per-original, per-round state machine that is independent of the CUDA receiver."""
    from collections import Counter, defaultdict
    counts, population_n, discordant = Counter(), Counter(), Counter()
    seen = set()
    names = list(result["metrics"])
    for part_index, path in enumerate(paths, 1):
        with np.load(path, allow_pickle=False) as z:
            grouped = defaultdict(dict)
            # We read each compressed NPZ field once per shard.
            sid, populations, edits = (z[k].tolist() for k in ("sid", "population", "condition"))
            views, distances, truth = (z[k] for k in ("views","distance","expected"))
            for i, (s, p, c) in enumerate(zip(sid, populations, edits, strict=True)):
                if c in grouped[(s,p)]:
                    raise ValueError("Duplicated observation in independent audit")
                grouped[(s,p)][c] = i
            for key, cells in grouped.items():
                if key in seen or set(cells) != set(CONDITIONS):
                    raise ValueError("Overlapping or incomplete panel in independent audit")
                seen.add(key)
                pop = key[1]
                population_n[pop] += 1
                sequence = [cells[c] for c in CONDITIONS]
                target = truth[sequence[0]].astype(np.uint8).tobytes()
                alternatives = {}
                # We compute the round-level candidate payloads once per distinct registered radius.
                for j, idx in enumerate(sequence):
                    for r in {RADII[name][j] for name in names}:
                        payloads = {view[2:63].tobytes() for view, d in zip(views[idx], distances[idx], strict=True)
                                    if view[0] == 1 and view[1] == 1 and int(d) <= r}
                        alternatives[j,r] = next(iter(payloads)) if len(payloads) == 1 else None
                recoveries = {}
                for name in names:
                    terminal = None
                    er = []
                    for j, r in enumerate(RADII[name]):
                        if terminal is None:
                            terminal = alternatives[j,r]
                        exact = terminal is not None and terminal == target and pop == "positive"
                        er.append(exact)
                        if terminal is not None:
                            metric = ("ER" if exact else "WM") if pop == "positive" else "FA_" + pop.removeprefix("negative_")
                            counts[name, j+1, metric] += 1
                    recoveries[name] = er
                if pop == "positive" and "paired_ER" in result:
                    a = recoveries[result["frozen"]["scheduled"]["name"]]
                    for role, base in (("selected_fixed", result["frozen"]["fixed"]["name"]), ("reference_d3", "fixed_3")):
                        for k, (ea, eb) in enumerate(zip(a, recoveries[base], strict=True),1):
                            if ea != eb:
                                discordant[role,k,"gains" if ea else "losses"] += 1
        if progress:
            progress(part_index, len(paths))
    if dict(population_n) != result["denominators"]:
        raise ValueError("Independent source denominators differ")
    for name, caps in result["metrics"].items():
        for k, cells in caps.items():
            for metric, cell in cells.items():
                if counts[name, int(k), metric] != cell["count"]:
                    raise ValueError(f"Independent event disagreement: {name}/{k}/{metric}")
    for role, rows in result.get("paired_ER", {}).items():
        for entry in rows:
            for side in ("gains","losses"):
                if discordant[role,entry["cap"],side] != entry[side]:
                    raise ValueError(f"Independent paired event disagreement: {role}")
    ref = verify_intervals_and_pairs(result)
    return {"verified_source_populations":sum(population_n.values()), "verified_round_inputs":len(CONDITIONS)*len(seen),
            "verified_policies":names, **ref}


def _write(path, content):
    raw = content.encode("utf-8")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing published output differs: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def _csv(path, rows):
    columns = list(rows[0])
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    _write(path, out.getvalue())


def write_report(work, calibration, independent, audit, sensitivity=None):
    directory = Path(work) / "report"
    directory.mkdir(exist_ok=True)
    phases = [("calibration", calibration)] + ([("test", independent)] if independent else [])
    cells, depths, mechanisms = [], [], []
    for phase, result in phases:
        for name, qual in result["qualification"].items():
            for k, state in enumerate(qual["by_cap"], 1):
                depths.append(dict(phase=phase,policy=name,cap=k,state=state,
                                   certified_prefix=qual["certified_prefix"],largest_passing_cap=qual["largest_passing_cap"]))
                for metric in METRICS:
                    cells.append(dict(phase=phase,policy=name,cap=k,metric=metric,**result["metrics"][name][str(k)][metric]))
            for pop, series in result["mechanism"][name].items():
                for statistic, seq in series.items():
                    for k, value in enumerate(seq, 1):
                        mechanisms.append(dict(phase=phase,policy=name,population=pop,cap=k,statistic=statistic,value=value))
    _csv(directory/"endpoints.csv", cells)
    _csv(directory/"caps.csv", depths)
    _csv(directory/"first_returns.csv", mechanisms)
    lines = ["# TrustMark-Q 순차 검사 상한 독립 평가", "",
             "수신기는 원본별로 등록한 순서를 따르고 첫 비충돌 수락에서 종료한다. 표의 상한은 1회부터 연속으로 다섯 제약을 통과한 마지막 횟수다.",
             "", "| 분할 | 규칙 | 연속 통과 상한 | 개별 통과 횟수 |", "|---|---|---:|---|"]
    for phase, result in phases:
        for name, qual in result["qualification"].items():
            lines.append(f"| {phase} | {name} | {qual['certified_prefix']} | {qual['passing_caps']} |")
    lines.append("")
    if independent is None:
        lines.append("보정에서 두 규칙군의 후보를 함께 등록할 수 없어 독립 시험을 열지 않았다. 독립 유효성과 우위는 미평가다.")
    else:
        f, comparison = independent["frozen"], independent["comparison"]
        lines += [f"보정에서 선택한 고정 규칙은 {f['fixed']['name']} (K={f['fixed']['k']}), 회차별 규칙은 {f['scheduled']['name']} (K={f['scheduled']['k']})였다.", "",
                  "독립 비교 판정은 **" + comparison["verdict"] + "**이다.",
                  {"LARGER_VALIDATED_OPERATING_RANGE":"회차별 규칙이 등록 경로에서 더 긴 연속 유효 범위를 확인했다.",
                   "HIGHER_EXACT_RECOVERY_AT_MATCHED_VALIDATED_CAP":"동일한 등록 상한에서 두 규칙이 공동 제약을 재현했고 회차별 규칙의 대응 정확 복원율이 유의하게 높았다.",
                   "NO_DEMONSTRATED_SUPERIORITY":"등록한 기준으로 회차별 규칙의 우위를 입증하지 못했다. 유보·미달과 각 규칙의 절대 유효 범위는 표에서 개별 확인한다."}[comparison["verdict"]],
                  "", "고정 규칙의 확정 위반 회차는 " + str(comparison["fixed_failure_witness_caps"]) + "이다."]
        pairs = [dict(comparator=role, **row) for role, rows in independent["paired_ER"].items() for row in rows]
        _csv(directory/"paired_ER.csv", pairs)
        order_rows = [dict(order=order, policy=name, cap=int(cap), metric=metric, **cell)
                      for order, experiment in sensitivity["orders"].items()
                      for name, caps in experiment["policies"].items()
                      for cap, metrics in caps.items() for metric, cell in metrics.items()]
        _csv(directory/"order_sensitivity.csv", order_rows)
        lines += ["", "순서를 바꿔 같은 원본을 재판정한 기술적 민감도는 order_sensitivity.csv에 수록했다. 원래 등록 순서에서만 주 판정을 내렸다."]
    lines += ["", "표본 분모는 원본이다. 동일 원본의 6개 편집본이 등록 순서로 공급되는 조건에 적용한다. 새 동작점은 별도 보정과 독립 평가가 필요하다.",
              "", "원시 사건의 독립 재집계 및 통계 검산 결과는 " + audit["result"] + "이다."]
    _write(directory/"결과보고.md", "\n".join(lines)+"\n")
