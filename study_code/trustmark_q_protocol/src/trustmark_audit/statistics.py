"""We score final image decisions and calculate exact binomial bounds within a Bonferroni family."""
from __future__ import annotations
import math
from collections import defaultdict


def _beta_fraction(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1., a - 1.
    c, d = 1., 1. - qab * x / qap
    if abs(d) < tiny: d = tiny
    d = 1. / d
    value = d
    for m in range(1, 10001):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d, c = 1. + aa * d, 1. + aa / c
        if abs(d) < tiny: d = tiny
        if abs(c) < tiny: c = tiny
        d = 1. / d
        value *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d, c = 1. + aa * d, 1. + aa / c
        if abs(d) < tiny: d = tiny
        if abs(c) < tiny: c = tiny
        d = 1. / d
        change = d * c
        value *= change
        if abs(change - 1.) < 3e-14: return value
    raise ArithmeticError("Incomplete beta did not converge")


def _beta_cdf(x, a, b):
    if x <= 0: return 0.
    if x >= 1: return 1.
    front = math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)
                     + a*math.log(x)+b*math.log1p(-x))
    if x < (a+1)/(a+b+2):
        value = front * _beta_fraction(a,b,x) / a
    else:
        value = 1 - front * _beta_fraction(b,a,1-x) / b
    return min(1., max(0., value))


def _beta_ppf(q, a, b):
    low, high = 0., 1.
    for _ in range(100):
        mid = (low+high)/2
        if _beta_cdf(mid,a,b) < q: low = mid
        else: high = mid
    return (low+high)/2


def clopper_pearson(successes, n, tail_alpha):
    """We use tail_alpha for each tail and return [0, 1] for n=0."""
    if type(n) is not int or type(successes) is not int or not 0 <= successes <= n:
        raise ValueError("Require integer counts 0 <= successes <= n")
    if not 0 < tail_alpha < .5:
        raise ValueError("tail_alpha must lie in (0,.5)")
    if n == 0: return 0., 1.
    lower = (0. if successes == 0 else math.exp(math.log(tail_alpha)/n)
             if successes == n else _beta_ppf(tail_alpha,successes,n-successes+1))
    upper = (1. if successes == n else -math.expm1(math.log(tail_alpha)/n)
             if successes == 0 else 1-_beta_ppf(tail_alpha,n-successes,successes+1))
    return lower, upper


def _combine(statuses):
    if "ERROR" in statuses: return "ERROR"
    if "FAIL" in statuses: return "FAIL"
    if not statuses or any(s != "PASS" for s in statuses): return "INCONCLUSIVE"
    return "PASS"


def _metric(k,n,tail,limit=None,direction="upper"):
    lower,upper = clopper_pearson(k,n,tail)
    if limit is None: status = "DESCRIPTIVE"
    elif n == 0: status = "INCONCLUSIVE"
    elif direction == "upper":
        status = "PASS" if upper <= limit else "FAIL" if lower > limit else "INCONCLUSIVE"
    else:
        status = "PASS" if lower >= limit else "FAIL" if upper < limit else "INCONCLUSIVE"
    return dict(successes=k,n=n,estimate=k/n if n else None,lower=lower,
                upper=upper,limit=limit,status=status)


def summarize_records(records, policy: dict) -> dict:
    """We count one row per image and reject repeated sources within a cell."""
    out = dict(status="INCONCLUSIVE",mode=None,family_size=0,tail_alpha=None,
               cells=[],settings={},h1="INCONCLUSIVE",h2="INCONCLUSIVE",
               h3=dict(status="INCONCLUSIVE",comparisons={}),errors=[])
    try:
        alpha,delta,rho,confidence = [float(policy.get(k,v)) for k,v in
            [("alpha",.01),("delta",.01),("rho",.90),("confidence",.95)]]
        if not all(0 < v < 1 for v in (alpha,delta,rho,confidence)):
            raise ValueError("alpha, delta, rho and confidence must lie in (0,1)")
        expected = policy.get("expected_populations")
        if expected is not None and (not isinstance(expected,list) or not expected
            or any(not isinstance(p,str) or not (p=="positive" or p.startswith("negative_")) for p in expected)):
            raise ValueError("expected_populations must list positive/negative_ populations")
    except (ValueError,TypeError) as exc:
        out.update(status="ERROR",errors=[str(exc)])
        return out
    groups,seen,modes = defaultdict(lambda: [0,0,0]),set(),set()
    latency_by_setting = defaultdict(lambda: [0.0,0])
    for i,row in enumerate(records):
        try:
            if not isinstance(row,dict): raise ValueError("record must be a dictionary")
            if row.get("error"): raise ValueError("execution error: "+str(row["error"]))
            values = [row.get(k) for k in ("split","source_id","setting_id","condition_id","population")]
            if any(not isinstance(v,str) or not v for v in values):
                raise ValueError("split/source_id/setting_id/condition_id/population require strings")
            split,source,setting,condition,population = values
            if population!="positive" and not population.startswith("negative_"):
                raise ValueError("unsupported population")
            if type(row.get("accepted")) is not bool: raise ValueError("accepted must be boolean")
            correct = row.get("correct")
            if correct is not None and type(correct) is not bool: raise ValueError("correct must be boolean or null")
            if population=="positive" and row["accepted"] and correct is None:
                raise ValueError("accepted positives require correctness ground truth")
            if correct is True and not row["accepted"]:
                raise ValueError("Unaccepted output cannot be correct recovery")
            if row.get("latency_ms") is not None and (not isinstance(row["latency_ms"], (int,float)) or not math.isfinite(row["latency_ms"]) or row["latency_ms"] < 0):
                raise ValueError("latency_ms must be finite and nonnegative")
            mode = row.get("mode")
            if mode not in ("real","synthetic"): raise ValueError("mode must be real or synthetic")
            identity = (split,source,setting,condition,population)
            if identity in seen: raise ValueError("duplicate source in split/setting/condition/population")
            seen.add(identity)
            modes.add(mode)
            counts = groups[(split,setting,condition,population)]
            counts[0] += 1
            counts[1] += row["accepted"]
            counts[2] += row["accepted"] and correct is True
            if row.get("latency_ms") is not None:
                latency_by_setting[setting][0] += row["latency_ms"]
                latency_by_setting[setting][1] += 1
        except (ValueError,TypeError) as exc: out["errors"].append(f"record {i}: {exc}")
    if len(modes)>1: out["errors"].append("real and synthetic observations cannot be combined")
    if out["errors"]:
        out["status"]="ERROR"
        return out
    out["mode"]=next(iter(modes)) if modes else None
    if not groups: return out
    declared_settings=policy.get("expected_settings")
    declared_conditions=policy.get("expected_conditions")
    declared_splits=policy.get("expected_splits")
    if declared_settings is not None and declared_conditions is not None and expected is not None:
        if not declared_settings or not declared_conditions or not declared_splits:
            out.update(status="ERROR",errors=["Empty declared evaluation scope"])
            return out
        if any(k[1] not in declared_settings or k[2] not in declared_conditions or k[0] not in declared_splits or k[3] not in expected for k in groups):
            out.update(status="ERROR",errors=["Observations outside declared scope"])
            return out
        family=len(declared_settings)*len(declared_conditions)*len(declared_splits)*sum(6 if p=="positive" else 2 for p in expected)
    else:
        family=sum(6 if key[3]=="positive" else 2 for key in groups)
    # We may select a development subset after examining the candidate-condition grid.
    # We retain the multiplicity correction for the entire grid.
    family = max(family, policy.get("minimum_family_size", 0))
    tail=(1-confidence)/family
    out.update(family_size=family,tail_alpha=tail,confidence=confidence)
    for (split,setting,condition,population),(n,accepted,correct) in sorted(groups.items()):
        if population=="positive":
            wrong=accepted-correct
            metrics=dict(wrong_payload=_metric(wrong,n,tail,delta),
                         exact_recovery=_metric(correct,n,tail,rho,"lower"),
                         error_among_accepted=_metric(wrong,accepted,tail))
            status=_combine([metrics["wrong_payload"]["status"],metrics["exact_recovery"]["status"]])
        else:
            metrics=dict(false_acceptance=_metric(accepted,n,tail,alpha))
            status=metrics["false_acceptance"]["status"]
        out["cells"].append(dict(cell_id=f"{split}|{setting}|{condition}|{population}",
            split=split,setting_id=setting,condition_id=condition,population=population,
            n=n,metrics=metrics,status=status))
    for setting in sorted({c["setting_id"] for c in out["cells"]}):
        cells=[c for c in out["cells"] if c["setting_id"]==setting]
        negatives=[c for c in cells if c["population"].startswith("negative_")]
        positives=[c for c in cells if c["population"]=="positive"]
        missing=[]
        cell_scope={(s,c) for s in declared_splits for c in declared_conditions} if declared_splits and declared_conditions else {(c["split"],c["condition_id"]) for c in cells}
        for split,condition in sorted(cell_scope):
            populations={c["population"] for c in cells if c["split"]==split and c["condition_id"]==condition}
            if expected:
                missing.extend(f"{split}|{condition}|{p}" for p in sorted(set(expected)-populations))
            else:
                if "positive" not in populations: missing.append(f"{split}|{condition}|positive")
                if not any(p.startswith("negative_") for p in populations): missing.append(f"{split}|{condition}|negative_*")
        h1=_combine([c["status"] for c in negatives]+(["INCONCLUSIVE"] if any("negative_" in p for p in missing) else []))
        h2=_combine([c["status"] for c in positives]+(["INCONCLUSIVE"] if any(p.endswith("|positive") for p in missing) else []))
        latency_sum,latency_count=latency_by_setting[setting]
        out["settings"][setting]=dict(status=_combine([h1,h2]),h1=h1,h2=h2,
            cells=[c["cell_id"] for c in cells],missing_populations=missing,
            mean_latency_ms=latency_sum/latency_count if latency_count else None,
            max_false_acceptance_upper=max((c["metrics"]["false_acceptance"]["upper"] for c in negatives),default=None),
            max_wrong_payload_upper=max((c["metrics"]["wrong_payload"]["upper"] for c in positives),default=None),
            min_exact_recovery_lower=min((c["metrics"]["exact_recovery"]["lower"] for c in positives),default=None))
    out["h1"]=_combine([s["h1"] for s in out["settings"].values()])
    out["h2"]=_combine([s["h2"] for s in out["settings"].values()])
    out["status"]=_combine([s["status"] for s in out["settings"].values()])
    missing_settings=set(declared_settings or [])-set(out["settings"])
    out["missing_settings"]=sorted(missing_settings)
    if missing_settings:
        out["status"]=_combine([out["status"],"INCONCLUSIVE"])
        out["h1"]=_combine([out["h1"],"INCONCLUSIVE"])
        out["h2"]=_combine([out["h2"],"INCONCLUSIVE"])
    baseline=policy.get("baseline_setting","base")
    base_status=out["settings"].get(baseline,{}).get("status")
    comparisons={}
    base_scope={(c["split"],c["condition_id"],c["population"]) for c in out["cells"] if c["setting_id"]==baseline}
    for setting,summary in out["settings"].items():
        if setting==baseline: continue
        scope={(c["split"],c["condition_id"],c["population"]) for c in out["cells"] if c["setting_id"]==setting}
        if base_status!="PASS": status,reason="INCONCLUSIVE","BASELINE_NOT_VALIDATED"
        elif scope!=base_scope: status,reason="INCONCLUSIVE","UNMATCHED_EVALUATION_SCOPE"
        else: status,reason=summary["status"],"ABSOLUTE_CONSTRAINTS_ONLY"
        per_condition=[]
        for split,condition in sorted({(c["split"],c["condition_id"]) for c in out["cells"] if c["setting_id"] in (baseline,setting)}):
            base_cells=[c for c in out["cells"] if c["setting_id"]==baseline and c["split"]==split and c["condition_id"]==condition]
            extended_cells=[c for c in out["cells"] if c["setting_id"]==setting and c["split"]==split and c["condition_id"]==condition]
            base_pops={c["population"] for c in base_cells}
            extended_pops={c["population"] for c in extended_cells}
            required=set(expected or [])
            complete=("positive" in base_pops and any(p.startswith("negative_") for p in base_pops) and required.issubset(base_pops))
            baseline_cell_status=_combine([c["status"] for c in base_cells]+([] if complete else ["INCONCLUSIVE"]))
            if baseline_cell_status!="PASS":
                cell_status,cell_reason="INCONCLUSIVE","BASELINE_NOT_VALIDATED"
            elif base_pops!=extended_pops:
                cell_status,cell_reason="INCONCLUSIVE","UNMATCHED_EVALUATION_SCOPE"
            else:
                cell_status,cell_reason=_combine([c["status"] for c in extended_cells]),"ABSOLUTE_CONSTRAINTS_ONLY"
            per_condition.append(dict(split=split,condition_id=condition,status=cell_status,
                                      baseline_status=baseline_cell_status,reason=cell_reason))
        if any(c["status"]=="FAIL" for c in per_condition):
            status,reason="FAIL","ABSOLUTE_CONSTRAINTS_VIOLATED_IN_BASELINE_VALIDATED_CONDITION"
        comparisons[setting]=dict(status=status,reason=reason,per_condition=per_condition)
    out["h3"]=dict(status=_combine([v["status"] for v in comparisons.values()]+(["INCONCLUSIVE"] if missing_settings else [])),
        baseline_setting=baseline,baseline_status=base_status,comparisons=comparisons,
        note="Absolute validity only; no equivalence or noninferiority claim.")
    return out
