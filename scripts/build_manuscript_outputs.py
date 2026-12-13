"""We reconstruct five tables and two figures from the final aggregate counts."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from scipy.stats import beta, binomtest


ROOT = Path(__file__).resolve().parents[1]
STATES = ("PASS", "INCONCLUSIVE", "FAIL")
COLORS = dict(zip(STATES, ("#b8dbcd", "#e8e3ef", "#f1d2b9")))
SYMBOLS = dict(zip(STATES, ("✓", "?", "×")))
EDIT_LABELS = {
    "clean": "Unaltered", "jpeg85": "JPEG quality 85", "resize75": "Resize 75%",
    "rotate90": "Rotate 90°", "crop90": "Crop 90%", "noise001": "Gaussian noise",
    "rotate180": "Rotate 180°", "rotate270": "Rotate 270°", "crop75": "Crop 75%",
    "resize50": "Resize 50%", "rotate90_jpeg85": "90° + JPEG 85",
    "resize75_jpeg85": "75% + JPEG 85", "flip_lr": "Horizontal flip",
    "contrast070": "Contrast 0.70", "jpeg60": "JPEG quality 60", "rotate15": "Rotate 15°",
    "crop825": "Crop 82.5%",
}
ARM_LABELS = {
    "official_first": "Public first return", "base_schema": "Base + schema",
    "first_schema_gate": "First-return schema check", "continue_schema": "Search to first schema",
    "unique_schema": "Reject conflicts", "hard_only": "Distance only",
    "evidence_only": "Distance + logit", "agreement_only": "Other-view support",
    "relaxed_evidence_only": "Relaxed evidence", "joint_strict": "Combined, strict",
    "joint_evidence": "Combined, primary", "joint_relaxed": "Combined, relaxed",
}
ENDPOINTS = [
    ("negative_natural", "FA"), ("negative_generated", "FA"),
    ("negative_other_watermark", "FA"), ("positive", "WM"), ("positive", "ER"),
]
POPULATION_LABELS = [
    "Natural negatives, FA", "Generated negatives, FA", "Other watermark, FA",
    "Marked natural, WM", "Marked natural, ER",
]


def read_csv(name):
    with (ROOT / "results" / "inputs" / (name + ".csv")).open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def read_record(name):
    return json.loads((ROOT / "protocol" / (name + ".json")).read_text("utf-8-sig"))


def write_csv(path, header, rows):
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def interval(k, n, alpha):
    """We compute Clopper–Pearson bounds at the given allocation per tail."""
    if not 0 <= k <= n or n <= 0:
        raise ValueError(f"Invalid binomial count: {k}/{n}")
    return (float(beta.ppf(alpha, k, n-k+1)) if k else 0.0,
            float(beta.isf(alpha, k+1, n-k)) if k < n else 1.0)


def endpoint_state(metric, counts, alpha):
    lo, hi = interval(*(int(v) for v in counts), alpha)
    if metric == "ER":
        return "PASS" if lo >= .90 else "FAIL" if hi < .90 else "INCONCLUSIVE"
    return "PASS" if hi <= .01 else "FAIL" if lo > .01 else "INCONCLUSIVE"


def joint(states):
    states = list(states)
    return "FAIL" if "FAIL" in states else "INCONCLUSIVE" if "INCONCLUSIVE" in states else "PASS"


def table_one():
    records = {(r["setting"],r["condition"],r["population"],r["metric"]):r for r in read_csv("schema_test")}
    assert len(records) == 60
    result = []
    for edit in list(EDIT_LABELS)[:6]:
        counts = [records["rotation",edit,p,m] for p,m in ENDPOINTS]
        baseline = [records["base",edit,p,m] for p,m in ENDPOINTS]
        assert all(r["n"] == "3000" for r in counts + baseline)
        assert joint(endpoint_state(m,(r["k"],r["n"]),.05/144) for (_,m),r in zip(ENDPOINTS,counts)) == "PASS"
        decision = joint(endpoint_state(m,(r["k"],r["n"]),.05/144) for (_,m),r in zip(ENDPOINTS,baseline))
        result.append([EDIT_LABELS[edit],*[r["k"] for r in counts],baseline[-1]["k"],decision.title()])
    return ["Condition","Natural FA","Generated FA","Other FA","WM","ER","Base ER","Base decision"],result


def table_two(data):
    pairs = read_csv("ablation_pairs")
    result = []
    for (population,metric),label in zip(ENDPOINTS,POPULATION_LABELS):
        totals = []
        for arm in ("hard_only","evidence_only","joint_evidence"):
            rows = [r for r in data if (r["arm"],r["population"],r["metric"]) == (arm,population,metric)]
            assert len(rows) == 16
            totals.append((sum(int(r["n"]) for r in rows),sum(int(r["k"]) for r in rows)))
        n = totals[0][0]
        assert all(item[0] == n for item in totals)
        event = "2" if metric == "ER" else "1"
        compared = [r for r in pairs if r["population"] == population]
        assert sum(int(r["n"]) for r in compared) == n
        added = sum(int(r["n"]) for r in compared if r["primary_outcome"] == event and r["comparator_outcome"] != event)
        removed = sum(int(r["n"]) for r in compared if r["comparator_outcome"] == event and r["primary_outcome"] != event)
        assert totals[2][1]-totals[1][1] == added-removed
        result.append([label,n,*[k for _,k in totals],added,removed])
    return ["Population and event","Inputs","Distance","+Logits","Combined","Added","Removed"],result


def table_three():
    records = {(r["population"],r["metric"],r["arm"]):r for r in read_csv("source_risk")}
    contrast = {(r["population"],r["metric"]):r for r in read_csv("source_pairs")}
    result = []
    for (population,metric),label in zip(ENDPOINTS[:4],POPULATION_LABELS[:4]):
        r = contrast[population,metric]
        n,g,l = (int(r[k]) for k in ("n","gains","losses"))
        counts = [records[population,metric,arm] for arm in ("continue_schema","joint_evidence","hard_only")]
        assert all(int(c["n"]) == n for c in counts)
        continued,combined,distance = (int(c["k"]) for c in counts)
        assert g-l == continued-combined
        lg,ug = interval(g,n,.05/120)
        ll,ul = interval(l,n,.05/120)
        result.append([label,n,continued,combined,distance,f"{100*(g-l)/n:.2f} [{100*(lg-ul):.2f}, {100*(ug-ll):.2f}]"])
    return ["Population and event","Originals","Continued","Combined","Distance","Reduction (pp) [simultaneous 95% CI]"],result


def table_four(data):
    grouped={(r["condition"],r["arm"]):r for r in data}
    assert len(grouped)==24
    result=[]
    for edit in ("clean","rotate90","jpeg60","crop90","crop825","crop75"):
        chosen = [grouped[edit,a] for a in ("official_first","continue_schema","hard_only","joint_evidence")]
        assert all(r["n"]=="1024" for r in chosen)
        assert all(chosen[2][m] == chosen[3][m] for m in ("FA","WM","ER"))
        r=chosen[2]
        decisions=[endpoint_state(m,(r[m],r["n"]),.05/144) for m in ("FA","WM","ER")]
        lo,hi=interval(int(r["ER"]),1024,.05/144)
        decimals=3 if edit in ("clean","rotate90") else 2
        triples=["/".join(f"{int(row[m]):,}" for m in ("FA","WM","ER")) for row in chosen[:3]]
        result.append([EDIT_LABELS[edit],*triples,joint(decisions).title(),f"{100*lo:.{decimals}f}–{100*hi:.{decimals}f}"])
    return ["Condition","Public first","Continued","Distance/combined","Decision","ER 95% CI (%)"],result


def table_five():
    registered=read_record("sequential_registration")["payload"]["contract"]
    freeze=read_record("sequential_freeze")["payload"]["frozen"]
    fixed,scheduled=freeze["fixed"],freeze["scheduled"]
    assert fixed["k"]==scheduled["k"]==6
    absolute=registered["absolute_family"]
    alpha=absolute["alpha"]/(absolute["test_arm_roles"]*absolute["caps"]*absolute["metrics"]*absolute["tails"])
    test={(r["policy"],int(r["cap"]),r["metric"]):r for r in read_csv("sequence_test")}
    assert len(test)==60
    assert all(endpoint_state(m,(r["count"],r["n"]),alpha)=="PASS" for (_,_,m),r in test.items())
    abs_metrics=[r["metric"] for r in test.values() if r["policy"]==fixed["name"] and r["cap"]=="6"]
    print("We verified both registered rules at all six caps against", ", ".join(abs_metrics))
    pairs=read_csv("sequence_pairs")
    assert len(pairs)==12
    p=[binomtest(g,g+l,.5).pvalue if g+l else 1.0
       for g,l in ((int(r["gains"]),int(r["losses"])) for r in pairs)]
    adjusted={}
    running=0.0
    for rank,index in enumerate(sorted(range(len(p)),key=p.__getitem__)):
        running=max(running,min(1.0,(len(p)-rank)*p[index]))
        key=pairs[index]["comparator"],int(pairs[index]["cap"])
        adjusted[key]=running
    rows=[]
    for r in pairs:
        if r["comparator"]!="selected_fixed":
            continue
        cap=int(r["cap"])
        a,b=(test[name,cap,"ER"] for name in (fixed["name"],scheduled["name"]))
        assert a["n"]==b["n"]==r["n"]=="2000"
        assert int(b["count"])-int(a["count"])==int(r["gains"])-int(r["losses"])
        rows.append([cap,a["count"],b["count"],r["gains"],r["losses"],f"{adjusted['selected_fixed',cap]:.3g}"])
    assert [r[0] for r in rows]==list(range(1,7)) and all(r[1:]==rows[2][1:] for r in rows[3:])
    return ["Cap","Fixed ER","Scheduled ER","Gains","Losses","Holm p"],rows[:2]+[["3–6 (each)",*rows[2][1:]]]


def grouped_states(rows, unit):
    groups={}
    for r in rows:
        groups.setdefault((r[unit],r["condition"]),[]).append(r)
    results={}
    for key,members in groups.items():
        assert {(r["population"],r["metric"]) for r in members}==set(ENDPOINTS) and len(members)==5
        results[key]=joint(endpoint_state(r["metric"],(r["k"],r["n"]),.05/1920) for r in members)
    return results


def figure_two_data(data):
    states=grouped_states(data,"arm")
    edits=list(EDIT_LABELS)[:16]
    assert len(states)==192
    return [(arm,edit,states[arm,edit]) for arm in ARM_LABELS for edit in edits]


def figure_three_data(data):
    crop=[]
    lookup={(r["condition"],r["arm"]):r for r in data}
    for edit,percent in (("crop90",90),("crop825",82.5),("crop75",75)):
        row=lookup[edit,"hard_only"]
        n,k=int(row["n"]),int(row["ER"])
        lo,hi=interval(k,n,.05/144)
        crop.append([percent,k,n,k/n,lo,hi])
    s=grouped_states(read_csv("radius_edits"),"radius")
    assert len(s)==96
    counts=[]
    for r in range(6):
        states=Counter(v for (k,c),v in s.items() if int(k)==r)
        counts.append([r,*[states[k] for k in STATES]])
    return crop,counts


def save_figure(fig,path):
    for extension in ("png","pdf"):
        metadata={"CreationDate":None,"ModDate":None} if extension=="pdf" else None
        fig.savefig(path.with_suffix("."+extension),dpi=180,facecolor="white",metadata=metadata)
    plt.close(fig)


def render_map(rows,path):
    fig,ax=plt.subplots(figsize=(11.2,6.2))
    fig.subplots_adjust(left=.22,right=.99,top=.98,bottom=.32)
    arms=list(ARM_LABELS)
    edits=list(EDIT_LABELS)[:16]
    ax.set(xlim=(0,16),ylim=(12,0),xticks=[i+.5 for i in range(16)],yticks=[i+.5 for i in range(12)])
    ax.set_xticklabels([EDIT_LABELS[e] for e in edits],rotation=52,ha="right")
    ax.set_yticklabels([ARM_LABELS[a] for a in arms])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    for arm,edit,state in rows:
        x,y=edits.index(edit),arms.index(arm)
        ax.add_patch(Rectangle((x,y),1,1,facecolor=COLORS[state],edgecolor="white",lw=.7))
        ax.text(x+.5,y+.5,SYMBOLS[state],ha="center",va="center",color="#233a3c",fontsize=11)
    ax.axvline(6,color="#475569",lw=.8)
    ax.legend(handles=[Patch(color=COLORS[s],label=s.title()) for s in STATES],
              loc="upper center",bbox_to_anchor=(.5,-.35),ncol=3,frameon=False)
    save_figure(fig,path)


def render_transfer(crop,radius,path):
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.3,6.6))
    fig.subplots_adjust(left=.18,right=.91,top=.90,bottom=.17,hspace=.59)
    y=list(range(3))
    ax.set(yticks=y,yticklabels=[f"{r[0]:g}%" for r in crop],ylim=(2.5,-.5),xlim=(-1,110),
           xticks=[0,25,50,75,100],xlabel="Exact recovery (%)",ylabel="Retained side length")
    ax.set_title("a   Exact recovery on marked generated originals",loc="left",fontweight="bold")
    ax.axvline(90,color="#555",ls="--",lw=.8)
    for i,(_,_,_,p,lo,hi) in enumerate(crop):
        ax.errorbar(100*p,i,xerr=[[100*(p-lo)],[100*(hi-p)]],fmt="o",capsize=4,color="#176b73")
        ax.text(109,i,f"{100*p:.1f} [{100*lo:.2f}, {100*hi:.2f}]",va="center",ha="left",fontsize=9)
    ax.set_xlim(-1,107)
    fig.subplots_adjust(right=.75)
    bx.set(yticks=list(range(6)),ylim=(5.5,-.5),xlim=(0,16),xticks=[0,4,8,12,16],
           xlabel="Number of conditions",ylabel="Radius (bits)")
    bx.set_title("b   Joint decisions across 16 edits",loc="left",fontweight="bold")
    for r,*counts in radius:
        offset=0
        for state,k in zip(STATES,counts):
            if k:
                bx.barh(r,k,left=offset,height=.68,color=COLORS[state],edgecolor="white")
                bx.text(offset+k/2,r,str(k),ha="center",va="center",fontsize=9)
            offset+=k
    bx.legend(handles=[Patch(color=COLORS[s],label=s.title()) for s in STATES],
              loc="upper center",bbox_to_anchor=(.5,-.33),ncol=3,frameon=False)
    save_figure(fig,path)


def build(output,render=True):
    data=read_csv("receiver_edits")
    generated=read_csv("generated_transfer")
    tables=[table_one(),table_two(data),table_three(),table_four(generated),table_five()]
    results=output/"results"
    results.mkdir(parents=True,exist_ok=True)
    titles=("Independent schema-checked rotation test","Receiver-component outcomes",
            "Original-level errors and paired reductions","Independent generated-image transfer",
            "Registered paired exact recovery")
    markdown=["# Manuscript tables\n\nWe generate these tables from the final aggregate records.\n"]
    for i,(title,(header,rows)) in enumerate(zip(titles,tables),1):
        write_csv(results/f"table{i}.csv",header,rows)
        markdown.append(f"## Table {i}. {title}\n\n"+"".join(
            "| "+" | ".join(str(x) for x in row)+" |\n" for row in [header,["---"]*len(header),*rows]))
    (results/"tables.md").write_text("\n".join(markdown),encoding="utf8",newline="\n")
    decisions=figure_two_data(data)
    crop,radius=figure_three_data(generated)
    write_csv(results/"figure2_decisions.csv",["arm","condition","status"],decisions)
    write_csv(results/"figure3_crop_recovery.csv",["retained_each_side_pct","ER","n","rate","lower","upper"],crop)
    write_csv(results/"figure3_radius_summary.csv",["radius","pass","inconclusive","fail"],radius)
    if render:
        figures=output/"figures"
        figures.mkdir(exist_ok=True)
        render_map(decisions,figures/"figure2_reconstructed")
        render_transfer(crop,radius,figures/"figure3_reconstructed")
    print("We rebuilt five tables, 192 rule–edit cells, three crop intervals, and six radius summaries.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("reproduced"))
    p.add_argument("--tables-only",action="store_true")
    args=p.parse_args()
    build(args.output,render=not args.tables_only)


if __name__=="__main__":
    main()
