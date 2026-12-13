"""We score a sealed phase on the device and calculate simultaneous Clopper-Pearson intervals and joint decisions."""
import hashlib
import json
from pathlib import Path
import torch
from benchmark_gpu import check
from independent_score import CONDITIONS,NEGATIVES,SETTINGS,POPS,N,TAIL,SEED,validate_return
from gpu_targets_exact import targets

LABELS=("PASS","INCONCLUSIVE","FAIL")

def cp_on_device(k):
    k=k.reshape(-1,1)
    ix=torch.arange(N+1,dtype=torch.float64,device=k.device).view(1,-1)
    logc=torch.lgamma(torch.tensor(N+1.,dtype=torch.float64,device=k.device))-torch.lgamma(ix+1)-torch.lgamma(N-ix+1)
    cut=torch.tensor(TAIL,dtype=torch.float64,device=k.device).log()
    bounds=[]
    for upper in (False,True):
        lo=torch.zeros_like(k,dtype=torch.float64); hi=torch.ones_like(lo)
        eligible=ix<=k if upper else ix>=k
        for _ in range(55):
            p=(lo+hi)*.5
            mass=logc+ix*torch.log(p.clamp_min(1e-300))+(N-ix)*torch.log1p(-p.clamp_max(1.-2**-53))
            logtail=torch.logsumexp(mass.masked_fill(~eligible,-torch.inf),1,keepdim=True)
            go_right=(logtail>cut) if upper else (logtail<cut)
            lo,hi=torch.where(go_right,p,lo),torch.where(go_right,hi,p)
        mid=(lo+hi)*.5
        mid=torch.where(k==N,1.,mid) if upper else torch.where(k==0,0.,mid)
        bounds.append(mid.flatten())
    return tuple(bounds)

def score_phase(records_path,phase):
    check(phase in ("calibration","test"),"Bad phase")
    records_path=Path(records_path)
    # We parse the journal, check file membership, and convert field encodings on the host.
    index={}; seen=set(); populations={p:set() for p in POPS}; regs=set(); fields=[]; truth=[]; raw_hash=hashlib.sha256()
    with records_path.open("rb") as stream:
        for line in stream:
            raw_hash.update(line)
            r=json.loads(line)
            check(r["split"]==r["phase"]==phase and r["error"] is None and r["mode"]=="real","Unexpected input row")
            key=(r["source_id"],r["condition_id"],r["population"])
            check(key not in seen,"Duplicated source/condition/population")
            seen.add(key); sid,cid,pop=key; populations[pop].add(sid); regs.add(r["registration_hash"])
            src=index.setdefault(sid,len(index))
            truth.append(int(r["expected_payload"],2) if pop=="positive" else -1)
            check((r["expected_schema"]==1 and len(r["expected_payload"])==61) if pop=="positive"
                  else r["expected_schema"] is None and r["expected_payload"] is None,"Invalid expected fields")
            row=[src,CONDITIONS.index(cid),POPS.index(pop)]
            for arm in SETTINGS:
                for route in ("settings","filtered_settings"):
                    present,schema,payload=validate_return(r[route][arm])
                    row.extend((int(present),schema,int(payload,2) if schema==1 else -1))
            fields.append(row)
    check(len(fields)==72000 and len(index)==9000 and len(regs)==1 and all(len(g)==3000 for g in populations.values())
          and populations["positive"]==populations["negative_natural"] and len(set.union(*(populations[p] for p in NEGATIVES)))==9000,
          "Invalid registered population")
    device="cuda"
    data=torch.tensor(fields,dtype=torch.int64,device=device)
    group=data[:,1]*4+data[:,2]
    check(torch.all(torch.bincount(group,minlength=24)==N).item(),"Unexpected cell denominator")
    source_list=list(index.keys())
    powers=2**torch.arange(60,-1,-1,device=device)
    payloads=[]
    for begin in range(0,len(source_list),256):
        bits,_,_=targets(source_list[begin:begin+256],SEED,[],device)
        payloads.append((bits.long()*powers).sum(1))
    expected=torch.cat(payloads)[data[:,0]]
    positive=data[:,2]==3
    actual_truth=torch.tensor(truth,device=device)
    check(torch.all(actual_truth==torch.where(positive,expected,-1)).item(),"Expected payload differs")
    observed=data[:,3:].reshape(-1,2,2,3)
    keep=observed[:,:,0,0].bool()&(observed[:,:,0,1]==1)
    check(torch.all(observed[:,:,1,0].bool()==keep).item() and
          torch.all(observed[:,:,1,2]==torch.where(keep,observed[:,:,0,2],-1)).item(),"Schema gate mismatch")
    correct=(observed[:,:,0,1]==1)&(observed[:,:,0,2]==expected[:,None])
    triples=[]
    for used in (keep,observed[:,:,0,0].bool()):
        oks=used&correct
        metrics=torch.stack((used&(~positive)[:,None],(used&~oks)&positive[:,None],oks&positive[:,None]),dim=-1)
        counts=torch.zeros(24,2,3,dtype=torch.int64,device=device)
        counts.index_add_(0,group,metrics.long())
        counts=counts.reshape(6,4,2,3).permute(2,0,1,3)
        triples.append(torch.cat((counts[:,:,:3,0],counts[:,:,3,1:]),dim=-1))
    k,official=triples
    low,high=cp_on_device(k)
    low=low.reshape_as(k); high=high.reshape_as(k)
    is_er=torch.arange(5,device=device)==4
    passed=torch.where(is_er,low>=.90,high<=.01)
    failed=torch.where(is_er,high<.90,low>.01)
    ranks=torch.where(passed,0,torch.where(failed,2,1))
    ranks2=torch.where(is_er,torch.where(k>=2755,0,torch.where(k<=2642,2,1)),torch.where(k<=12,0,torch.where(k>=51,2,1)))
    check(torch.equal(ranks,ranks2),"Device intervals and registered integer thresholds disagree")
    h1=ranks[:,:,:3].amax(2); h2=ranks[:,:,3:].amax(2); joint=ranks.amax(2)
    cand=[LABELS[int(x)] for x in (h1[1].amax(),h2[1].amax(),joint[1].amax())]
    estimates=k.double()/N
    kk,oo,ll,uu,ee,rr=[x.cpu().tolist() for x in (k,official,low,high,estimates,ranks)]
    h1,h2,joint=[x.cpu().tolist() for x in (h1,h2,joint)]
    cells=[]; summary={}; h3={}
    for a,arm in enumerate(SETTINGS):
        summary[arm]={}
        for c,cond in enumerate(CONDITIONS):
            summary[arm][cond]=dict(H1=LABELS[h1[a][c]],H2=LABELS[h2[a][c]],joint=LABELS[joint[a][c]])
            for m,(pop,metric) in enumerate(zip((*NEGATIVES,"positive","positive"),("FA","FA","FA","WM","ER"))):
                cells.append(dict(metric=metric,k=kk[a][c][m],n=N,estimate=ee[a][c][m],lower=ll[a][c][m],upper=uu[a][c][m],
                                  limit=.90 if m==4 else .01,status=LABELS[rr[a][c][m]],setting=arm,condition=cond,population=pop,official_k=oo[a][c][m]))
    for c,cond in enumerate(CONDITIONS):
        h3[cond]=LABELS[joint[1][c]] if joint[0][c]==0 else "BASELINE_NOT_VALIDATED"
    return dict(split=phase,candidate_setting="rotation",reference_setting="base",n_per_population=N,paired_rows=len(fields),setting_decisions=2*len(fields),
                independent_originals=len(index),family_size=144,single_tail_alpha=TAIL,records_sha256=raw_hash.hexdigest(),registration_hash=regs.pop(),
                candidate_status=cand[2],candidate_H1=cand[0],candidate_H2=cand[1],H3_by_condition=h3,H4=cand[2] if phase=="test" else "NOT_RUN",
                cells=cells,setting_condition_statuses=summary,decision_rule="Registered simultaneous FA, WM and ER; device computation.")
