"""We specify the secondary original-level risk analysis during collection and evaluate it after the primary audit."""
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from analyze import METRICS, POPS, check_holm, csv_out, digest, holm, interval, nominal_status, paired_p

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SIX = ('clean','jpeg85','resize75','rotate90','crop90','noise001')
PEERS = ('first_schema_gate','continue_schema','evidence_only')
PRIMARY = 'joint_evidence'
TAILS = 240
NPAIRED = 30
ALPHA = .05 / TAILS


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def scipy_check(rows, pairs):
    """We use the same SciPy environment as the v7 amendment for the independent CPU reference."""
    code = """
import json,sys
import numpy as np
from scipy.stats import beta,binomtest
rows,pairs,alpha=json.load(sys.stdin)
k,n=np.array(rows).T
lo=np.where(k==0,0.,beta.ppf(alpha,k,n-k+1))
hi=np.where(k==n,1.,beta.isf(alpha,k+1,n-k))
p=[binomtest(g,g+l,.5).pvalue if g+l else 1. for g,l in pairs]
json.dump([lo.tolist(),hi.tolist(),p],sys.stdout,allow_nan=False)
"""
    result = subprocess.run([r'C:\Python313\python.exe','-B','-c',code],
        input=json.dumps([[(r['k'],r['n']) for r in rows],[(r['gains'],r['losses']) for r in pairs],ALPHA]),
        capture_output=True,check=True,text=True)
    lo,hi,pr = json.loads(result.stdout)
    adj = check_holm(pr)
    err = max(np.max(np.abs(np.array(x)-[r[key] for r in rr])) for x,rr,key in
              ((lo,rows,'lower'),(hi,rows,'upper'),(pr,pairs,'exact_p'),(adj,pairs,'holm_p')))
    check(err<1e-9,'SciPy interval/paired/Holm recheck failed')
    check(all(r['status']==nominal_status(l,h,r['metric']) for r,l,h in zip(rows,lo,hi)),
          'Independent source-risk confidence decisions differ')
    check(all((r['holm_p']<=.05)==(v<=.05) for r,v in zip(pairs,adj)),'Independent source-risk paired decisions differ')
    return float(err)


def collect(roster,conditions,arms,reg):
    """We read the archive on the host and map observations to fixed original and condition axes."""
    order = {p:[r['source_id'] for r in roster if p==('negative_'+r['population']) or (p=='positive' and r['can_embed'])]
             for p in POPS}
    ix = {p:{s:i for i,s in enumerate(ids)} for p,ids in order.items()}
    ci = {c:i for i,c in enumerate(conditions)}
    archive = {p:torch.full((len(ids),len(conditions),len(arms)),255,dtype=torch.uint8,device='cuda') for p,ids in order.items()}
    # We independently aggregate archived rows on the host by original identifier and set membership.
    reference = {p:{} for p in POPS}
    names = [f'part_{start:06d}.npz' for start in range(0,len(roster),32)]
    folder=OUT/'fresh'
    check([p.name for p in sorted(folder.glob('part_*.npz'))]==names,'Unexpected fresh raw partition set')
    raw_receipts={}
    plan=(set(SIX),set(conditions))
    for start,name in zip(range(0,len(roster),32),names):
        part=folder/name
        receipt=load(part.with_suffix('.json'))
        check(receipt['digest']==digest(part) and receipt['registration']==reg,'Part seal mismatch '+name)
        raw_receipts[name]=receipt['digest']
        with np.load(part,allow_pickle=False) as z:
            ids=z['sid'].tolist()
            ds=z['condition'].tolist()
            ps=z['population'].tolist()
            outcomes=z['outcome']
        expected={(r['source_id'],cond,pop) for r in roster[start:start+32] for cond in conditions for pop in
                  (['negative_'+r['population'],'positive'] if r['can_embed'] else ['negative_'+r['population']])}
        check(len(expected)==len(ids)==receipt['n'] and expected==set(zip(ids,ds,ps)), 'Duplicated/missing event '+name)
        check(outcomes.shape==(len(ids),len(arms)) and np.isin(outcomes,[0,1,2]).all(), 'Bad outcome table '+name)
        for pop in set(ps):
            take=[j for j,p in enumerate(ps) if p==pop]
            if pop!='positive':
                check(not np.any(outcomes[take]==2),'Exact return on negative source')
            si=torch.tensor([ix[pop][ids[j]] for j in take],device='cuda')
            kk=torch.tensor([ci[ds[j]] for j in take],device='cuda')
            archive[pop][si,kk]=torch.as_tensor(outcomes[take],device='cuda')
            for sid in {ids[j] for j in take}:
                sj=[j for j in take if ids[j]==sid]
                check(sid not in reference[pop],'Source split across packets')
                parts=[]
                for conds in plan:
                    q=outcomes[[j for j in sj if ds[j] in conds]]
                    check(len(q)==len(conds),'Missing repeated observation')
                    parts.append(np.stack([np.any(q==1,axis=0),np.all(q==2,axis=0)]))
                reference[pop][sid]=parts
    check(all((a!=255).all().item() for a in archive.values()),'Missing source-condition-arm observation')
    return archive,order,reference,raw_receipts


def run():
    declaration=load(HERE/'source_risk_plan.json')
    reg=digest(OUT/'registration.json')
    check(reg==declaration['registration_sha256'] and digest(Path(__file__))==declaration['analysis_sha256'],'Supplementary plan changed')
    contract=load(OUT/'registration.json')['contract']
    summary=load(OUT/'summary.json')
    check(summary['registration_sha256']==reg and summary['audit']=='PASS' and summary['phases']['fresh']['scope']=='confirmatory',
          'Primary final audit must pass first')
    check(digest(HERE/'analyze.py')==contract['source_sha256'][str(Path(HERE.name)/'analyze.py')],'Frozen analysis methods changed')
    arms,conditions=contract['arms'],contract['conditions']
    check(len(arms)==12 and len(conditions)==16 and set(SIX)<=set(conditions) and contract['primary']==PRIMARY,
          'Unexpected parent protocol')
    fp=HERE/'fresh.jsonl'
    check(digest(fp)==contract['manifests']['fresh'],'Fresh cohort differs')
    roster=[json.loads(line) for line in fp.read_text(encoding='utf-8-sig').splitlines()]
    complete=load(OUT/'fresh/complete.json')
    check(len({r['source_id'] for r in roster})==len(roster)==complete['sources'] and complete['registration']==reg,'Invalid seal/roster')
    y,ids,ref,raw=collect(roster,conditions,arms,reg)
    rows,pairs,gpu_gain,gpu_loss=[],[],[],[]
    primary=arms.index(PRIMARY)
    for group,group_conditions in [('original6',SIX),('all16',conditions)]:
        fi=int(group=='all16')
        cc=[conditions.index(c) for c in group_conditions]
        for pop,m in METRICS:
            n=len(ids[pop]); x=y[pop][:,cc]
            er=m=='ER'
            event=(x==2).all(dim=1) if er else (x==1).any(dim=1)
            host=np.stack([ref[pop][sid][fi][int(er)] for sid in ids[pop]])
            check(np.array_equal(event.cpu().numpy(),host), 'Independent source-by-source aggregation mismatch')
            count=event.long().sum(0)
            low,high=interval(count,n,ALPHA)
            for i,(k,l,h) in enumerate(zip(count.tolist(),low.tolist(),high.tolist())):
                rows.append(dict(phase='fresh',family=group,metric=m,population=pop,arm=arms[i],
                    source_event='all_exact' if er else ('any_wrong' if m=='WM' else 'any_false_accept'),
                    k=k,n=n,estimate=k/n,lower=l,upper=h,status=nominal_status(l,h,m)))
            good=event if er else ~event
            for peer in PEERS:
                i=arms.index(peer)
                g=(good[:,primary]&~good[:,i]).sum()
                l=(~good[:,primary]&good[:,i]).sum()
                gpu_gain.append(g);gpu_loss.append(l)
                gg,ll=int(g.item()),int(l.item())
                pairs.append(dict(phase='fresh',family=group,population=pop,metric=m,primary=PRIMARY,comparator=peer,
                    n=n,gains=gg,losses=ll,ties=n-gg-ll,favorable_rate_difference=(gg-ll)/n))
    check(len(rows)*2==TAILS and len(pairs)==NPAIRED, 'Wrong supplementary families')
    p=paired_p(torch.stack(gpu_gain),torch.stack(gpu_loss))
    for r,v,a in zip(pairs,p.tolist(),holm(p).tolist()):
        r.update(exact_p=v,holm_p=a,direction=('improved' if r['gains']>r['losses'] else 'worsened') if a<=.05 else 'undetermined')
    maxerr=scipy_check(rows,pairs)
    csv_out(OUT/'source_risk.csv',rows)
    csv_out(OUT/'source_risk_paired.csv',pairs)
    audit=dict(status='PASS',role='collection-time supplementary analysis, fresh originals only',
        registered_analysis=False,completed_at=datetime.now().astimezone().isoformat(),registration=reg,
        plan_sha256=digest(HERE/'source_risk_plan.json'),primary_summary_sha256=digest(OUT/'summary.json'),
        parts=raw,counts={p:len(src) for p,src in ids.items()},cp_directions=TAILS,paired_holm_tests=NPAIRED,
        per_source_gpu_host_reference_agreement=True,max_scipy_interval_or_probability_error=maxerr,
        tables={p:digest(OUT/p) for p in ('source_risk.csv','source_risk_paired.csv')})
    tmp=OUT/'source_risk_audit.tmp'
    tmp.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,OUT/'source_risk_audit.json')
    print(f"Supplementary source risk PASS: {len(roster)} fresh originals, {len(rows)} source-level estimates, {len(pairs)} paired comparisons.",flush=True)


if __name__=='__main__':
    run()
