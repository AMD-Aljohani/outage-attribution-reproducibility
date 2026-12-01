"""Provider-index census and ambiguity audit; uses stored episode onsets, not raw replay."""
import csv, itertools, pathlib
import numpy as np
from audit_alignment import mins, edges, match, analyze, stratified, writecsv, O, W, G, T, sample
# Freeze provider-index inclusion independently of matching; index policy is retrospective, not blinded.
# CNAME onset not given: rollout start to incident declaration bounds (conservative proxy interval).
records=[
('CF','2025-08-21 16:27','2025-08-21 16:27','interconnect congestion','https://blog.cloudflare.com/cloudflare-incident-on-august-21-2025/','C00'),
('CF','2025-09-12 17:57','2025-09-12 17:57','dashboard/API overload','https://blog.cloudflare.com/deep-dive-into-cloudflares-sept-12-dashboard-and-api-outage/','C01'),
('AWS','2025-10-20 06:48','2025-10-20 06:48','DynamoDB DNS','https://aws.amazon.com/message/101925/','C02'),
('CF','2025-11-18 11:20','2025-11-18 11:20','global edge configuration','https://blog.cloudflare.com/18-november-2025-outage/','C04'),
('CF','2025-12-05 08:47','2025-12-05 08:47','global edge configuration','https://blog.cloudflare.com/5-december-2025-outage/','C05'),
('CF','2026-01-07 23:48','2026-01-08 18:19','DNS record ordering; rollout-to-declaration proxy','https://blog.cloudflare.com/cname-a-record-order-dns-standards/',''),
('CF','2026-01-22 20:25','2026-01-22 20:25','Miami BGP route leak','https://blog.cloudflare.com/route-leak-incident-january-22-2026/',''),
('CF','2026-02-20 17:48','2026-02-20 17:56','BYOIP withdrawals; narrative vs timeline','https://blog.cloudflare.com/cloudflare-outage-february-20-2026/','C07'),
('GCE','2026-08-20 15:00','2026-08-20 15:00','us-west1 network congestion','https://status.cloud.google.com/incidents/utF3FMFdQfwBzJcGG6vf','C14'),
('GCE','2026-09-01 14:41','2026-09-01 14:42','us-central1 fabric isolation; report vs dashboard','https://status.cloud.google.com/incidents/J5ia5t9p3g9Q5Wi7r8Ev','C15')]
indexes={'CF':'https://blog.cloudflare.com/tag/post-mortem/','AWS':'https://aws.amazon.com/premiumsupport/technology/pes/','GCE':'https://status.cloud.google.com/products/L3ggmi3Jy4xJmgodFA9K/history'}
rows=[dict(id=f'P{i:02}',provider=p,onset_low_utc=l,onset_high_utc=h,mechanism=m,source=u,index=indexes[p],legacy_id=c) for i,(p,l,h,m,u,c) in enumerate(records)]
writecsv('provider_first_catalogue.csv',rows)
legacy=list(csv.DictReader((O/'upstream_catalogue.csv').open())); ep=list(csv.DictReader((O/'episodes.csv').open())); x=np.array([mins(r['onset_utc']) for r in ep]);
pr=[(r['id'],mins(r['onset_low_utc']),mins(r['onset_high_utc'])) for r in rows]
replace={r['legacy_id']:(r['legacy_id'],mins(r['onset_low_utc']),mins(r['onset_high_utc'])) for r in rows if r['legacy_id']}
old=[(r['catalogue_id'],mins(r['onset_utc']),mins(r['onset_utc'])) for r in legacy]; union=[replace.get(r[0],r) for r in old]+[a for a,r in zip(pr,rows) if not r['legacy_id']]
def graph(x,cohort,d):
    yl=np.array([r[1] for r in cohort]); yh=np.array([r[2] for r in cohort]); mid=(yl+yh)/2; rad=(yh-yl)/2
    return edges(x,mid,d,rad+d)
def labels(e):
    m=match(e); out={}
    for i,j in zip(*np.where(e)):
        rem=np.delete(np.delete(e,i,axis=0),j,axis=1); off=e.copy(); off[i,j]=False
        out[(i,j)]='required' if match(off)<m else 'optional' if 1+match(rem)==m else 'never_optimal'
    return out
summary=[]; pairs=[]
for name,co in [('provider_index',pr),('expanded_legacy',union)]:
 for d in (0,15,30,60,120):
    lo,pt,hi=(a[0] for a in graph(x,co,d)); ll,pp,uu=map(match,(lo,pt,hi)); lab=labels(hi)
    summary.append(dict(cohort=name,radius=d,n=len(co),lower=ll,midpoint=pp,upper=uu,episodes_multiple_possible=int((hi.sum(1)>1).sum()),required_edges=sum(v=='required' for v in lab.values()),optional_edges=sum(v=='optional' for v in lab.values())))
    for i,e in enumerate(ep):
      for j,r in enumerate(co):
        pairs.append(dict(cohort=name,radius=d,episode=e['episode_id'],upstream=r[0],classification='necessary' if lo[i,j] else 'possible' if hi[i,j] else 'excluded',max_possible_graph_role=lab.get((i,j),'excluded')))
writecsv('provider_first_summary.csv',summary);writecsv('provider_first_pairs.csv',pairs)
# Independent enumeration of all matchings on small random graphs, including empty graphs.
rng=np.random.default_rng(831); checks=0
for _ in range(500):
 e=rng.random((4,4))<.4; ms=[]
 for k in range(5):
  for a in itertools.combinations(range(4),k):
   for b in itertools.permutations(range(4),k):
    if all(e[i,j] for i,j in zip(a,b)):ms.append(set(zip(a,b)))
 m=max(map(len,ms)); opt=[a for a in ms if len(a)==m]; actual=labels(e)
 assert m==match(e)
 for ij,v in actual.items():
  n=sum(ij in a for a in opt); assert v==('required' if n==len(opt) else 'optional' if n else 'never_optimal');checks+=1
 checks+=1
(O/'provider_first_checks.txt').write_text(f'{checks} independent maximum-matching and edge-role checks passed.\n')
print(summary,checks)
