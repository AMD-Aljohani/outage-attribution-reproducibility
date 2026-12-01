"""Graphical abstract. Reproducible from compact stored results alone."""
import os,json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
OUT=os.environ.get('OUT','out'); P=os.environ.get('FIGS','paper/figs'); os.makedirs(P,exist_ok=True)
M=pd.read_csv(f'{OUT}/v3_mechanisms.csv'); A=pd.read_csv(f'{OUT}/v2_episodes_all.csv'); O=json.load(open(f'{OUT}/ss2_observe_all.json')); R=json.load(open(f'{OUT}/v2_analysis_all.json'))['codisclosure']['major_critical']
path=M.mechanism.str.contains('DNS|Edge configuration|Inter-domain'); net=M.mechanism.str.contains('Routing|border|fabric|fibre',case=False)&~path
masks=[path,net,~(path|net)]
labels=['DNS / edge config. /\ninterconnect','Routing / border /\nfabric / fibre','Facility / platform /\ncontrol plane']
counts=[int((x&M.detected).sum()) for x in masks]; total=[int(x.sum()) for x in masks]
blue='#2168a6'; gray='#cdd5dc'; ink='#233240'; muted='#536373'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10})
fig=plt.figure(figsize=(10,4.1),facecolor='white'); fig.text(.045,.91,'Correlated Internet-service disclosures',fontsize=20,weight='bold',color=ink)
fig.text(.045,.84,f'{O["families"]} reporting vendor families  •  {O["posts"]:,} disclosures  •  reconstructed 14-month histories',fontsize=10.5,color=muted)
ax=fig.add_axes([.24,.24,.37,.47]); ax.barh(range(3),counts,color=blue,height=.5,label='Matched'); ax.barh(range(3),[t-c for t,c in zip(total,counts)],left=counts,color=gray,height=.5,label='Unmatched'); ax.set_yticks(range(3),labels); ax.invert_yaxis(); ax.set_xlim(0,7); ax.set_xticks(range(7)); ax.set_xlabel('Documented events',color=muted,fontsize=9); ax.tick_params(axis='y',length=0,labelsize=9,colors=ink); ax.tick_params(axis='x',labelsize=8,colors=muted); ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
for i,(c,t) in enumerate(zip(counts,total)): ax.text(t+.1,i,f'{c}/{t}',va='center',fontsize=10,weight='bold',color=ink)
for sp in ax.spines.values(): sp.set_visible(False)
ax.legend(loc='upper left',bbox_to_anchor=(-.02,-.22),ncol=2,frameon=False,fontsize=8)
fig.text(.045,.75,'Selected catalogue (17 events)',fontsize=11,weight='bold',color=ink)
fig.text(.65,.73,f'{len(A)} episodes  /  {int(M.detected.sum())} matches',fontsize=15,weight='bold',color=blue)
fig.text(.65,.61,f'{R["kappa_S"]:.1f}×',fontsize=25,weight='bold',color=blue)
fig.text(.65,.49,'Seasonal independence baseline\nfor major/critical co-disclosure\nin documented outage windows',fontsize=10,color=ink)
fig.text(.65,.32,'No demonstrated meaningful\npredictive gain from tested\nstatus-history rankers',fontsize=10,color=ink)
fig.text(.045,.055,'Descriptive matches, not population sensitivity. Nominal 5% FWER under fitted null; actual downtime and live latency not measured.',fontsize=8,color=muted)
fig.savefig(f'{P}/graphical_abstract.pdf',metadata={'CreationDate':None}); fig.savefig(f'{P}/graphical_abstract.png',dpi=250); plt.close(fig)
