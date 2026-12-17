import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).parent
rows=[json.loads(l[7:]) for l in (p/'sweep_clean.log').read_text().splitlines() if l.startswith('RESULT ')]
assert len(rows)==12
fig,axes=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
for col,b in enumerate((1,2,4)):
 r=[x for x in rows if x['batch']==b];s=[x['seqlen']/1024 for x in r]
 times={n:[x['median_ms'][n]['event_ms'] for x in r] for n in ('upstream','PR')}
 speed=[a/c for a,c in zip(times['upstream'],times['PR'])]
 ranges=[[a['event_ms']/c['event_ms'] for a,c in zip(x['passes']['upstream'],x['passes']['PR'])] for x in r]
 lo=[v-min(v,min(z)) for v,z in zip(speed,ranges)];hi=[max(v,max(z))-v for v,z in zip(speed,ranges)]
 ax=axes[0,col];ax.errorbar(s,speed,yerr=[lo,hi],fmt='o-',capsize=4,color='#087e8b');ax.axhline(1,color='gray',ls=':',lw=1);ax.set_title(f'B={b} | Forward speedup');ax.set_ylim(min(.97,min(min(z) for z in ranges)-.015),1.16);ax.set_ylabel('Upstream time / Current time')
 for i,(xx,yy) in enumerate(zip(s,speed)):ax.annotate(f'{yy:.3f}x',(xx,yy),xytext=(0,12 if i%2==0 else 25),textcoords='offset points',ha='center',fontsize=9)
 ax=axes[1,col]
 for n,label,style,color in [('PR','Current branch','o-','#087e8b'),('upstream','Upstream','s:','#8796a5')]:
  tf=[2*b*16*64*x['seqlen']*(x['seqlen']+1)/1e9/t for x,t in zip(r,times[n])];ax.plot(s,tf,style,label=label,color=color)
 ax.set_title(f'B={b} | Effective attention throughput');ax.set_ylabel('TFLOPS (causal QK + PV)');ax.legend(fontsize=9)
 for ax in axes[:,col]:ax.set_xlim(1,18);ax.set_xticks([2,4,8,16]);ax.set_xlabel('Sequence length (Ki tokens)');ax.grid(alpha=.2)
fig.suptitle('ZW810E / SM80 | BF16 causal | Q16 / KV8 | D64 | default 256-register limit\n2K-8K: upstream fallback; optimized kernel only at 16K\n30 warmups, 12 alternating passes x 30 samples; bars: paired-pass min/max (not confidence intervals)',fontsize=11)
fig.savefig(p/'forward_performance.png',dpi=150);fig.savefig(p/'forward_performance.svg')
(p/'performance.json').write_text(json.dumps(rows,indent=2))
