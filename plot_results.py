import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent
rows=[json.loads(l[7:]) for l in (root/'default_sweep.log').read_text().splitlines() if l.startswith('RESULT ')]
assert len(rows)==12
fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
for col,b in enumerate((1,2,4)):
 r=[x for x in rows if x['batch']==b];s=[x['seqlen']/1024 for x in r]
 times={n:[x['median_ms'][n]['event_ms'] for x in r] for n in ('upstream','PR')}
 speed=[a/c for a,c in zip(times['upstream'],times['PR'])]
 ax=axes[0,col];ax.plot(s,speed,'o-',color='#087e8b',label='Current branch / Upstream speedup');ax.axhline(1,color='gray',ls=':',lw=1);ax.set_title(f'B={b} | Forward speedup');ax.set_ylim(.96,max(1.16,max(speed)+.03));ax.set_ylabel('Upstream time / Current time')
 for idx,(xx,yy) in enumerate(zip(s,speed)):ax.annotate(f'{yy:.3f}×',(xx,yy),xytext=(0,7 if idx % 2 == 0 else 20),textcoords='offset points',ha='center',fontsize=9)
 ax=axes[1,col]
 for n,label,style,color in [('PR','Current branch','o-','#087e8b'),('upstream','Upstream','s:','#8796a5')]:
  tf=[2*b*16*64*x['seqlen']*(x['seqlen']+1)/1e9/t for x,t in zip(r,times[n])]
  ax.plot(s,tf,style,label=label,color=color)
 ax.set_title(f'B={b} | Effective attention throughput');ax.set_ylabel('TFLOPS (causal QK + PV)');ax.legend(fontsize=9)
 for ax in axes[:,col]:ax.set_xlim(1,18);ax.set_xticks([2,4,8,16]);ax.set_xlabel('Sequence length (Ki tokens)');ax.grid(alpha=.2)
fig.suptitle('ZW810E / SM80 · BF16 causal · Q16 / KV8 · D64\nDefault 256-register build limit; opt-in dispatch applies only at 16K',fontsize=13)
fig.savefig(root/'forward_performance.png',dpi=150)
fig.savefig(root/'forward_performance.svg')
(root/'performance.json').write_text(json.dumps(rows,indent=2))
