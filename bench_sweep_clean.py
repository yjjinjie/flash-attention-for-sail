import os,time,statistics,json,torch
import flash_attn_interface as f
from flash_attn import flash_attn_func as fa2
with torch.inference_mode():
 for b,s in ((b,s) for b in (1,2,4) for s in (2048,4096,8192,16384)):
  torch.manual_seed(101)
  q=torch.randn(s,b,16,64,device='cuda',dtype=torch.bfloat16).transpose(0,1)
  k=torch.randn(s,b,8,64,device='cuda',dtype=torch.bfloat16).transpose(0,1);v=torch.randn_like(k)
  def run(name):
   if name=='FA2':return fa2(q,k,v,causal=True)
   return f.flash_attn_func(q,k,v,causal=True,pack_gqa=False)
  data={name:[] for name in ('upstream','PR','FA2')}
  ref=run('FA2')
  os.environ['FLASHATTENTION_PPU_SM80_HD64_TEAM']='1'
  if s==16384: assert torch.equal(run('PR'),ref)
  for name in data:
   os.environ['FLASHATTENTION_PPU_SM80_HD64_TEAM']='1' if name=='PR' else '0'
   for _ in range(30):run(name)
  torch.cuda.synchronize()
  for rep in range(12):
   for name in (list(data) if rep%2==0 else list(data)[::-1]):
    os.environ['FLASHATTENTION_PPU_SM80_HD64_TEAM']='1' if name=='PR' else '0'
    wall=[];events=[]
    for _ in range(30):
     start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
     t=time.perf_counter();start.record();run(name);end.record();end.synchronize()
     wall.append((time.perf_counter()-t)*1000);events.append(start.elapsed_time(end))
    data[name].append(dict(wall_ms=statistics.median(wall),event_ms=statistics.median(events)))
  print('RESULT '+json.dumps(dict(batch=b,seqlen=s,passes=data,median_ms={n:{key:statistics.median(x[key] for x in d) for key in ('wall_ms','event_ms')} for n,d in data.items()})),flush=True)
