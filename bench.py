import torch,os,json,time,statistics
import flash_attn_interface as f
from flash_attn import flash_attn_func as fa2
os.environ['FLASHATTENTION_PPU_SM80_HD64_TEAM']='1'
with torch.inference_mode():
 for b in (1,2,4):
  for layout in ('strided','contiguous'):
   torch.manual_seed(101)
   q=torch.randn(2048,b,16,64,device='cuda',dtype=torch.bfloat16).transpose(0,1)
   k=torch.randn(2048,b,8,64,device='cuda',dtype=torch.bfloat16).transpose(0,1);v=torch.randn_like(k)
   if layout=='contiguous':q,k,v=[x.contiguous() for x in (q,k,v)]
   for pack in (False,None):
    def run():return f.flash_attn_func(q,k,v,causal=True,pack_gqa=pack)
    on=run();os.environ['FLASHATTENTION_PPU_SM80_HD64_TEAM']='0';off=run();os.environ['FLASHATTENTION_PPU_SM80_HD64_TEAM']='1'
    assert torch.equal(on,off)
    for _ in range(20):run()
    torch.cuda.synchronize()
    wall=[];event=[];graph=[]
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
     for _ in range(20):run()
    for rep in range(7):
     start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
     torch.cuda.synchronize();t=time.perf_counter();start.record()
     for _ in range(100):run()
     end.record();end.synchronize();wall.append((time.perf_counter()-t)*10);event.append(start.elapsed_time(end)/100)
     start.record()
     for _ in range(10):g.replay()
     end.record();end.synchronize();graph.append(start.elapsed_time(end)/200)
    print('RESULT '+json.dumps(dict(b=b,layout=layout,pack=pack,bitwise=True,wall_ms=statistics.median(wall),event_ms=statistics.median(event),graph_ms=statistics.median(graph),wall_passes=wall,graph_passes=graph)),flush=True)
