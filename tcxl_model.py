"""Analytical research model. No measured accuracy, protocol compliance or silicon claims."""
import math
from itertools import product
MODES=[("BF16","base",16,1)]
for c,ss in [(1,[8,4,2,1]),(2,[64,16,4,1])]:
    MODES += [(f"INT{p}",f"C{c}",p,s) for p,s in zip([1,2,4,8],ss)]
for c,ss in [(1,[7,7,3,3,1,1]),(2,[4,4,2,2,1,1])]:
    MODES += [(fmt,f"C{c}",p,s) for (fmt,p),s in zip([("FP2 E1M0",2),("FP2 E0M1",2),("FP4 E2M1",4),("FP4 E3M0",4),("FP8 E4M3",8),("FP8 E5M2",8)],ss)]
MODES += [("Posit4","C1",4,2),("Posit8","C1",8,1)]
def size(p,n,enc,base=False):
    if base:return 1024,1024
    idx=0 if n in (0,8) else {"pattern":math.ceil(math.log2(math.comb(8,n))),"bitmap":8,"coordinate":3*n,"dense_masked":0}[enc]
    bits=64*((8 if enc=="dense_masked" else n)*p+idx+(3 if n!=8 and enc!="dense_masked" else 0))
    logical=math.ceil(bits/8)+32
    return logical,64*math.ceil(logical/64)
def gemm(p,s,n,enc,bw,f,base=False):
    M,N,K=8,1024,1024
    logical,physical=size(p,n,enc,base)
    w=physical*(N*K//512); a=64*math.ceil(M*K*p/512); out=M*N*4
    executed=8 if enc=="dense_masked" else n
    cycles=(math.ceil(K*executed/8/s)+14)*(N//8) if executed else 0
    traffic=w+a+out; mem=traffic/bw; comp=cycles/f
    return logical*(N*K//512),w,a,out,traffic,cycles,mem,comp,mem+comp,max(mem,comp)
def hierarchy(p,s,f,cpu_f,dma,tcm,llc,cxl,dram,q,lat,reuse,path):
    demand=2*p*s*f
    rates={"DRAM":dram,"CXL":cxl,"MLP":q*64/lat,"LLC":llc/8*f}
    rates[path]=dma/8*f if path=="DMA" else 4*cpu_f
    upstream=min(rates.values())
    limits={"upstream:"+min(rates,key=rates.get):upstream*reuse,"TCM":tcm/8*f,"array":demand}
    feed=min(limits.values())
    return demand,64*s*f,upstream,feed,feed/demand,64*s*f*feed/demand,min(limits,key=limits.get)
