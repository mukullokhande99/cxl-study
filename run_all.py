"""Reproduce CSVs and smoke tests; Python standard library only."""
import csv,unittest
from pathlib import Path
from itertools import product
from tcxl_model import MODES,gemm,hierarchy,size
OUT=Path(__file__).resolve().parent/"results"
def write(name,header,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def dse():
    for (fmt,c,p,s),n,enc,bw,f in product(MODES,[0,1,2,4,8],["pattern","bitmap","coordinate","dense_masked"],[.25,1,4,8,16,32,64,128],[.25,.5,1]):
        if fmt=="BF16" and (n!=8 or enc!="pattern"):continue
        if n in (0,8) and enc!="pattern":continue
        b=gemm(16,1,8,"pattern",bw,f,True);x=gemm(p,s,n,enc,bw,f,fmt=="BF16")
        yield [fmt,c,p,s,n,enc,bw,f,64*s,2*p*s*f,*x,100*(1-x[0]/b[0]),100*(1-x[1]/b[1]),100*(1-x[4]/b[4]),b[8]/x[8],b[9]/x[9]]
def bw_dse():
    for mode,f,cpu,dma,tcm,llc,cxl,dram,q,lat,reuse,path in product(MODES,[.25,.5,1],[.25,.5],[128,256],[128,256,512,1024],[512],[8,16,32],[32],[8,32,128],[200],[1,2,4],["CPU","DMA"]):
        _,_,p,s=mode
        yield [*mode,f,cpu,dma,tcm,llc,cxl,dram,q,lat,reuse,path,*hierarchy(p,s,f,cpu,dma,tcm,llc,cxl,dram,q,lat,reuse,path)]
def schedule(policy):
    jobs=[("J0","INT",296960,(3840,2304),100),("J1","FP",430080,(12672,18176),200),("J2","Posit",430080,(18176,),200),("J3","INT",430080,(18176,9984),80),("J4","FP",430080,(12672,18176),90),("J5","Posit",430080,(18176,),120)]
    free={e:0 for e in ["INT","FP","Posit"]};now=0
    while jobs:
        j=jobs[0] if policy=="FIFO" else min(jobs,key=lambda j:j[4]-max(now+j[2]/8000,free[j[1]])-min(j[3])/1000)
        jobs.remove(j);name,e,b,cycles,d=j
        now+=b/8000;finish=max(now,free[e])+min(cycles)/1000;free[e]=finish
        yield policy,name,e,round(finish,3),d,int(finish>d)
class Tests(unittest.TestCase):
    def test_footprint(self):
        self.assertEqual(size(4,2,"pattern"),(160,192))
        self.assertEqual(size(2,2,"pattern"),(128,128))
    def test_bandwidth(self):
        self.assertEqual(hierarchy(1,64,.5,.5,128,256,512,16,32,128,200,1,"DMA")[4],.125)
    def test_dse(self):
        rows=list(dse());self.assertEqual(len(rows),7416)
        for r in rows:
            self.assertEqual(r[14],sum(r[11:14]))
            if r[0]=="BF16":self.assertEqual(r[-2],1)
    def test_scheduler(self):
        self.assertEqual(sum(r[-1] for r in schedule("FIFO")),3)
def main():
    OUT.mkdir(exist_ok=True)
    write("tcxl_dse.csv","format config bits mac_per_pe_cycle retained_of_8 encoding effective_bw_GBps frequency_GHz peak_MAC_cycle array_dense_input_GBps logical_weight_B aligned_weight_B activation_B output_B total_traffic_B compute_cycles memory_ns compute_ns serial_ns ideal_overlap_ns logical_weight_reduction_pct aligned_weight_reduction_pct total_traffic_reduction_pct serial_speedup ideal_overlap_speedup".split(),dse())
    write("hierarchy_bw.csv","format config bits simd array_GHz cpu_GHz dma_bits tcm_bits llc_bits cxl_GBps dram_GBps outstanding rtt_ns extra_reuse path array_demand_GBps peak_GMACps upstream_GBps feed_GBps utilization effective_GMACps bottleneck".split(),bw_dse())
    write("tcxl_scheduler_demo.csv","policy job engine finish_us deadline_us miss".split(),list(schedule("FIFO"))+list(schedule("LeastSlack")))
    for file in OUT.glob("*.csv"):
        with file.open() as f: print(file.name,sum(1 for _ in f)-1)
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():raise SystemExit(1)
if __name__=="__main__":main()
