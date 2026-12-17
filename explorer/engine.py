"""T-CXL research simulator, v1.0 candidate. Standard library only.
All times ns, bytes decimal bandwidth B/ns. No CXL compliance or measured PPA claims.
"""
from collections import OrderedDict
from itertools import combinations
import math, json, heapq
from copy import deepcopy

def ceildiv(a,b): return (a+b-1)//b
def align(a,b=64): return ceildiv(a,b)*b
PATTERNS={n:list(combinations(range(8),n)) for n in (0,1,2,4,8)}

def pack_groups(groups,p,codec="pattern"):
    """Groups are (positions, unsigned codes); zero code may be a retained value."""
    if not 1<=p<=16: raise ValueError("bits must be 1..16")
    stream=0; offset=0
    def put(v,k):
        nonlocal stream,offset
        if not 0<=v<2**k: raise ValueError("code overflow")
        stream|=v<<offset;offset+=k
    for pos,values in groups:
        pos=tuple(pos);n=len(pos)
        if n not in PATTERNS or pos not in PATTERNS[n] or len(values)!=n:raise ValueError("invalid group")
        put((0,1,2,4,8).index(n),3)
        if n not in (0,8):
            if codec=="pattern":put(PATTERNS[n].index(pos),(len(PATTERNS[n])-1).bit_length())
            elif codec=="bitmap":put(sum(1<<i for i in pos),8)
            elif codec=="coordinate":
                for i in pos:put(i,3)
            else:raise ValueError("invalid codec")
        for v in values:put(v,p)
    return stream.to_bytes(ceildiv(offset,8),"little"),offset

def unpack_groups(data,count,p,codec="pattern",valid_bits=None):
    if not 1<=p<=16 or count<0:raise ValueError("invalid size")
    stream=int.from_bytes(data,"little");offset=0
    limit=len(data)*8 if valid_bits is None else valid_bits
    def get(k):
        nonlocal offset
        if offset+k>limit:raise ValueError("truncated stream")
        v=(stream>>offset)&((1<<k)-1);offset+=k;return v
    out=[]
    for _ in range(count):
        tag=get(3)
        if tag>4:raise ValueError("invalid tag")
        n=(0,1,2,4,8)[tag]
        if n in (0,8):pos=PATTERNS[n][0]
        elif codec=="pattern":
            i=get((len(PATTERNS[n])-1).bit_length())
            if i>=len(PATTERNS[n]):raise ValueError("invalid pattern")
            pos=PATTERNS[n][i]
        elif codec=="bitmap":
            m=get(8);pos=tuple(i for i in range(8) if m>>i&1)
        elif codec=="coordinate":pos=tuple(get(3) for _ in range(n))
        else:raise ValueError("invalid codec")
        if pos not in PATTERNS[n]:raise ValueError("invalid positions")
        out.append((pos,tuple(get(p) for _ in range(n))))
    return out

def codebook(kind,p,e=0,m=0,es=1):
    """Finite custom FP (all exponents finite), posit with zero/NaR, signed INT.
    Explicit research conventions, not standardized FP8 encoding."""
    if not 1<=p<=16:raise ValueError("invalid bits")
    if kind=="INT":return [-1,1] if p==1 else [i if i<2**(p-1) else i-2**p for i in range(2**p)]
    if kind=="FP":
        if e<0 or m<0 or e+m+1!=p:raise ValueError("invalid FP fields")
        bias=2**(e-1)-1 if e else 0
        vals=[]
        for i in range(2**p):
            sign=-1 if i>>(p-1) else 1;exp=(i>>m)&((1<<e)-1);frac=(i&((1<<m)-1))/2**m
            vals.append(sign*((frac*2**(1-bias) if e and exp==0 else (1+frac)*2**(exp-bias)) if e else frac))
        return vals
    if kind=="Posit":
        if es<0 or es>5:raise ValueError("invalid es")
        vals=[]
        for i in range(2**p):
            if i==0:vals.append(0.);continue
            if i==2**(p-1):vals.append(None);continue
            neg=i>>(p-1);v=((1<<p)-i) if neg else i
            bits=format(v,"0"+str(p)+"b")[1:];r=bits[0];run=0
            while run<len(bits) and bits[run]==r:run+=1
            k=run-1 if r=="1" else -run
            rest=bits[min(run+1,len(bits)):];expbits=rest[:es];fracbits=rest[es:]
            ex=int(expbits.ljust(es,"0"),2) if es else 0
            frac=int(fracbits,2)/2**len(fracbits) if fracbits else 0
            vals.append((-1 if neg else 1)*2.**(k*2**es+ex)*(1+frac))
        return vals
    raise ValueError("unknown format")

def quantize(values,book):
    finite=[(i,v) for i,v in enumerate(book) if v is not None]
    if not values:return {"codes":[],"scale":1,"mse":0}
    scale=max(max(0,max(values))/max(1e-30,max(v for _,v in finite)),max(0,-min(values))/max(1e-30,-min(v for _,v in finite))) or 1
    codes=[min(finite,key=lambda iv:(abs(x/scale-iv[1]),iv[0]))[0] for x in values]
    return {"codes":codes,"scale":scale,"mse":sum((x-book[i]*scale)**2 for x,i in zip(values,codes))/len(values)}

class Cache:
    """Line-addressed LRU, configurable sets and ways; read allocate, write through."""
    def __init__(self,capacity,ways=4):
        self.ways=ways;self.sets=capacity//(64*ways)
        if self.sets<1:raise ValueError("cache capacity too small")
        self.lines=[OrderedDict() for _ in range(self.sets)];self.hits=self.misses=0
    def read(self,address):
        line=address//64;s=self.lines[line%self.sets]
        if line in s:self.hits+=1;s.move_to_end(line);return True
        self.misses+=1;s[line]=None
        if len(s)>self.ways:s.popitem(last=False)
        return False

class Resource:
    """Serialized service with bounded outstanding latency ceiling."""
    def __init__(self,bw,lat=0,q=128):
        if min(bw,q)<=0 or lat<0:raise ValueError("invalid link")
        self.rate=min(bw,q*64/lat) if lat else bw;self.lat=lat;self.free=0.;self.bytes=0;self.wait=0.;self.busy=0.
    def transfer(self,t,n):
        if not n:return t
        start=max(t,self.free);service=n/self.rate;self.wait+=start-t;self.busy+=service;self.bytes+=n
        self.free=start+service
        return self.free+self.lat

class DRAM:
    """Banked open-row abstraction; per-bank timing plus shared data bus."""
    def __init__(self,bw,banks=8,row_bytes=8192,hit_ns=15,miss_ns=45):
        self.bus=Resource(bw);self.banks=banks;self.row_bytes=row_bytes
        self.free=[0.]*banks;self.rows=[None]*banks;self.hit=hit_ns;self.miss=miss_ns;self.activates=0
    def access(self,t,address,n):
        # Chunk by row boundary; aggregate contiguous lines.
        while n:
            page=address//self.row_bytes;b=page%self.banks;row=page//self.banks
            k=min(n,self.row_bytes-address%self.row_bytes)
            match=self.rows[b]==row
            self.activates+=not match;self.rows[b]=row
            ready=max(t,self.free[b])+(self.hit if match else self.miss)
            t=self.bus.transfer(ready,k);self.free[b]=t;address+=k;n-=k
        return t

def default_config():
    return {"topology":"integrated","llc_kib":512,"llc_ways":4,"llc_bw":32,"llc_ns":10,
            "dram_bw":32,"dram_banks":8,"cxl_mem_bw":16,"cxl_cache_bw":16,"cxl_io_bw":4,
            "mem_ns":200,"cache_ns":150,"io_ns":200,"outstanding":128,"snoop_fraction":.05,
            "cpu_mhz":500,"global_cycles":100,"shared_area":1,"shared_power":100,"dram_pj_byte":20,
            "M":8,"N":128,"K":128,"jobs":3,"policy":"earliest_finish","arrival_ns":0,
            "deadline_ns":1000000,"min_quality":0,"engines":[
            {"name":name,"enabled":True,"bits":p,"simd":s,"rows":8,"cols":8,"mhz":500,
             "pico_mhz":250,"control_cycles":100,"tcm_kib":64,"tcm_bits":256,"dma_bits":128,
             "retained":2,"codec":"pattern","efficiency":1,"decode_cycles":0,
             "area":.25,"power":100,"quality":1,"format":name,"es":1}
             for name,p,s in [("INT",2,16),("FP",4,3),("Posit",4,2)]]}

def validate(c):
    if c["topology"] not in ("integrated","external","near"):raise ValueError("topology")
    if c["policy"] not in ("fifo","earliest_finish","edf"):raise ValueError("policy")
    for k in ("M","N","K","jobs","llc_kib","llc_ways","dram_banks","outstanding"):
        if type(c[k]) is not int or c[k]<1:raise ValueError(k)
    if c["jobs"]>1000 or c["M"]*c["N"]*c["K"]>2**34:raise ValueError("workload too large")
    for k in ("llc_bw","dram_bw","cxl_mem_bw","cxl_cache_bw","cxl_io_bw","cpu_mhz"):
        if not math.isfinite(c[k]) or c[k]<=0:raise ValueError(k)
    for k in ("llc_ns","mem_ns","cache_ns","io_ns","global_cycles","shared_area","shared_power","dram_pj_byte","arrival_ns","deadline_ns","snoop_fraction","min_quality"):
        if not math.isfinite(c[k]) or c[k]<0:raise ValueError(k)
    if c["min_quality"]>1:raise ValueError("min_quality")
    if not any(e["enabled"] for e in c["engines"]):raise ValueError("no active engines")
    if len({e["name"] for e in c["engines"]})!=len(c["engines"]):raise ValueError("duplicate engine")
    for e in c["engines"]:
        for k in ("bits","simd","rows","cols","tcm_kib","tcm_bits","dma_bits"):
            if type(e[k]) is not int or e[k]<1:raise ValueError(k)
        if e["bits"]>16 or e["retained"] not in PATTERNS or e["codec"] not in ("pattern","bitmap","coordinate","dense"):raise ValueError("encoding")
        for k in ("mhz","pico_mhz","efficiency"):
            if not math.isfinite(e[k]) or e[k]<=0:raise ValueError(k)
        if e["efficiency"]>1 or not 0<=e["quality"]<=1:raise ValueError("efficiency/quality")
        for k in ("area","power","control_cycles","decode_cycles"):
            if not math.isfinite(e[k]) or e[k]<0:raise ValueError(k)

def tile_storage(k,n,p,retained,codec,base=False):
    if base:return align(k*n*2)
    if codec=="dense":return align(ceildiv(k*n*p,8)+32)
    groups=ceildiv(k,8)*n
    idx=0 if retained in (0,8) else {"pattern":(len(PATTERNS[retained])-1).bit_length(),"bitmap":8,"coordinate":3*retained}[codec]
    return align(ceildiv(groups*(3+idx+retained*p),8)+32)

def simulate(c,baseline=False):
    """Causally ordered tile-stage DES. Each request resumes only after service."""
    validate(c);engines=[e.copy() for e in c["engines"] if e["enabled"]]
    if baseline:
        for e in engines:
            e.update(bits=16,simd=1,retained=8,codec="dense",efficiency=1,quality=1,decode_cycles=0,
                     area=e.get("bf16_area",e["area"]),power=e.get("bf16_power",e["power"]))
    eligible=[e for e in engines if e["quality"]>=c["min_quality"]]
    if not eligible:raise ValueError("no quality-eligible mode")
    llc=Cache(c["llc_kib"]*1024,c["llc_ways"])
    dram=DRAM(c["dram_bw"],c["dram_banks"])
    res={k:Resource(b,l,c["outstanding"]) for k,b,l in [
        ("mem",c["cxl_mem_bw"],c["mem_ns"]),("cache",c["cxl_cache_bw"],c["cache_ns"]),
        ("io",c["cxl_io_bw"],c["io_ns"]),("llc",c["llc_bw"],c["llc_ns"])]}
    local={e["name"]:OrderedDict() for e in engines}
    dma={e["name"]:Resource(e["dma_bits"]/8*e["mhz"]/1000) for e in engines}
    stats={e["name"]:{"jobs":0,"compute_ns":0.,"active_ns":0.,"weight_bytes":0,"peak_GMACps":e["rows"]*e["cols"]*e["simd"]*e["mhz"]/1000} for e in engines}
    M,N,K=c["M"],c["N"],c["K"]
    counts={"tcm_hits":0,"tcm_misses":0};plans={}
    for ei,e in enumerate(engines):
        p=e["bits"];r=e["rows"];col=e["cols"];kt=align(K,8)
        def required(k):
            return tile_storage(k,col,p,e["retained"],e["codec"],baseline)+align(ceildiv(r*k*p,8))+align(r*col*4)
        while kt>8 and required(kt)>e["tcm_kib"]*1024:kt=max(8,(kt//16)*8)
        if required(kt)>e["tcm_kib"]*1024:raise ValueError("TCM cannot fit minimum tile")
        nk=ceildiv(K,kt);nn=ceildiv(N,col);mm=ceildiv(M,r)
        wb=tile_storage(kt,col,p,e["retained"],e["codec"],baseline);ab=align(ceildiv(r*kt*p,8));ob=align(r*col*4)
        plans[e["name"]]=(ei,kt,nk,nn,mm,wb,ab,ob)
        stats[e["name"]]["weight_bytes"]=nn*nk*wb
        if nk*nn*mm*c["jobs"]>2000000:raise ValueError("too many tile events")
    def fetch(e,addr,n,write=False):
        name=e["name"];buf=local[name]
        # Explicit software-managed tile residency, reserve output tile capacity.
        cap=e["tcm_kib"]*1024-plans[name][-1]
        key=(addr,n)
        if not write and key in buf:
            counts["tcm_hits"]+=n//64;buf.move_to_end(key);return
        if not write:
            counts["tcm_misses"]+=n//64
        if c["topology"]=="external":
            yield ("resource",res["cache"],math.ceil(n*(1+c["snoop_fraction"])))
        if c["topology"]!="near":
            yield ("resource",res["llc"],n)
        for a in range(addr,addr+n,64):
            if write or c["topology"]=="near" or not llc.read(a):
                if c["topology"]!="near":yield ("resource",res["mem"],64)
                yield ("dram",a,64)
        yield ("resource",dma[name],n)
        if not write:
            while buf and sum(k[1] for k in buf)+n>cap:buf.popitem(last=False)
            if n<=cap:buf[key]=None
    def task(j,e):
        name=e["name"];ei,kt,nk,nn,mm,wb,ab,ob=plans[name]
        if c["topology"]!="integrated":yield ("resource",res["io"],64)
        yield ("delay",e["control_cycles"]/(e["pico_mhz"]/1000))
        f=e["mhz"]/1000;p=e["bits"];r=e["rows"];col=e["cols"];s=e["simd"]
        rho=1 if e["codec"]=="dense" else e["retained"]/8
        wbase=ei*2**44;abase=2**50+j*2**40;obase=2**51+j*2**40
        for mi in range(mm):
            for ni in range(nn):
                for ki in range(nk):
                    yield from fetch(e,wbase+(ni*nk+ki)*wb,wb)
                    yield from fetch(e,abase+(mi*nk+ki)*ab,ab)
                    k=min(kt,K-ki*kt)
                    cycles=(math.ceil(k*rho/s)+r+col-2)/e["efficiency"] if rho else 0
                    feed=min(1,e["tcm_bits"]/((r+col)*p*s))
                    dt=cycles/(f*feed)+e["decode_cycles"]/f
                    stats[name]["compute_ns"]+=dt
                    yield ("delay",dt)
                yield from fetch(e,obase+(mi*nn+ni)*ob,ob,True)
        if c["topology"]=="near":
            # Explicit host result readback via CXL.mem.
            yield ("resource",res["mem"],align(M*N*4))
    queue=[];seq=0;pending=[];busy=set();out=[];cpu_free=0.
    def push(t,kind,payload):
        nonlocal seq
        seq+=1;heapq.heappush(queue,(t,seq,kind,payload))
    for j in range(c["jobs"]):push(j*c["arrival_ns"],"arrival",j)
    rr=0
    while queue:
        t,_,kind,payload=heapq.heappop(queue)
        if kind=="arrival":
            pending.append(payload)
        elif kind=="resume":
            j,e,g,start=payload;name=e["name"]
            try:op=next(g)
            except StopIteration:
                busy.remove(name);st=stats[name];st["jobs"]+=1;st["active_ns"]+=t-start
                arrival=j*c["arrival_ns"]
                out.append({"job":j,"engine":name,"arrival_ns":arrival,"start_ns":start,"finish_ns":t,"latency_ns":t-arrival,"deadline_miss":t>arrival+c["deadline_ns"]})
            else:
                if op[0]=="delay":done=t+op[1]
                elif op[0]=="resource":done=op[1].transfer(t,op[2])
                else:done=dram.access(t,op[1],op[2])
                push(done,"resume",payload)
        # Assign only idle engines, process arrivals and completion in chronological order.
        while pending:
            idle=[e for e in eligible if e["name"] not in busy]
            if not idle:break
            j=min(pending,key=lambda j:j*c["arrival_ns"]+c["deadline_ns"]) if c["policy"]=="edf" else pending[0]
            pending.remove(j)
            def estimate(e):
                f=e["mhz"]/1000;rho=1 if e["codec"]=="dense" else e["retained"]/8
                return M*N*K*rho/(e["rows"]*e["cols"]*e["simd"]*f*e["efficiency"])+K*N*e["bits"]/8/min(c["dram_bw"],c["cxl_mem_bw"])
            if c["policy"]=="fifo":
                e=idle[rr%len(idle)];rr+=1
            else:e=min(idle,key=estimate)
            busy.add(e["name"]);start=max(t,cpu_free);cpu_free=start+c["global_cycles"]/(c["cpu_mhz"]/1000)
            push(cpu_free,"resume",(j,e,task(j,e),start))
    makespan=max(x["finish_ns"] for x in out)
    area=sum(e["area"] for e in engines)+c["shared_area"]
    energy=(sum(stats[e["name"]]["active_ns"]*e["power"] for e in engines)+makespan*c["shared_power"]+dram.bus.bytes*c["dram_pj_byte"])/1e6
    return {"makespan_ns":makespan,"dram_bytes":dram.bus.bytes,"dram_activates":dram.activates,"llc_hits":llc.hits,"llc_misses":llc.misses,
        **counts,"protocol_bytes":{k:res[k].bytes for k in ("io","cache","mem")},"resource_wait_ns":{k:x.wait for k,x in res.items()},
        "weight_bytes":sum(x["weight_bytes"] for x in stats.values()),"area_mm2":area,"energy_uJ":energy,"ppa_provenance":"user inputs / synthetic defaults",
        "deadline_misses":sum(x["deadline_miss"] for x in out),"jobs":sorted(out,key=lambda x:x["job"]),"engines":stats}

def evaluate(c):
    r=simulate(c);b=simulate(c,True)
    r["bf16"]=b
    r["speedup"]=b["makespan_ns"]/r["makespan_ns"]
    r["dram_reduction_pct"]=100*(1-r["dram_bytes"]/b["dram_bytes"]) if b["dram_bytes"] else 0
    r["weight_reduction_pct"]=100*(1-r["weight_bytes"]/b["weight_bytes"]) if b["weight_bytes"] else 0
    return r

def pareto(c):
    """Bounded joint DSE over explicit user-supplied, quality-tagged modes."""
    from itertools import product
    ids=[i for i,e in enumerate(c["engines"]) if e["enabled"]]
    options=[]
    for i in ids:
        e=c["engines"][i]
        options.append(e.get("modes",[{"retained":n,"quality":e["quality"]} for n in (1,2,4,8)]))
    topologies=c.get("dse_topologies",[c["topology"]])
    bandwidths=c.get("dse_bandwidths",[c["cxl_mem_bw"]])
    if math.prod(map(len,options))*len(topologies)*len(bandwidths)>256:raise ValueError("DSE limit 256 points")
    rows=[]
    for modes,top,bw in product(product(*options),topologies,bandwidths):
        x=deepcopy(c);x.update(topology=top,cxl_mem_bw=bw)
        for i,mode in zip(ids,modes):
            x["engines"][i].update(mode)
        if any(x["engines"][i]["quality"]<x["min_quality"] for i in ids):continue
        r=simulate(x)
        rows.append({"modes":modes,"topology":top,"cxl_mem_bw":bw,"time_ns":r["makespan_ns"],"dram_bytes":r["dram_bytes"],"energy_uJ":r["energy_uJ"],"area_mm2":r["area_mm2"]})
    keys=("time_ns","dram_bytes","energy_uJ","area_mm2")
    return [a for a in rows if not any(all(b[k]<=a[k] for k in keys) and any(b[k]<a[k] for k in keys) for b in rows)]

def evaluate_json(s):return json.dumps(evaluate(json.loads(s)),allow_nan=False)
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--config");ap.add_argument("--defaults",action="store_true");ap.add_argument("--pareto",action="store_true");args=ap.parse_args()
    c=json.load(open(args.config)) if args.config else default_config()
    print(json.dumps(c if args.defaults else pareto(c) if args.pareto else evaluate(c),indent=2,allow_nan=False))
