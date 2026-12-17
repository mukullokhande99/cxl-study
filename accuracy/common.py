"""PTQ fake-quantization for Conv/Linear operands, FP32 accumulation."""
import sys, re, json, copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"explorer"))
from engine import codebook
import torch
from torch import nn
from torch.nn import functional as F
MODES=["BF16","INT1","INT2","INT4","INT8","FP2_E1M0","FP2_E0M1","FP4_E2M1","FP4_E3M0","FP8_E4M3","FP8_E5M2","Posit4","Posit8"]
def levels(mode,es=1):
    if mode.startswith("INT"): book=codebook("INT",int(mode[3:]))
    elif mode.startswith("Posit"):book=codebook("Posit",int(mode[5:]),es=es)
    else:
        m=re.fullmatch(r"FP(\d+)_E(\d+)M(\d+)",mode)
        if not m:raise ValueError(mode)
        book=codebook("FP",*map(int,m.groups()))
    return sorted(set(v for v in book if v is not None))
def fake(x,mode,es=1,per_channel=False):
    if mode=="FP32":return x
    if mode=="BF16":return x.to(torch.bfloat16).float()
    b=torch.tensor(levels(mode,es),device=x.device,dtype=torch.float32)
    dims=tuple(range(1,x.ndim)) if per_channel else tuple(range(x.ndim))
    hi=x.amax(dim=dims,keepdim=True).clamp_min(0)
    lo=(-x.amin(dim=dims,keepdim=True)).clamp_min(0)
    scale=torch.maximum(hi/b[-1].clamp_min(1e-30),lo/(-b[0]).clamp_min(1e-30))
    scale=torch.where(scale>0,scale,torch.ones_like(scale))
    y=x/scale
    ix=torch.bucketize(y.contiguous(),b).clamp(1,len(b)-1)
    left,right=b[ix-1],b[ix]
    return torch.where((y-left).abs()<=(right-y).abs(),left,right)*scale
def prune(w,n):
    if n==8:return torch.ones_like(w,dtype=torch.bool)
    if n not in (0,1,2,4):raise ValueError("retained must be 0,1,2,4,8")
    flat=w.reshape(w.shape[0],-1)
    pad=(-flat.shape[1])%8
    x=F.pad(flat,(0,pad)).reshape(flat.shape[0],-1,8)
    mask=torch.zeros_like(x,dtype=torch.bool)
    if n:mask.scatter_(-1,x.abs().topk(n,dim=-1).indices,True)
    return mask.reshape(flat.shape[0],-1)[:,:flat.shape[1]].reshape_as(w)
class QuantLayer(nn.Module):
    def __init__(self,layer,wmode,amode,n,es):
        super().__init__()
        self.layer=layer;self.amode=amode;self.es=es
        w=layer.weight.detach().float();mask=prune(w,n)
        self.register_buffer("weight",fake(w*mask,wmode,es,True)*mask)
    def forward(self,x):
        x=fake(x.float(),self.amode,self.es)
        l=self.layer
        if isinstance(l,nn.Linear):return F.linear(x,self.weight,l.bias)
        return l._conv_forward(x,self.weight,l.bias)
def convert(model,wmode,amode,n=8,es=1,overrides=None):
    model=copy.deepcopy(model).float().eval();overrides=overrides or {}
    def walk(parent,prefix=""):
        for name,child in list(parent.named_children()):
            path=prefix+name
            if isinstance(child,(nn.Conv2d,nn.Linear)):
                m=overrides.get(path,{})
                setattr(parent,name,QuantLayer(child,m.get("weight",wmode),m.get("activation",amode),m.get("retained",n),m.get("es",es)))
            else:walk(child,path+".")
    walk(model)
    return model
def arguments(parser):
    parser.add_argument("--weight",choices=MODES,default="INT4")
    parser.add_argument("--activation",choices=MODES,default="INT4")
    parser.add_argument("--retained",type=int,choices=[0,1,2,4,8],default=8)
    parser.add_argument("--es",type=int,default=1)
    parser.add_argument("--overrides",type=Path)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--output",type=Path,required=True)
    return parser
def report(args,metrics):
    args.output.parent.mkdir(parents=True,exist_ok=True)
    payload={"configuration":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},"metrics":metrics,"method":"operand fake quantization, FP32 accumulation; not hardware timing"}
    args.output.write_text(json.dumps(payload,indent=2,allow_nan=False))
    print(json.dumps(payload,indent=2))
def variants(model,args):
    overrides=json.loads(args.overrides.read_text()) if args.overrides else {}
    yield "FP32",model.float().eval()
    yield "BF16",convert(model,"BF16","BF16")
    yield "candidate",convert(model,args.weight,args.activation,args.retained,args.es,overrides)
