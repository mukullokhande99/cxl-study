"""Run independent W/A sweeps. Forward task arguments after --."""
import argparse,subprocess,sys
from pathlib import Path
from itertools import product
from common import MODES
p=argparse.ArgumentParser();p.add_argument("task",choices=["adas","xr"]);p.add_argument("--out",type=Path,required=True);p.add_argument("--weights",nargs="+",choices=MODES,default=MODES[1:]);p.add_argument("--activations",nargs="+",choices=MODES,default=MODES[1:]);p.add_argument("--ratios",nargs="+",type=int,choices=[0,1,2,4,8],default=[8,4,2]);p.add_argument("--cross",action="store_true");a,extra=p.parse_known_args()
if extra and extra[0]=="--":extra=extra[1:]
pairs=list(product(a.weights,a.activations)) if a.cross else [(w,w) for w in a.weights if w in a.activations]
if not pairs:raise SystemExit("No matching modes; use --cross")
for (w,v),n in product(pairs,a.ratios):
    out=a.out/f"{w}__{v}__{n}.json"
    subprocess.run([sys.executable,str(Path(__file__).parent/a.task/"evaluate.py"),"--weight",w,"--activation",v,"--retained",str(n),"--output",str(out),*extra],check=True)
