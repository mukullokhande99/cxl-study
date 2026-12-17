"""Prior-work workload runner. Plugins supply original model and evaluation logic."""
import argparse,importlib.util,json,sys
from pathlib import Path
from common import *
REGISTRY=json.loads((Path(__file__).parent/"workloads.json").read_text())
def load_plugin(path):
    spec=importlib.util.spec_from_file_location("tcxl_user_adapter",path)
    if spec is None or spec.loader is None:raise ValueError("invalid adapter")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
def native(args):
    from torchvision import models,datasets,transforms
    from torch.utils.data import DataLoader
    model=getattr(models,args.model)(weights=None,num_classes=args.classes)
    model.load_state_dict(torch.load(args.checkpoint,map_location="cpu",weights_only=True),strict=True)
    ds=datasets.ImageFolder(args.data,transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]))
    if len(ds.classes)!=args.classes:raise ValueError("dataset class count mismatch")
    loader=DataLoader(ds,batch_size=args.batch,shuffle=False)
    @torch.inference_mode()
    def score(m):
        correct=total=0
        for x,y in loader:
            pred=m(x.to(args.device)).argmax(1).cpu()
            correct+=int((pred==y).sum());total+=len(y)
        if not total:raise ValueError("empty dataset")
        return {"top1":correct/total,"samples":total}
    return model,score
def main():
    p=arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--model",required=True,choices=[r["id"] for r in REGISTRY])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--classes",type=int,default=1000)
    p.add_argument("--adapter",type=Path,help="trusted local Python plugin implementing build and evaluate")
    a=p.parse_args();entry=next(r for r in REGISTRY if r["id"]==a.model)
    if entry["adapter"]=="external":raise SystemExit("Classical pipeline: use original executable and task metric; no neural W/A quantization.")
    if entry["adapter"]=="existing":raise SystemExit("Use accuracy/adas/evaluate.py or accuracy/xr/evaluate.py as documented.")
    if a.adapter:
        plugin=load_plugin(a.adapter)
        model=plugin.build(a)
        def score(m):return plugin.evaluate(m,a)
    elif entry["adapter"]=="native":model,score=native(a)
    else:raise SystemExit("Supply --adapter for this model; original architecture, checkpoint and metric implementation required.")
    if not isinstance(model,nn.Module):raise TypeError("adapter must return torch.nn.Module")
    layers=sum(isinstance(m,(nn.Conv2d,nn.Linear)) for m in model.modules())
    if layers==0:raise ValueError("no supported Conv2d/Linear layers; implement a custom quantization adapter")
    results={}
    for name,m in variants(model,a):
        results[name]=score(m.to(a.device));m.cpu()
    report(a,{"workload":entry,"quantizable_modules":layers,"variants":results})
if __name__=="__main__":main()
