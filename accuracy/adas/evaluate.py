"""Semantic segmentation on Cityscapes validation: mIoU and pixel accuracy."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from torchvision.datasets import Cityscapes
from torchvision.transforms import functional as TF
from torchvision.models.segmentation import deeplabv3_resnet50
from torch.utils.data import DataLoader
# Cityscapes official train IDs; 255 is ignored.
IDS=[7,8,11,12,13,17,19,20,21,22,23,24,25,26,27,28,31,32,33]
def transform(image,target):
    x=TF.normalize(TF.to_tensor(image.resize((1024,512))),[.485,.456,.406],[.229,.224,.225])
    y=TF.pil_to_tensor(target.resize((1024,512),resample=0)).squeeze(0).long()
    z=torch.full_like(y,255)
    for i,k in enumerate(IDS):z[y==k]=i
    return x,z
@torch.inference_mode()
def evaluate(model,loader,device):
    hist=torch.zeros(19,19,dtype=torch.int64)
    for x,y in loader:
        p=model(x.to(device))["out"].argmax(1).cpu()
        valid=y<19
        hist+=torch.bincount((19*y[valid]+p[valid]),minlength=361).reshape(19,19)
    h=hist.double();union=h.sum(0)+h.sum(1)-h.diag()
    if not (union>0).any():raise ValueError("no valid pixels")
    return {"mIoU":float((h.diag()[union>0]/union[union>0]).mean()),"pixel_accuracy":float(h.diag().sum()/h.sum())}
def main():
    p=arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--root",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True)
    a=p.parse_args();model=deeplabv3_resnet50(weights=None,weights_backbone=None,num_classes=19,aux_loss=False)
    model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True),strict=True)
    ds=Cityscapes(str(a.root),split="val",mode="fine",target_type="semantic",transforms=transform)
    loader=DataLoader(ds,batch_size=a.batch,shuffle=False)
    results={}
    for name,m in variants(model,a):
        results[name]=evaluate(m.to(a.device),loader,a.device);m.cpu()
    report(a,results)
if __name__=="__main__":main()
