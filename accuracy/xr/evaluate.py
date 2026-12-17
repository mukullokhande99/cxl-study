"""Image-based gaze direction regression: angular error on a held-out manifest."""
import sys,argparse,csv,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from PIL import Image
from torchvision.models import resnet18
from torchvision.transforms import Compose,Resize,ToTensor,Normalize
from torch.utils.data import Dataset,DataLoader
class Gaze(Dataset):
    def __init__(self,manifest):
        self.root=manifest.parent
        with manifest.open() as f:self.rows=list(csv.DictReader(f))
        self.transform=Compose([Resize((224,224)),ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(self.root/r["image"]) as im:x=self.transform(im.convert("RGB"))
        y=torch.tensor([float(r[k]) for k in ("gx","gy","gz")])
        if not torch.isfinite(y).all() or y.norm()==0:raise ValueError("invalid gaze vector")
        return x,F.normalize(y,dim=0)
@torch.inference_mode()
def evaluate(model,loader,device):
    errors=[]
    for x,y in loader:
        raw=model(x.to(device)).cpu()
        if not torch.isfinite(raw).all():raise ValueError("nonfinite prediction")
        pred=F.normalize(raw,dim=1)
        errors.extend(torch.rad2deg(torch.acos((pred*y).sum(1).clamp(-1,1))).tolist())
    if not errors:raise ValueError("empty manifest")
    e=torch.tensor(errors)
    return {"mean_angular_error_deg":float(e.mean()),"median_angular_error_deg":float(e.quantile(.5)),"p95_angular_error_deg":float(e.quantile(.95)),"samples":len(errors)}
def main():
    p=arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True)
    a=p.parse_args();model=resnet18(weights=None);model.fc=nn.Linear(model.fc.in_features,3)
    model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True),strict=True)
    loader=DataLoader(Gaze(a.manifest),batch_size=a.batch,shuffle=False)
    results={}
    for name,m in variants(model,a):
        results[name]=evaluate(m.to(a.device),loader,a.device);m.cpu()
    report(a,results)
if __name__=="__main__":main()
