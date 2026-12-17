import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
class AccuracyTests(unittest.TestCase):
    def test_formats(self):
        x=torch.tensor([[-1.,0.,1.],[.2,-.5,.7]])
        for mode in MODES:
            y=fake(x,mode)
            self.assertEqual(y.shape,x.shape)
            self.assertTrue(torch.isfinite(y).all())
    def test_pruning(self):
        w=torch.arange(16.).reshape(2,8)
        for n in (0,1,2,4,8):self.assertTrue((prune(w,n).sum(1)==n).all())
    def test_linear(self):
        model=nn.Sequential(nn.Linear(8,3)).eval()
        x=torch.randn(2,8)
        for mode in MODES:
            y=convert(model,mode,mode,4)(x)
            self.assertEqual(tuple(y.shape),(2,3))
            self.assertTrue(torch.isfinite(y).all())
    def test_conv(self):
        m=nn.Sequential(nn.Conv2d(3,4,3,padding=1))
        x=torch.randn(2,3,8,8)
        self.assertEqual(convert(m,"FP4_E2M1","Posit8",2)(x).shape,(2,4,8,8))
if __name__=="__main__":unittest.main()
