import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"explorer"))
from engine import *
class EngineTests(unittest.TestCase):
    def test_codec(self):
        for p in (1,2,4,8):
            for codec in ("pattern","bitmap","coordinate"):
                g=[(x,tuple(i%(2**p) for i in range(n))) for n in PATTERNS for x in PATTERNS[n]]
                data,bits=pack_groups(g,p,codec)
                self.assertEqual(unpack_groups(data,len(g),p,codec,bits),g)
    def test_cache(self):
        c=Cache(128,1)
        self.assertFalse(c.read(0));self.assertTrue(c.read(0))
        self.assertFalse(c.read(128));self.assertFalse(c.read(0))
    def test_numeric(self):
        self.assertEqual(codebook("INT",2),[0,1,-2,-1])
        self.assertEqual(codebook("Posit",4)[0],0)
        self.assertEqual(codebook("Posit",4)[4],1)
        self.assertEqual(quantize([0,1,-1],codebook("INT",4))["mse"],0)
    def test_topologies(self):
        for topology in ("integrated","external","near"):
            c=default_config();c.update(topology=topology,jobs=1,N=16,K=16)
            r=evaluate(c)
            self.assertGreater(r["makespan_ns"],0)
            self.assertGreater(r["protocol_bytes"]["mem"],0)
            if topology=="near":self.assertEqual(r["protocol_bytes"]["mem"],align(c["M"]*c["N"]*4))
            self.assertEqual(r["protocol_bytes"]["cache"]>0,topology=="external")
    def test_resource(self):
        r=Resource(16,200,1)
        self.assertAlmostEqual(r.rate,.32)
        self.assertGreater(r.transfer(0,64),0)
    def test_eligible(self):
        c=default_config();c["engines"][0]["quality"]=.5;c["min_quality"]=.9
        c.update(N=16,K=16,jobs=1)
        self.assertNotEqual(simulate(c)["jobs"][0]["engine"],"INT")
    def test_concurrency(self):
        c=default_config();c.update(N=16,K=16,jobs=3)
        r=simulate(c)
        self.assertEqual(len(r["jobs"]),3)
        self.assertEqual(sum(x["jobs"] for x in r["engines"].values()),3)
        self.assertLess(r["jobs"][1]["start_ns"],r["jobs"][0]["finish_ns"])
        for x in r["jobs"]:self.assertGreaterEqual(x["finish_ns"],x["start_ns"])
    def test_residency(self):
        c=default_config();c.update(N=16,K=16,jobs=2)
        for e in c["engines"][1:]:e["enabled"]=False
        self.assertGreater(simulate(c)["tcm_hits"],0)
if __name__=="__main__":unittest.main()
