import hashlib,tempfile,unittest
from pathlib import Path
from verify_snapshot import verify
class TestSnapshot(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.p=Path(self.tmp.name); (self.p/'history').mkdir(); self.f=self.p/'history/a.json'; self.f.write_bytes(b'{}\n'); self.m=self.p/'manifest'; self.m.write_text(hashlib.sha256(self.f.read_bytes()).hexdigest()+'  history/a.json\n')
    def tearDown(self): self.tmp.cleanup()
    def test_pass(self): self.assertTrue(verify(self.p,self.m)['passed'])
    def test_licence_entry(self):
        licence = self.p / "LICENSE"
        licence.write_bytes(b"licence")
        self.m.write_text(self.m.read_text() + hashlib.sha256(licence.read_bytes()).hexdigest() + "  LICENSE\n")
        self.assertEqual(verify(self.p, self.m)["checked"], 2)
        licence.unlink()
        self.assertEqual(verify(self.p, self.m)["missing"], ["LICENSE"])
    def test_missing(self): self.f.unlink(); self.assertEqual(verify(self.p,self.m)['missing'],['history/a.json'])
    def test_corrupt(self): self.f.write_bytes(b'{}'); self.assertEqual(verify(self.p,self.m)['corrupt'],['history/a.json'])
    def test_extra(self): (self.p/'history/b.json').write_text('{}'); self.assertEqual(verify(self.p,self.m)['extra'],['history/b.json'])
    def test_symlink(self): self.f.unlink(); (self.p/'b').write_bytes(b'{}\n'); self.f.symlink_to(self.p/'b'); self.assertEqual(verify(self.p,self.m)['corrupt'],['history/a.json'])
    def test_duplicate(self): self.m.write_text(self.m.read_text()*2); self.assertRaises(ValueError,verify,self.p,self.m)
    def test_invalid(self): self.m.write_text('f'*64+'  history/../a.json\n'); self.assertRaises(ValueError,verify,self.p,self.m)
    def test_empty(self): self.m.write_text(''); self.assertRaises(ValueError,verify,self.p,self.m)
if __name__=='__main__': unittest.main(verbosity=2)
