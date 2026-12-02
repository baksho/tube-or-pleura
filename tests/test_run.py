import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
CF = os.environ.get("DRAIN_CF_DIR", os.path.join(ROOT, "drain_cf_v4"))   # unzipped drain_cf_v4 (not in git)
import sys, os, numpy as np, pandas as pd, torch, tempfile, hashlib
from run_scoring import make_jobs, image_loader, run, tables
from metrics import rq1, rq2
split = pd.read_csv(os.path.join(ROOT, "data", "test_split.csv")); meta = pd.read_csv(os.path.join(CF, "metadata.csv"))
jobs = make_jobs(split, meta)
print(jobs.groupby(["cell", "version"]).size().unstack())
assert len(jobs) == 400 + 120 + 200 + 2 * 320 - 200, len(jobs)      # 400 test + extra drain-free origs + inserts/shams
# fake DICOM loader for the 200 drain images (no DICOMs here): deterministic grey image
fake_dicom = lambda path: np.full((64, 64), int(hashlib.md5(path.encode()).hexdigest(), 16) % 200, np.float32)
idx = {i: i for i in split.image}
get = image_loader(CF, idx, fake_dicom)
# fake scorer: a "shortcut" model that detects inserted drains by brightness difference vs the original, to check pairing
class FakeScorer:
    def score(self, img):
        a = np.asarray(img, np.float32)
        return dict(p=float(1 / (1 + np.exp(-(a.mean() - 100) / 20))), margin=0.0, mass=0.9)
with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, "s.csv")
    sub = jobs[jobs.image.isin(list(meta.image[:30]) + list(split[split.drain].image[:20]))]
    s1 = run(FakeScorer(), sub.iloc[:40], get, out, every=10, log=lambda *_: None)     # interrupted run
    s2 = run(FakeScorer(), sub, get, out, every=10, log=print)                         # resume
    assert len(s2) == len(sub) and not s2.duplicated(["image", "version"]).any()
    t, cf = tables(s2, split)
    print(len(t), "RQ1 rows;", len(cf), "RQ2 pairs;", "insert brighter on average:", (cf.p_insert > cf.p_orig).mean())
    assert (cf.p_insert >= cf.p_orig).mean() > 0.95                 # drains add brightness, so the fake score rises
print("run_scoring tests passed")

# tables() on a test-set-only score file (floor model): RQ1 rows kept, no RQ2 pairs, no crash
t_only, cf_only = tables(s2[s2.version == "orig"], split)
assert len(t_only) == len(t) and len(cf_only) == 0 and list(cf_only.columns) == ["image", "cell", "p_orig", "p_insert", "p_sham"]
print("floor-model tables ok")
