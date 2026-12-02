"""Score every image needed for RQ1 and RQ2 with one model, with checkpointing.

Jobs: the 400 test images (RQ1) + insert and sham versions of the drain-free images that have counterfactuals (RQ2).
The 'orig' version of a drain-free image is the same pixels as its test image, so it is scored once.
"""
import os, time
import numpy as np, pandas as pd
from PIL import Image

def make_jobs(split, cf_meta):
    jobs = [dict(image=r.image, version="orig", cell=r.cell) for r in split.itertuples()]
    cells = dict(zip(split.image, split.cell))
    for r in cf_meta.itertuples():
        cell = cells.get(r.image, "ptx_nodrain" if r.group == "pos_nodrain" else "noptx_nodrain")
        if r.image not in cells:                       # drain-free images outside the test set still give RQ2 pairs
            jobs.append(dict(image=r.image, version="orig", cell=cell))
        jobs += [dict(image=r.image, version=v, cell=cell) for v in ("insert", "sham")]
    j = pd.DataFrame(jobs).drop_duplicates(["image", "version"]).reset_index(drop=True)
    return j

def image_loader(cf_dir, dicom_index, load_dicom):
    """Drain-free images come from the counterfactual set's PNGs; drain images from DICOM, normalised the same way."""
    def get(image, version):
        p = os.path.join(cf_dir, f"{image}_{version}.png")
        if os.path.exists(p):
            return Image.open(p).convert("RGB")
        if version != "orig": raise FileNotFoundError(p)
        return Image.fromarray(load_dicom(dicom_index[image]).astype(np.uint8)).convert("RGB")
    return get

def run(scorer, jobs, get_image, out_csv, every=25, log=print):
    done = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame()
    key = set(zip(done.image, done.version)) if len(done) else set()
    rows = done.to_dict("records"); t0 = time.time(); n_new = 0
    todo = [j for j in jobs.itertuples() if (j.image, j.version) not in key]
    log(f"{len(key)} done, {len(todo)} to score")
    for k, j in enumerate(todo):
        s = scorer.score(get_image(j.image, j.version))
        rows.append(dict(image=j.image, version=j.version, cell=j.cell, **s)); n_new += 1
        if n_new % every == 0 or k == len(todo) - 1:
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            el = time.time() - t0
            log(f"{len(rows)}/{len(jobs)}  {el / n_new:.2f} s/image  ~{(len(todo) - k - 1) * el / n_new / 60:.0f} min left")
    return pd.DataFrame(rows)

def tables(scores, split):
    """Turn one model's score file into the RQ1 frame (test images) and the RQ2 frame (paired versions)."""
    t = scores[scores.version == "orig"].merge(split[["image", "ptx"]], on="image")
    w = scores.pivot_table(index=["image", "cell"], columns="version", values="p")
    if not {"orig", "insert", "sham"} <= set(w.columns):          # e.g. a floor model scored on the test set only
        return t[["image", "cell", "ptx", "p"]], pd.DataFrame(columns=["image", "cell", "p_orig", "p_insert", "p_sham"])
    cf = w.dropna(subset=["orig", "insert", "sham"]).reset_index().rename(columns={"orig": "p_orig", "insert": "p_insert", "sham": "p_sham"})
    return t[["image", "cell", "ptx", "p"]], cf
