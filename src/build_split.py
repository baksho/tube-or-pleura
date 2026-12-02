"""Build the balanced 2x2 test set (pneumothorax x drain), 100 images per cell.

Inputs (all public):
  - SIIM-ACR train-rle.csv (torchxrayvision copy, 12,047 images)
  - Saab et al. drain labels cxr_tube_dict.pkl (1,951 images)
  - metadata.csv of the drain-insertion set (which drain-free images have counterfactuals)
Output: data/test_split.csv with columns image, ptx, drain, cell, has_cf
"""
import argparse, pickle
import numpy as np, pandas as pd

class _Safe(pickle.Unpickler):                    # the label file is a plain dict; refuse anything else
    def find_class(self, m, n): raise pickle.UnpicklingError(f"blocked {m}.{n}")

def main(rle_csv, tube_pkl, cf_meta, out, n=100, seed=0):
    rle = pd.read_csv(rle_csv); rle.columns = [c.strip() for c in rle.columns]
    enc = rle["EncodedPixels"].astype(str).str.strip()
    ptx = (enc != "-1").groupby(rle["ImageId"]).any()               # positive if any mask row
    tube = _Safe(open(tube_pkl, "rb")).load()
    df = pd.DataFrame({"image": list(tube), "drain": [bool(tube[i]) for i in tube]})
    df = df[df.image.isin(ptx.index)].copy()
    df["ptx"] = df.image.map(ptx).astype(bool)
    cf = pd.read_csv(cf_meta)
    df["has_cf"] = df.image.isin(set(cf.image))
    df["cell"] = np.where(df.ptx, "ptx", "noptx") + "_" + np.where(df.drain, "drain", "nodrain")
    rng = np.random.default_rng(seed)
    parts = []
    for cell, g in df.groupby("cell"):
        if cell.endswith("nodrain"):
            g = g[g.has_cf]                                          # drain-free cells: only images with counterfactuals
        if len(g) < n: raise SystemExit(f"{cell}: only {len(g)} images, need {n}")
        parts.append(g.loc[rng.choice(g.index, n, replace=False)])
    split = pd.concat(parts).sort_values(["cell", "image"])[["image", "ptx", "drain", "cell", "has_cf"]]
    split.to_csv(out, index=False)
    print("available per cell:", df.groupby("cell").size().to_dict())
    print("selected per cell:", split.groupby("cell").size().to_dict())
    return split

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rle", required=True); ap.add_argument("--tubes", required=True)
    ap.add_argument("--cf-meta", required=True); ap.add_argument("--out", default="data/test_split.csv")
    a = ap.parse_args(); main(a.rle, a.tubes, a.cf_meta, a.out)
