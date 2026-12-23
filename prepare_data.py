"""Step 1: locate T1w files, build 2D montages from 3D volumes, merge with clinical CSV.

Why montage rather than a 3D encoder: Qwen3-VL's vision tower is 2D (ViT on image patches).
Replacing it with a 3D encoder needs retraining on thousands of volumes, which 81 subjects
cannot support. A multi-slice montage keeps the model unchanged (condition A in the proposal)
and is the standard way to test 2D VLMs on volumetric data.
"""
import argparse, glob, os, re
import numpy as np, pandas as pd, nibabel as nib
import config
from PIL import Image

def load_t1(path):
    img = nib.as_closest_canonical(nib.load(path))          # RAS orientation
    vol = img.get_fdata().astype(np.float32)
    lo, hi = np.percentile(vol[vol > 0], [1, 99])            # robust intensity window
    vol = np.clip((vol - lo) / (hi - lo + 1e-6), 0, 1)
    return vol

def montage(vol, n=9, size=224):
    """3x3 grid: 3 axial, 3 coronal, 3 sagittal slices through the central 40% of the brain."""
    tiles = []
    for axis in (2, 1, 0):                                  # axial, coronal, sagittal in RAS
        L = vol.shape[axis]
        for f in (0.40, 0.50, 0.60):
            sl = np.take(vol, int(L * f), axis=axis)
            sl = np.rot90(sl)
            im = Image.fromarray((sl * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
            tiles.append(im)
    grid = Image.new("L", (size * 3, size * 3))
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % 3) * size, (i // 3) * size))
    return grid.convert("RGB")

def shuffled(im, patch=32, seed=0):
    a = np.array(im); h, w = a.shape[:2]
    ps = [a[y:y+patch, x:x+patch] for y in range(0, h, patch) for x in range(0, w, patch)]
    rng = np.random.default_rng(seed); rng.shuffle(ps)
    out = np.zeros_like(a); k = 0
    for y in range(0, h, patch):
        for x in range(0, w, patch):
            out[y:y+patch, x:x+patch] = ps[k]; k += 1
    return Image.fromarray(out)

def pick_one_t1_per_session(files):
    """OASIS sessions may hold several T1 runs (run-01, run-02 ...). Keep one per (OASISID, day):
    a file without a run tag first, otherwise the lowest run number. Returns list of (sid, day, path)."""
    best = {}
    for f in files:
        m = re.search(r"(OAS\d+)_MR_d(\d+)", f)            # from the session folder name, robust to file-name variants
        if m is None:
            print("skip (no OASxxxx_MR_dxxxx in path):", f); continue
        sid, day = m.group(1), int(m.group(2))
        r = re.search(r"_run-(\d+)_", os.path.basename(f))
        rank = int(r.group(1)) if r else 0
        key = (sid, day)
        if key not in best or rank < best[key][0]:
            if key in best: print(f"multiple T1 runs for {sid} d{day}: keeping run {rank}")
            best[key] = (rank, f)
    return [(sid, day, f) for (sid, day), (_, f) in sorted(best.items())]

def main():
    ap = argparse.ArgumentParser()
    config.add_path_arg(ap, "--root", config.OASIS_ROOT, "dir containing OAS*_MR_d*/ folders")
    config.add_path_arg(ap, "--csv", config.OASIS_CSV, "clinical csv with OASISID")
    ap.add_argument("--test-root", default=config.TEST_ROOT, help="held-out images folder (optional)")
    ap.add_argument("--test-csv", default=config.TEST_CSV, help="held-out clinical csv (optional)")
    ap.add_argument("--label-col", default=config.LABEL_COL)
    ap.add_argument("--out", default=config.WORK_DIR)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/img", exist_ok=True)

    def collect(root, csv, split):
        files = glob.glob(os.path.join(root, "OAS*_MR_d*", "anat*", "sub-*_T1w.nii.gz"))
        rows = []
        for sid, day, f in pick_one_t1_per_session(files):
            vol = load_t1(f); im = montage(vol)
            p_real = f"{a.out}/img/{sid}_d{day}_real.png"; im.save(p_real)
            Image.new("RGB", im.size, (128, 128, 128)).save(p_real.replace("real", "blank"))
            shuffled(im).save(p_real.replace("real", "shuffled"))
            rows.append({"OASISID": sid, "mr_day": day, "img_real": p_real,
                         "img_blank": p_real.replace("real", "blank"), "img_shuffled": p_real.replace("real", "shuffled")})
        imgs = pd.DataFrame(rows)
        clin = pd.read_csv(csv, sep=None, engine="python", encoding="utf-8-sig")
        clin.columns = clin.columns.str.strip()
        merged = imgs.merge(clin, on="OASISID", how="inner", validate="one_to_one")
        merged["split"] = split
        print(f"[{split}] images {len(imgs)} | clinical {len(clin)} | merged {len(merged)}")
        return merged

    parts = [collect(a.root, a.csv, "train")]
    if a.test_root and a.test_csv:
        parts.append(collect(a.test_root, a.test_csv, "test"))
    merged = pd.concat(parts, ignore_index=True)
    assert not merged["OASISID"].duplicated().any(), "same OASISID appears in train and test"
    if "Category" in merged.columns and a.label_col not in merged.columns:
        merged[a.label_col] = (merged["Category"].str.lower() == "patient").astype(int)
    merged = merged.dropna(subset=[a.label_col])
    merged.to_csv(f"{a.out}/manifest.csv", index=False)
    print(merged["split"].value_counts().to_dict(), "written to", f"{a.out}/manifest.csv")

if __name__ == "__main__":
    main()
