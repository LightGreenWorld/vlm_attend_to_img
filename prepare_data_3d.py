"""Step 1 (3D variant): T1 volume -> 1x32x256x256 .npy for M3D-LaMed, plus blank / 3D-shuffled versions.
Writes the same manifest columns as prepare_data.py (img_real / img_blank / img_shuffled) so that
make_conditions.py works unchanged; the paths simply point to .npy volumes instead of PNGs.

Preprocessing follows the M3D convention (whole volume resampled to D=32, H=W=256, intensities in [0,1]).
No skull-stripping is applied by default; M3D was trained on raw CT volumes. Pass --skullstrip if your
T1s are already brain-extracted and you want to keep them that way (no-op flag for documentation).
"""
import argparse, glob, os, re
import numpy as np, pandas as pd, nibabel as nib
import config
from scipy.ndimage import zoom

TARGET = (32, 256, 256)   # D, H, W  (M3D input)

def load_t1_volume(path):
    img = nib.as_closest_canonical(nib.load(path))            # RAS
    vol = img.get_fdata().astype(np.float32)                   # x, y, z
    vol = np.transpose(vol, (2, 1, 0))                         # -> z(axial depth), y, x
    vol = vol[:, ::-1, :]                                      # anterior up, like a radiological montage
    lo, hi = np.percentile(vol[vol > 0], [1, 99])
    vol = np.clip((vol - lo) / (hi - lo + 1e-6), 0, 1)
    factors = [t / s for t, s in zip(TARGET, vol.shape)]
    vol = zoom(vol, factors, order=1).astype(np.float32)       # trilinear resample to 32x256x256
    return vol[None]                                           # 1 x D x H x W

def shuffled_3d(vol, block=(8, 32, 32), seed=0):
    """Permute 3D blocks: destroys anatomy, keeps intensity statistics (3D analogue of patch shuffle)."""
    v = vol[0]; D, H, W = v.shape; bd, bh, bw = block
    blocks = [v[z:z+bd, y:y+bh, x:x+bw] for z in range(0, D, bd) for y in range(0, H, bh) for x in range(0, W, bw)]
    rng = np.random.default_rng(seed); rng.shuffle(blocks)
    out = np.zeros_like(v); k = 0
    for z in range(0, D, bd):
        for y in range(0, H, bh):
            for x in range(0, W, bw):
                out[z:z+bd, y:y+bh, x:x+bw] = blocks[k]; k += 1
    return out[None]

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
    ap.add_argument("--test-root", default=config.TEST_ROOT); ap.add_argument("--test-csv", default=config.TEST_CSV)
    ap.add_argument("--label-col", default=config.LABEL_COL); ap.add_argument("--out", default=config.WORK_DIR + "3d")
    ap.add_argument("--skullstrip", action="store_true")
    a = ap.parse_args(); os.makedirs(f"{a.out}/vol", exist_ok=True)

    def collect(root, csv, split):
        rows = []
        files = glob.glob(os.path.join(root, "OAS*_MR_d*", "anat*", "sub-*_T1w.nii.gz"))
        for sid, day, f in pick_one_t1_per_session(files):
            vol = load_t1_volume(f)
            p = f"{a.out}/vol/{sid}_d{day}_real.npy"; np.save(p, vol)
            np.save(p.replace("real", "blank"), np.full_like(vol, float(vol.mean())))
            np.save(p.replace("real", "shuffled"), shuffled_3d(vol))
            rows.append({"OASISID": sid, "mr_day": day, "img_real": p,
                         "img_blank": p.replace("real", "blank"), "img_shuffled": p.replace("real", "shuffled")})
        imgs = pd.DataFrame(rows); clin = pd.read_csv(csv)
        merged = imgs.merge(clin, on="OASISID", how="inner", validate="one_to_one"); merged["split"] = split
        print(f"[{split}] volumes {len(imgs)} | clinical {len(clin)} | merged {len(merged)}")
        return merged

    parts = [collect(a.root, a.csv, "train")]
    if a.test_root and a.test_csv: parts.append(collect(a.test_root, a.test_csv, "test"))
    merged = pd.concat(parts, ignore_index=True)
    assert not merged["OASISID"].duplicated().any(), "same OASISID appears in train and test"
    if "Category" in merged.columns and a.label_col not in merged.columns:
        merged[a.label_col] = (merged["Category"].str.lower() == "patient").astype(int)
    merged = merged.dropna(subset=[a.label_col])
    merged.to_csv(f"{a.out}/manifest.csv", index=False)
    print(merged["split"].value_counts().to_dict(), "written to", f"{a.out}/manifest.csv")

if __name__ == "__main__":
    main()
