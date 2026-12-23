"""Step 3: does the answer depend on the image? Metrics follow Zafar et al. 2026, adapted to continuous P(Yes)."""
import argparse
import config, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon

def auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) > 1 else np.nan

def boot_diff(y, p1, p2, B=5000, seed=0):
    rng = np.random.default_rng(seed); n = len(y); d = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if len(set(y[idx])) < 2: continue
        d.append(auc(y[idx], p1[idx]) - auc(y[idx], p2[idx]))
    return np.percentile(d, [2.5, 97.5])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--label-col", default=config.LABEL_COL)
    a = ap.parse_args()
    df = pd.read_csv(a.results); y = df[a.label_col].astype(int).values
    P = {c: df[f"p_yes_{c}"].values for c in ["full", "image_only", "text_only", "blank", "shuffled"] if f"p_yes_{c}" in df}

    print("\n== AUC per condition (n=%d, positives=%d) ==" % (len(y), y.sum()))
    for c, p in P.items(): print(f"{c:12s} AUC = {auc(y, p):.3f}")

    print("\n== Image-dependence metrics ==")
    print(f"Blank Drop            AUC(full) - AUC(blank)    = {auc(y,P['full'])-auc(y,P['blank']):+.3f}  95%CI {boot_diff(y,P['full'],P['blank'])}")
    print(f"Visual Reliance Score AUC(full) - AUC(shuffled) = {auc(y,P['full'])-auc(y,P['shuffled']):+.3f}  95%CI {boot_diff(y,P['full'],P['shuffled'])}")
    print(f"Text shortcut         AUC(full) - AUC(text_only)= {auc(y,P['full'])-auc(y,P['text_only']):+.3f}  95%CI {boot_diff(y,P['full'],P['text_only'])}")
    print(f"Image alone           AUC(image_only)           = {auc(y,P['image_only']):.3f}")

    # per-subject: how much does P(Yes) move when the image is replaced?
    d_blank = np.abs(P["full"] - P["blank"]); d_shuf = np.abs(P["full"] - P["shuffled"]); d_text = np.abs(P["full"] - P["text_only"])
    print("\n== Per-subject |ΔP(Yes)| (median) ==")
    print(f"full vs blank {np.median(d_blank):.3f} | full vs shuffled {np.median(d_shuf):.3f} | full vs text_only {np.median(d_text):.3f}")
    print(f"Image Sensitivity (share of subjects whose decision flips under shuffle): {np.mean((P['full']>.5)!=(P['shuffled']>.5)):.2f}")
    print(f"Wilcoxon full vs text_only P(Yes): p = {wilcoxon(P['full'], P['text_only']).pvalue:.3g}")

    print("\nReading: Blank Drop ≈ 0 and |ΔP| ≈ 0 -> the model is answering from text/priors, not the scan.")
    print("         AUC(image_only) >> 0.5 but AUC(full) ≈ AUC(text_only) -> image carries signal that the model ignores when text is present.")

if __name__ == "__main__":
    main()
