"""Step 4: MedProb-style linear probe on frozen hidden states (no VLM training).
Compares, per layer, how much label information is linearly recoverable with image+text vs text only.
If probe AUC (full) > probe AUC (text_only) but zero-shot AUCs are equal, the image information is
present inside the model but not used in generation -- the 'present but not propagated' case."""
import argparse
import config, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import roc_auc_score

def probe(H, y):
    aucs = []
    for layer in range(H.shape[1]):
        X = H[:, layer, :]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        p = cross_val_predict(clf, X, y, cv=LeaveOneOut(), method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, p))
    return np.array(aucs)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--label-col", default=config.LABEL_COL)
    a = ap.parse_args()
    y = pd.read_csv(f"{a.results}/scores.csv")[a.label_col].astype(int).values
    for cond in ("full", "text_only"):
        try: H = np.load(f"{a.results}/hidden_{cond}.npy")
        except FileNotFoundError: continue
        aucs = probe(H, y)
        print(f"{cond:10s} best layer {aucs.argmax():2d}  AUC {aucs.max():.3f}   (per-layer: {np.round(aucs,2).tolist()})")

if __name__ == "__main__":
    main()
