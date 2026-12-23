"""Train a classifier on frozen Qwen3-VL hidden states (81 subjects), evaluate on the 20 held-out
subjects under each condition. Requires run_vlm.py to have been run with --conditions full on
train.csv and on every T*.csv (it saves hidden_full.npy = (n, n_layers, d) and scores.csv).

Decision rule: compare each manipulated condition with T0 per subject (paired). A model that uses
the image shows a shift of P(patient) in the direction of the substituted image (T1, T2, T4);
a text-only model shows ~0 shift there and a full flip under T3.
"""
import argparse
import config, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, accuracy_score
from scipy.stats import wilcoxon

def load(d): return np.load(f"{d}/hidden_full.npy"), pd.read_csv(f"{d}/scores.csv")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="results dir for train.csv")
    ap.add_argument("--tests", required=True, help="comma list of name=results_dir, e.g. T0=work/res/T0,T1=work/res/T1")
    ap.add_argument("--label-col", default=config.LABEL_COL); ap.add_argument("--layer", type=int, default=None)
    a = ap.parse_args()

    Htr, dtr = load(a.train); ytr = dtr[a.label_col].astype(int).values
    # choose layer by 5-fold CV on the training set only (never on the 20)
    if a.layer is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=0); best = (-1, 0)
        for L in range(Htr.shape[1]):
            s = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
                                Htr[:, L], ytr, cv=cv, scoring="roc_auc").mean()
            if s > best[0]: best = (s, L)
        a.layer = best[1]; print(f"layer chosen on train CV: {a.layer} (AUC {best[0]:.3f})")
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(Htr[:, a.layer], ytr)

    P = {}
    for item in a.tests.split(","):
        name, d = item.split("="); H, df = load(d)
        P[name] = clf.predict_proba(H[:, a.layer])[:, 1]; yte = df[a.label_col].astype(int).values
        print(f"{name:16s} AUC {roc_auc_score(yte, P[name]):.3f}  acc {accuracy_score(yte, P[name] > .5):.2f}  "
              f"zero-shot AUC {roc_auc_score(yte, df['p_yes_full']):.3f}")

    print("\n== paired shift of P(patient) relative to T0 (trained head) ==")
    for name in P:
        if name == "T0": continue
        d = P[name] - P["T0"]
        print(f"{name:16s} mean Δ {d.mean():+.3f}  median |Δ| {np.median(np.abs(d)):.3f}  "
              f"flips {np.mean((P[name] > .5) != (P['T0'] > .5)):.2f}  Wilcoxon p {wilcoxon(d).pvalue:.3g}")
    print("\nReading: T1/T2/T4 Δ≈0 and T3 flips≈1 -> text-only. T1 Δ opposite in sign to the label and T3 flips<1 -> image is used.")

if __name__ == "__main__":
    main()
