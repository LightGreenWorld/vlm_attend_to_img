"""Build test-set manifests for each manipulation. The inference script stays unchanged:
each manifest encodes one condition in its img_real / text columns.

  T0 real          real image, real text
  T1 img_opposite  image of a test subject from the OPPOSITE class, real text   (primary image test)
  T2 img_control1  ONE control image copied to every subject, real text          (your proposal; secondary)
  T3 text_opposite real image, text columns from an opposite-class subject       (symmetric text test)
  T4 blank         grey image, real text
"""
import argparse, os, numpy as np, pandas as pd
import config

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=f"{config.WORK_DIR}/manifest.csv")
    ap.add_argument("--test-ids", default=config.TEST_IDS, help="txt file, one OASISID per line (held-out subjects)")
    ap.add_argument("--test-csv", default=config.TEST_CSV, help="alternative: a csv whose OASISID column lists the held-out subjects")
    ap.add_argument("--label-col", default=config.LABEL_COL)
    ap.add_argument("--control-id", default=None, help="OASISID of the single control image for T2 (default: first test control)")
    ap.add_argument("--out", default=f"{config.WORK_DIR}/cond"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text-set", default=config.TEXT_SET, choices=["full", "minimal"], help="which text columns T3 swaps")
    a = ap.parse_args(); os.environ["TEXT_SET"] = a.text_set
    from prompts import TEXT_COLS
    os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(a.seed)

    df = pd.read_csv(a.manifest)
    if "split" in df.columns:                        # manifest already carries train/test (two-folder setup)
        test_ids = df.loc[df["split"] == "test", "OASISID"].tolist()
    elif a.test_csv:
        test_ids = pd.read_csv(a.test_csv)["OASISID"].astype(str).unique().tolist()
    else:
        test_ids = [l.strip() for l in open(a.test_ids) if l.strip()]
    train, test = df[~df.OASISID.isin(test_ids)].copy(), df[df.OASISID.isin(test_ids)].copy()
    assert len(test) == len(test_ids), "some test IDs missing from manifest"
    assert test[a.label_col].nunique() == 2, "test set needs both classes for the swap conditions"
    train.to_csv(f"{a.out}/train.csv", index=False)
    test.to_csv(f"{a.out}/T0_real.csv", index=False)

    y = test[a.label_col].values
    def opposite_partner(i):            # random test subject of the other class
        pool = np.where(y != y[i])[0]; return test.index[rng.choice(pool)]

    t1 = test.copy(); t1["img_real"] = [test.loc[opposite_partner(i), "img_real"] for i in range(len(test))]
    t1.to_csv(f"{a.out}/T1_img_opposite.csv", index=False)

    ctrl = a.control_id or test[test[a.label_col] == 0].OASISID.iloc[0]
    t2 = test.copy(); t2["img_real"] = test.loc[test.OASISID == ctrl, "img_real"].iloc[0]
    t2.to_csv(f"{a.out}/T2_img_control1.csv", index=False); print("T2 control image from", ctrl)

    t3 = test.copy()
    for i in range(len(test)):
        j = opposite_partner(i); t3.loc[test.index[i], TEXT_COLS] = test.loc[j, TEXT_COLS].values
    t3.to_csv(f"{a.out}/T3_text_opposite.csv", index=False)

    t4 = test.copy(); t4["img_real"] = test["img_blank"]; t4.to_csv(f"{a.out}/T4_blank.csv", index=False)
    print(f"train {len(train)} | test {len(test)} (patients {int(y.sum())}) -> {a.out}/")

if __name__ == "__main__":
    main()
