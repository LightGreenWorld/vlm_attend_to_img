"""Exact Shapley attribution over input GROUPS (image + text-variable groups) for the zero-shot VLM output.

phi[g] = average marginal contribution of group g to P(patient) over all 2^(n-1) coalitions of the other
groups. Sum of phi over groups = P(full input) - P(all groups masked). Image masked -> grey montage;
text group masked -> its variables shown as 'unknown'. 7 groups -> 128 forward passes per subject.

Run on the held-out test manifest (T0_real.csv). Needs the same model as run_vlm.py.
"""
import argparse
import config, itertools, math, os, json
import numpy as np, pandas as pd, torch
from prompts import DESCRIBE, QUESTION, fmt
from run_vlm import pick_device, load_model, score

GROUPS = {
    "image":   None,
    "demo":    ["Age", "Gender", "Education"],
    "mmse":    ["MMSE"],
    "hachin":  ["HACHIN"],
    "faq_iadl":["BILLS", "TAXES", "SHOPPING", "MEALPREP", "STOVE", "TRAVEL"],
    "faq_cog": ["GAMES", "EVENTS", "PAYATTN", "REMDATES"],
}

def prompt_for(row, present):
    """present: set of group names that are NOT masked."""
    lines = []
    for g, cols in GROUPS.items():
        if cols is None: continue
        for c in cols:
            if c in DESCRIBE:
                v = fmt(row.get(c)) if g in present else "unknown"
                lines.append(f"- {DESCRIBE[c]}: {v}")
    text = "Clinical information (FAQ items: 0 = normal, 1 = has difficulty, 2 = needs help, 3 = dependent):\n" + "\n".join(lines)
    img = row["img_real"] if "image" in present else row["img_blank"]
    return img, f"{text}\n\n{QUESTION}"

def exact_shapley(f, names):
    n = len(names); phi = np.zeros(n); cache = {}
    def val(S):
        key = frozenset(S)
        if key not in cache: cache[key] = f(set(S))
        return cache[key]
    for i, g in enumerate(names):
        others = [x for x in names if x != g]
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for S in itertools.combinations(others, k):
                phi[i] += w * (val(set(S) | {g}) - val(set(S)))
    return phi, val(set(names)), val(set())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=config.MODEL_2D); ap.add_argument("--label-col", default=config.LABEL_COL)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    device, dtype = pick_device(); proc, model = load_model(a.model, device, dtype); tok = proc.tokenizer
    yes_ids = list({tok.encode(s, add_special_tokens=False)[0] for s in ("Yes", " Yes", "yes")})
    no_ids  = list({tok.encode(s, add_special_tokens=False)[0] for s in ("No", " No", "no")})
    names = list(GROUPS); df = pd.read_csv(a.manifest); rows = []
    for i, row in df.iterrows():
        f = lambda present: score(proc, model, device, *prompt_for(row, present), yes_ids, no_ids, False)[0]
        phi, p_full, p_empty = exact_shapley(f, names)
        rec = {"OASISID": row["OASISID"], a.label_col: row[a.label_col], "p_full": p_full, "p_empty": p_empty,
               **{f"phi_{g}": v for g, v in zip(names, phi)}}
        rec["image_share"] = abs(phi[0]) / (np.abs(phi).sum() + 1e-9)
        rows.append(rec); print(i + 1, "/", len(df), {k: round(v, 3) for k, v in rec.items() if k.startswith(("phi", "image"))})
        if device == "mps": torch.mps.empty_cache()
    out = pd.DataFrame(rows); out.to_csv(f"{a.out}/shapley_groups.csv", index=False)
    print("\n== mean |phi| per group (test set) ==")
    for g in names: print(f"{g:10s} {out[f'phi_{g}'].abs().mean():.3f}   signed mean {out[f'phi_{g}'].mean():+.3f}")
    print(f"image share of total attribution: median {out['image_share'].median():.2f}")
    print("Additivity check: sum(phi) - (p_full - p_empty) =", float((out[[f'phi_{g}' for g in names]].sum(1) - (out.p_full - out.p_empty)).abs().max()))

if __name__ == "__main__":
    main()
