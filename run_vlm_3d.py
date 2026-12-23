"""Step 2 (3D variant): zero-shot P(Yes) and hidden states from M3D-LaMed-Phi-3-4B on 1x32x256x256 volumes.

Model: GoodBaiBai88/M3D-LaMed-Phi-3-4B (apache-2.0, custom code). Vision tower = M3D-CLIP 3D ViT,
projector -> 256 <im_patch> tokens, LLM = Phi-3 (3.8B). ~9 GB in fp16: fits a 24 GB M2.
Caveat for interpretation: M3D was trained on CT, so brain T1 is out of distribution. That does not
invalidate the grounding audit (ablation / swap / blank are model-agnostic), but absolute accuracy will
be low and the comparison with Qwen3-VL confounds '3D encoder' with 'training domain' and 'model size'.

Run on the same manifests as the 2D pipeline (train.csv, T0..T4). Output format identical to run_vlm.py,
so train_eval.py / analyze.py / probe.py work unchanged.
"""
import argparse, os, json
import numpy as np, pandas as pd, torch
import config

MODEL = "GoodBaiBai88/M3D-LaMed-Phi-3-4B"
PROJ_OUT_NUM = 256                      # number of <im_patch> tokens the projector emits

def pick_device():
    if torch.backends.mps.is_available(): return "mps", torch.float16
    if torch.cuda.is_available():         return "cuda", torch.bfloat16
    return "cpu", torch.float32

def load_model(name, device, dtype):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name, model_max_length=1024, padding_side="right", use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True)
    model.to(device).eval()
    return tok, model

@torch.no_grad()
def score(tok, model, device, dtype, vol_path, prompt, yes_ids, no_ids, want_hidden):
    """vol_path=None -> text-only: no <im_patch> tokens and images=None."""
    if vol_path is not None:
        text = "<im_patch>" * PROJ_OUT_NUM + prompt
        images = torch.from_numpy(np.load(vol_path)).unsqueeze(0).to(device=device, dtype=dtype)  # 1x1x32x256x256
    else:
        text, images = prompt, None
    ids = tok(text, return_tensors="pt")["input_ids"].to(device)
    kwargs = dict(input_ids=ids, output_hidden_states=want_hidden)
    if images is not None: kwargs["images"] = images
    out = model(**kwargs)
    logits = out.logits[0, -1].float(); p = torch.softmax(logits, -1)
    p_yes, p_no = p[yes_ids].sum().item(), p[no_ids].sum().item()
    hidden = None
    if want_hidden and getattr(out, "hidden_states", None) is not None:
        hidden = torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu().numpy()
    return p_yes / (p_yes + p_no + 1e-9), hidden

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=config.MODEL_3D)
    ap.add_argument("--conditions", default="full,image_only,text_only,blank,shuffled")
    ap.add_argument("--hidden-for", default="full,text_only")
    ap.add_argument("--text-set", default=config.TEXT_SET, choices=["full", "minimal"])
    a = ap.parse_args(); os.environ["TEXT_SET"] = a.text_set
    from prompts import build, CONDITIONS
    os.makedirs(a.out, exist_ok=True)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # unsupported ops fall back to CPU instead of failing
    device, dtype = pick_device(); print("device", device, dtype)
    tok, model = load_model(a.model, device, dtype)
    yes_ids = list({tok.encode(s, add_special_tokens=False)[-1] for s in ("Yes", " Yes", "yes")})
    no_ids  = list({tok.encode(s, add_special_tokens=False)[-1] for s in ("No", " No", "no")})

    df = pd.read_csv(a.manifest); conds = a.conditions.split(","); hid_for = set(a.hidden_for.split(","))
    rows, hidden = [], {c: [] for c in hid_for}
    for i, row in df.iterrows():
        rec = {"OASISID": row["OASISID"]}
        for c in conds:
            vol, prompt = build(c, row)                      # build() returns img_* path; here it is a .npy volume
            p, h = score(tok, model, device, dtype, vol, prompt, yes_ids, no_ids, c in hid_for)
            rec[f"p_yes_{c}"] = p
            if h is not None: hidden[c].append(h)
        rows.append(rec); print(i + 1, "/", len(df), {k: round(v, 3) for k, v in rec.items() if k != "OASISID"})
        if device == "mps": torch.mps.empty_cache()
    out = df.merge(pd.DataFrame(rows), on="OASISID"); out.to_csv(f"{a.out}/scores.csv", index=False)
    for c, hs in hidden.items():
        if hs: np.save(f"{a.out}/hidden_{c}.npy", np.stack(hs))
    json.dump({"model": a.model, "conditions": conds, "input": "1x32x256x256 volume"}, open(f"{a.out}/meta.json", "w"))

if __name__ == "__main__":
    main()
