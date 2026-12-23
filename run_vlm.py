"""Step 2: zero-shot scoring under 5 conditions with Qwen3-VL. Saves P(Yes) and hidden states.

Prompting vs fine-tuning (your point 8): with 81 subjects, fine-tuning (even LoRA) cannot be
validated honestly -- any held-out fold has ~16 subjects. Start zero-shot; add linear probing
on frozen hidden states (probe.py), which needs no training of the VLM. If grounding is weak
and you later have hundreds of subjects, LoRA with attention supervision is the next step.
"""
import argparse, os, json
import numpy as np, pandas as pd, torch
import config
from PIL import Image

def pick_device():
    if torch.backends.mps.is_available(): return "mps", torch.float16   # bf16 on MPS is slow/partial
    if torch.cuda.is_available():         return "cuda", torch.bfloat16
    return "cpu", torch.float32

def load_model(name, device, dtype):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(name)
    model = Qwen3VLForConditionalGeneration.from_pretrained(name, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.to(device).eval()
    return proc, model

@torch.no_grad()
def score(proc, model, device, image_path, prompt, yes_ids, no_ids, want_hidden):
    content = ([{"type": "image", "image": image_path}] if image_path else []) + [{"type": "text", "text": prompt}]
    msgs = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    images = [Image.open(image_path).convert("RGB")] if image_path else None
    inputs = proc(text=[text], images=images, return_tensors="pt").to(device)
    out = model(**inputs, output_hidden_states=want_hidden)
    logits = out.logits[0, -1].float()
    p = torch.softmax(logits, -1)
    p_yes, p_no = p[yes_ids].sum().item(), p[no_ids].sum().item()
    hidden = None
    if want_hidden:   # last-token hidden state at every layer -> (n_layers, d)
        hidden = torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu().numpy()
    return p_yes / (p_yes + p_no + 1e-9), hidden

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=config.MODEL_2D)
    ap.add_argument("--conditions", default="full,image_only,text_only,blank,shuffled")
    ap.add_argument("--hidden-for", default="full,text_only", help="conditions for which to save hidden states")
    ap.add_argument("--text-set", default=config.TEXT_SET, choices=["full", "minimal"])
    a = ap.parse_args()
    os.environ["TEXT_SET"] = a.text_set
    from prompts import build, CONDITIONS
    os.makedirs(a.out, exist_ok=True)
    device, dtype = pick_device(); print("device", device, dtype)
    proc, model = load_model(a.model, device, dtype)
    tok = proc.tokenizer
    yes_ids = list({tok.encode(s, add_special_tokens=False)[0] for s in ("Yes", " Yes", "yes")})
    no_ids  = list({tok.encode(s, add_special_tokens=False)[0] for s in ("No", " No", "no")})

    df = pd.read_csv(a.manifest); conds = a.conditions.split(","); hid_for = set(a.hidden_for.split(","))
    rows, hidden = [], {c: [] for c in hid_for}
    for i, row in df.iterrows():
        rec = {"OASISID": row["OASISID"]}
        for c in conds:
            img, prompt = build(c, row)
            p, h = score(proc, model, device, img, prompt, yes_ids, no_ids, c in hid_for)
            rec[f"p_yes_{c}"] = p
            if h is not None: hidden[c].append(h)
        rows.append(rec); print(i + 1, "/", len(df), {k: round(v, 3) for k, v in rec.items() if k != "OASISID"})
        if device == "mps": torch.mps.empty_cache()
    out = df.merge(pd.DataFrame(rows), on="OASISID")
    out.to_csv(f"{a.out}/scores.csv", index=False)
    for c, hs in hidden.items():
        if hs: np.save(f"{a.out}/hidden_{c}.npy", np.stack(hs))      # (n_subjects, n_layers, d)
    json.dump({"model": a.model, "conditions": conds}, open(f"{a.out}/meta.json", "w"))

if __name__ == "__main__":
    main()
