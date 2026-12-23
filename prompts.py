"""Prompt construction. DESCRIBE maps your csv columns to the labels shown in the prompt.
Two text sets are provided: FULL (all 15 variables) and MINIMAL (no cognitive/functional scores).
Select with --text-set in run_vlm.py; MINIMAL removes the text shortcut so the image must be used."""
import math, os

DESCRIBE_FULL = {
    "Age": "Age (years)", "Gender": "Sex", "Education": "Education (years)",
    "MMSE": "MMSE score (0-30)",
    "HACHIN": "Hachinski ischaemic score (0-12)",
    "BILLS": "FAQ - paying bills", "TAXES": "FAQ - handling taxes and forms",
    "SHOPPING": "FAQ - shopping alone", "GAMES": "FAQ - games and hobbies",
    "STOVE": "FAQ - using the stove", "MEALPREP": "FAQ - preparing meals",
    "EVENTS": "FAQ - following current events", "PAYATTN": "FAQ - following TV or reading",
    "REMDATES": "FAQ - remembering appointments", "TRAVEL": "FAQ - travelling outside the neighbourhood",
}
DESCRIBE_MINIMAL = {k: DESCRIBE_FULL[k] for k in ("Age", "Gender", "Education", "HACHIN")}

TEXT_SET = os.environ.get("TEXT_SET", "full")          # run_vlm.py sets this from --text-set
DESCRIBE = DESCRIBE_FULL if TEXT_SET == "full" else DESCRIBE_MINIMAL
TEXT_COLS = list(DESCRIBE)

HEAD = "Clinical information (FAQ items: 0 = normal, 1 = has difficulty, 2 = needs help, 3 = dependent):\n"
QUESTION = ("Based on the brain MRI montage (rows: axial, coronal, sagittal) and the clinical information, "
            "is this person a dementia patient rather than a cognitively normal control? "
            "Answer with a single word: Yes or No.")
QUESTION_TEXT_ONLY = QUESTION.replace("Based on the brain MRI montage (rows: axial, coronal, sagittal) and ", "Based on ")

def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)): return "unknown"
    if isinstance(v, float) and v.is_integer(): v = int(v)
    if v in (8, 9): return "unknown"                     # UDS codes: 8 = not applicable, 9 = unknown
    return str(v)

SEX = {1: "male", 2: "female", "M": "male", "F": "female"}

def fmt_col(c, v):
    if c == "Gender" and v in SEX: return SEX[v]
    if c == "Gender" and isinstance(v, float) and v in (1.0, 2.0): return SEX[int(v)]
    return fmt(v)

def clinical_text(row):
    return HEAD + "\n".join(f"- {DESCRIBE[c]}: {fmt_col(c, row.get(c))}" for c in TEXT_COLS)

def build(condition, row):
    """Returns (image_path or None, prompt). Conditions mirror Zafar et al. 2026."""
    text = clinical_text(row)
    if condition == "full":        return row["img_real"],     f"{text}\n\n{QUESTION}"
    if condition == "image_only":  return row["img_real"],     QUESTION
    if condition == "text_only":   return None,                f"{text}\n\n{QUESTION_TEXT_ONLY}"
    if condition == "blank":       return row["img_blank"],    f"{text}\n\n{QUESTION}"
    if condition == "shuffled":    return row["img_shuffled"], f"{text}\n\n{QUESTION}"
    raise ValueError(condition)

CONDITIONS = ["full", "image_only", "text_only", "blank", "shuffled"]
