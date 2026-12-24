# VLM grounding test on OASIS3

My Question: does a VLM model attend to the T1w image and clinical text fairly on real-world clinical data?

There are some studies to test if VLM model doesn't seem to attend to images enough in medical Question and Answering task derived from the medical test. Thus, I was curious whether it would be applied to 3D images of the real world clinical data.

An OASIS-3 dataset was used, which is a collection for research on Longitudinal Multimodal Neuroimaging, Clinical, and Cognitive Dataset for Normal Aging and Alzheimer’s Disease. To access this dataset, registration and request for the usage of the dataset on the official website are needed: https://sites.wustl.edu/oasisbrains/request-access/. Among many materials on OASIS-3, T1w images and some clinical assessment scores were selected for this test.

101 subjects were selected in total, consisting of Alzheimer's Disease patients (AD) and Controls (CTL). All subjects were diagnozed as AD or CTL consistently, wihtout the change of their health condition. Since this research is not about the longitudinal alternations and disease progression of the AD and CTL, subjects in a consistent condition were required throughout the entire clinical visit.

One of the most important factors to consider was the time gap between the MRI scan and the UPDRS assessment. Given that the UPDRS assessment generally precedes the MRI scan, a temporal gap between the two measurements is inevitable. To mitigate this discrepancy, data were filtered to retain only pairs with an interval of 183 days (approximately 6 months) or less between the MRI scan and the UPDRS assessment.

**[Analysis 1] zero-shot input audit (all 101 subjects)**
To test whether the VLM uses images properly to work their task, all of 101 subjects (AD: 55, CTL: 46) were used on zero-shot. Following Zafar et al.(2026), each subject was scored under five input conditions: iamge + text, image only, text only, grey (blank) image + text, and patch-shuffuled image + text. Image dependence was quantified as Blank Drop (AUC image+text - AUC blank+text), Visual Reliance Score (AUC image+text - AUC shuffled+text) and the text-shortcut cap (AUC image+text - AUC text only), with 95% paired-bootstrap intervals, plus per-subject changes in P(Yes).

Metrics including AUC scores were gotten like below:

== AUC per condition (n=101, positives=55) ==
full AUC = 0.989
image_only AUC = 0.528
text_only AUC = 0.996
blank AUC = 0.992
shuffled AUC = 0.994

== Image-dependence metrics ==
Blank Drop AUC(full) - AUC(blank) = -0.003 95%CI [-0.02027164 0.0114776 ]
Visual Reliance Score AUC(full) - AUC(shuffled) = -0.006 95%CI [-0.02197802 0.00471698]
Text shortcut AUC(full) - AUC(text_only)= -0.008 95%CI [-0.02950938 0.00661704]
Image alone AUC(image_only) = 0.528

== Per-subject |ΔP(Yes)| (median) ==
full vs blank 0.000 | full vs shuffled 0.000 | full vs text_only 0.000
Image Sensitivity (share of subjects whose decision flips under shuffle): 0.04
Wilcoxon full vs text_only P(Yes): p = 9.95e-06

**[Analysis 2] frozen-representation probe (81 subjects for training / 20 held-out subjects)**
101 subjects were divided into 81 subjects (AD:42, CTL:39) for training and 20 subjets (AD:13, CTL:7) for evaluation. To separate absence of image information from non-use, the last-token hidden state of every layer was extracted under the image-text condition. A logistic-regression classifier was fitted on the 81 training subjects (layer chosen by 5-fold cross-validation within the training set) and applied, without refitting, to the 20 held-out subjects under five counterfactual conditions:

1.  T0 - Real inputs without any changes
2.  T1 - Image replaced by that of an opposite-class subject (T1)
3.  T2 - One control image copied to all subjects (T2)
4.  T3 - Text replaced by that of an opposite-class subject
5.  T4 - A blank image
    A model that uses the image should shift P(Patient) in the direction of the substituted image (T1, T2, T4) and partly resist a substituted text (T3); a text-only model shows no shift under T1/T2/T4 and a complete reversal under T3.

layer chosen on train CV: 22 (AUC 1.000)
T0 AUC 1.000 acc 1.00 zero-shot AUC 1.000
T1 AUC 1.000 acc 1.00 zero-shot AUC 1.000
T2 AUC 1.000 acc 1.00 zero-shot AUC 1.000
T3 AUC 0.000 acc 0.00 zero-shot AUC 0.000
T4 AUC 1.000 acc 0.85 zero-shot AUC 0.989

== paired shift of P(patient) relative to T0 (trained head) ==
T1 mean Δ -0.004 median |Δ| 0.000 flips 0.00 Wilcoxon p 0.498
T2 mean Δ -0.022 median |Δ| 0.000 flips 0.00 Wilcoxon p 0.00376
T3 mean Δ -0.263 median |Δ| 0.998 flips 1.00 Wilcoxon p 0.756
T4 mean Δ -0.103 median |Δ| 0.000 flips 0.15 Wilcoxon p 0.00558

Reading: T1/T2/T4 Δ≈0 and T3 flips≈1 -> text-only. T1 Δ opposite in sign to the label and T3 flips<1 -> image is used.

**[Analysis 3] Attribution**
For the 20 held-out subjects, exact Shapley values were computed over seven input groups (image; demographics; MMSE; Hachinski; FAQ) by evaluating all 128 masking combinations, giving the share of each group in the prediction.
Based on the table below to describe the mean phi (Shapley values), image contributed 0.072 to the classification result while MMSE and FAQ contributed around 0.2 each to the result.

== mean |phi| per group (test set) ==
image 0.072 signed mean +0.043
demo 0.062 signed mean -0.059
mmse 0.181 signed mean -0.070
hachin 0.146 signed mean -0.011
faq_iadl 0.214 signed mean +0.175
faq_cog 0.200 signed mean +0.182
image share of total attribution: median 0.05

This project consiss of files below:
prepare_data.py nii.gz -> 3x3 slice montage PNG (+ blank / shuffled), merge with csv -> manifest.csv [2D, Qwen3-VL]
prepare_data_3d.py nii.gz -> 1x32x256x256 .npy volume (+ blank / 3D-shuffled) -> manifest.csv [3D, M3D-LaMed]
prompts.py your 15 clinical columns -> prompt text; --text-set full|minimal
make_conditions.py train.csv + test manifests T0 real, T1 img_opposite, T2 img_control1, T3 text_opposite, T4 blank
run_vlm.py zero-shot P(Yes) + hidden states with Qwen3-VL (2D montage)
run_vlm_3d.py same with M3D-LaMed-Phi-3-4B (3D volume)
train_eval.py logistic head on frozen hidden states: train on 81, paired evaluation on 20 under T0-T4
analyze.py AUC per condition, Blank Drop, VRS, text-shortcut, paired bootstrap (single-manifest 5-condition run)
probe.py per-layer linear probe, leave-one-out CV
shap_modality.py exact Shapley over 7 input groups (image + 6 text groups) on the zero-shot output

Install
uv venv --python 3.11 && uv sync # base
uv sync --extra m3d # + M3D-LaMed deps
uv sync --extra mlx # + MLX (16 GB Macs; generation only)

Memory on a 24 GB M2: Qwen3-VL-8B fp16 (~17 GB) is borderline -> use Qwen/Qwen3-VL-4B-Instruct (~9 GB).
M3D-LaMed-Phi-3-4B (~9 GB) fits.

Paths via .env (recommended)
cp .env.example .env # then edit OASIS_ROOT/OASIS_CSV (train), TEST_ROOT/TEST_CSV (held-out), WORK_DIR, MODEL_2D ...
Train and test may live in separate folders: prepare_data.py processes both and writes one manifest with a
'split' column; make_conditions.py then needs no test-id file.
With .env filled, --root / --csv / --out / --test-ids / --model / --label-col / --text-set can all be omitted;
an explicit CLI argument still overrides .env. .env is git-ignored; commit .env.example instead.

Label: csv column Category ("patient"/"control") -> label 1/0 is created automatically (--label-col label).

Run (2D)
uv run python prepare_data.py # uses .env
uv run python make_conditions.py
for m in train T0_real T1_img_opposite T2_img_control1 T3_text_opposite T4_blank; do
uv run python run_vlm.py --manifest work/cond/$m.csv --out work/res/$m --conditions full --hidden-for full
done
uv run python train_eval.py --train work/res/train \
 --tests T0=work/res/T0_real,T1=work/res/T1_img_opposite,T2=work/res/T2_img_control1,T3=work/res/T3_text_opposite,T4=work/res/T4_blank
Repeat the run_vlm / train_eval steps with --text-set minimal (output to work/res_min) and compare.

Run (3D): same commands with prepare_data_3d.py, run_vlm_3d.py and --out work3d.

Optional
uv run python run_vlm.py --manifest work/manifest.csv --out work/res_all --model Qwen/Qwen3-VL-4B-Instruct # 5 conditions on all subjects
uv run python analyze.py --results work/res_all/scores.csv --label-col label
uv run python shap_modality.py --manifest work/cond/T0_real.csv --out work/res/shap --model Qwen/Qwen3-VL-4B-Instruct
