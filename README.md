# VLM grounding test on OASIS-3 (Apple Silicon)

Question: does the model's answer depend on the T1 image, on the clinical text, or both?

Files
  prepare_data.py      nii.gz -> 3x3 slice montage PNG (+ blank / shuffled), merge with csv -> manifest.csv   [2D, Qwen3-VL]
  prepare_data_3d.py   nii.gz -> 1x32x256x256 .npy volume (+ blank / 3D-shuffled) -> manifest.csv            [3D, M3D-LaMed]
  prompts.py           your 15 clinical columns -> prompt text; --text-set full|minimal
  make_conditions.py   train.csv + test manifests T0 real, T1 img_opposite, T2 img_control1, T3 text_opposite, T4 blank
  run_vlm.py           zero-shot P(Yes) + hidden states with Qwen3-VL (2D montage)
  run_vlm_3d.py        same with M3D-LaMed-Phi-3-4B (3D volume)
  train_eval.py        logistic head on frozen hidden states: train on 81, paired evaluation on 20 under T0-T4
  analyze.py           AUC per condition, Blank Drop, VRS, text-shortcut, paired bootstrap (single-manifest 5-condition run)
  probe.py             per-layer linear probe, leave-one-out CV
  shap_modality.py     exact Shapley over 7 input groups (image + 6 text groups) on the zero-shot output

Install
  uv venv --python 3.11 && uv sync                # base
  uv sync --extra m3d                             # + M3D-LaMed deps
  uv sync --extra mlx                             # + MLX (16 GB Macs; generation only)

Memory on a 24 GB M2: Qwen3-VL-8B fp16 (~17 GB) is borderline -> use Qwen/Qwen3-VL-4B-Instruct (~9 GB).
M3D-LaMed-Phi-3-4B (~9 GB) fits.

Paths via .env (recommended)
  cp .env.example .env     # then edit OASIS_ROOT/OASIS_CSV (train), TEST_ROOT/TEST_CSV (held-out), WORK_DIR, MODEL_2D ...
  Train and test may live in separate folders: prepare_data.py processes both and writes one manifest with a
  'split' column; make_conditions.py then needs no test-id file.
  With .env filled, --root / --csv / --out / --test-ids / --model / --label-col / --text-set can all be omitted;
  an explicit CLI argument still overrides .env. .env is git-ignored; commit .env.example instead.

Label: csv column Category ("patient"/"control") -> label 1/0 is created automatically (--label-col label).

Run (2D)
  uv run python prepare_data.py                     # uses .env
  uv run python make_conditions.py
  for m in train T0_real T1_img_opposite T2_img_control1 T3_text_opposite T4_blank; do
    uv run python run_vlm.py --manifest work/cond/$m.csv --out work/res/$m --conditions full --hidden-for full
  done
  uv run python train_eval.py --train work/res/train \
    --tests T0=work/res/T0_real,T1=work/res/T1_img_opposite,T2=work/res/T2_img_control1,T3=work/res/T3_text_opposite,T4=work/res/T4_blank
  Repeat the run_vlm / train_eval steps with --text-set minimal (output to work/res_min) and compare.

Run (3D): same commands with prepare_data_3d.py, run_vlm_3d.py and --out work3d.

Optional
  uv run python run_vlm.py --manifest work/manifest.csv --out work/res_all --model Qwen/Qwen3-VL-4B-Instruct   # 5 conditions on all subjects
  uv run python analyze.py --results work/res_all/scores.csv --label-col label
  uv run python shap_modality.py --manifest work/cond/T0_real.csv --out work/res/shap --model Qwen/Qwen3-VL-4B-Instruct
