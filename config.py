"""Reads .env (project root, or any parent of the current directory) and exposes defaults for CLI args.
Nothing here is required: every script still accepts --root / --csv / --out / --test-ids explicitly,
and an explicit argument always wins over .env."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")   # project root .env (works from any cwd)
load_dotenv()                                            # then cwd/.env or parents, if different

def env(key, default=None):
    v = os.getenv(key)
    return v if v not in (None, "") else default

OASIS_ROOT = env("OASIS_ROOT")          # train images
OASIS_CSV  = env("OASIS_CSV")           # train clinical csv
TEST_ROOT  = env("TEST_ROOT")           # test images  (optional: if unset, everything is one pool)
WORK_DIR   = env("WORK_DIR", "work")
TEST_IDS   = env("TEST_IDS", "test_ids.txt")
TEST_CSV   = env("TEST_CSV")            # test clinical csv
MODEL_2D   = env("MODEL_2D", "Qwen/Qwen3-VL-4B-Instruct")
MODEL_3D   = env("MODEL_3D", "GoodBaiBai88/M3D-LaMed-Phi-3-4B")
LABEL_COL  = env("LABEL_COL", "label")
TEXT_SET   = env("TEXT_SET", "full")

def add_path_arg(ap, flag, default, help_):
    """required only when neither the CLI nor .env provides a value."""
    ap.add_argument(flag, default=default, required=default is None, help=help_ + (" [from .env]" if default else ""))
