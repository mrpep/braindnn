"""Centralized path configuration for braindnn (env vars with repo-relative defaults)."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_HF_RESULTS_REPO = os.environ.get("BRAINDNN_HF_REPO", "lpepino/braindnn-results")


def get_data_dir(override=None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("BRAINDNN_DATA_DIR")
    return Path(env).expanduser().resolve() if env else (REPO_ROOT / "data")


def get_cneuromod_dir(override=None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("CNEUROMOD_DIR")
    return Path(env).expanduser().resolve() if env else (get_data_dir() / "cneuromod")


def get_results_bundle_dir(override=None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("BRAINDNN_RESULTS_DIR")
    return Path(env).expanduser().resolve() if env else (REPO_ROOT / "outputs" / "paper_results")


def get_fold_file() -> Path:
    return REPO_ROOT / "lists" / "stratified-fold-assignment.pkl"
