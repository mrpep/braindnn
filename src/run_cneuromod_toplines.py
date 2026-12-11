"""Leave-one-subject-out (LOSO) inter-subject noise ceilings on CNeuroMod Friends.

Computes both:
1. LOSO inter-subject Ridge regression topline (predicting subject s's 1,000 parcels
   from the mean of the other 3 subjects using 5-fold season CV on S1-S5, tested on S6).
2. LOSO inter-subject RSA ceiling across full_brain, nh2015_coverage, and top50_predictable.
"""
import json
import sys
from pathlib import Path

import fire
import joblib
import numpy as np
from loguru import logger
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from config import get_cneuromod_dir, get_results_bundle_dir
from cneuromod_data import CNeuroModLoader
from hyper import GridSearch
from learning import RidgeWithNorm
from ridge_grid import ridge_multi_alpha, search_hyperparameters_cv_grouped_grid
from run_rsa import CNEUROMOD_SUBJECTS, N_PARCELS, _condensed_rdm, _load_cneuromod_rois, _sample_cneuromod_items
from run_voxel_regression import compute_pearson_r_vectorized


def _normalize(X_train, X_test):
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


def _assemble_loso_episodes(loaders, target_s, eps):
    other_s = [s for s in CNEUROMOD_SUBJECTS if s != target_s]
    Xs, Ys, groups = [], [], []
    for ep in eps:
        y = loaders[target_s].load_fmri(ep)
        others = [loaders[o].load_fmri(ep) for o in other_s]
        T = min([len(y)] + [len(o) for o in others])
        Xs.append(np.mean([o[:T] for o in others], axis=0).astype(np.float32))
        Ys.append(y[:T].astype(np.float32))
        groups.append(np.full(T, int(ep[1:3]), dtype=np.int32))
    return np.vstack(Xs), np.vstack(Ys), np.concatenate(groups)


def run_cneuromod_toplines(
    output_dir='results',
    cneuromod_dir=None,
    results_bundle_dir=None,
    regression=True,
    rsa=True,
    tau=3,
    n_per_ep=15,
    seed=42,
):
    cn_dir = get_cneuromod_dir(cneuromod_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loaders = {s: CNeuroModLoader(data_dir=cn_dir, subject=s) for s in CNEUROMOD_SUBJECTS}
    ceilings = {}

    if regression:
        common_eps = sorted(set.intersection(*(set(l.get_available_episodes()) for l in loaders.values())))
        train_eps = [ep for ep in common_eps if int(ep[1:3]) in (1, 2, 3, 4, 5)]
        test_eps = [ep for ep in common_eps if int(ep[1:3]) == 6]
        base_alphas = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
        per_subject = {}
        for s in CNEUROMOD_SUBJECTS:
            logger.info(f'Fitting LOSO inter-subject Ridge regression ceiling for {s}...')
            X_tr, Y_tr, groups = _assemble_loso_episodes(loaders, s, train_eps)
            X_te, Y_te, _ = _assemble_loso_episodes(loaders, s, test_eps)
            X_tr, X_te = _normalize(X_tr, X_te)

            def create_grid():
                return GridSearch(
                    grid=[{'alpha': a} for a in base_alphas],
                    extend_edges=['alpha'],
                    edge_limits={'alpha': [1e-49, 1e50]},
                )

            best_models, _ = search_hyperparameters_cv_grouped_grid(
                X_tr, Y_tr, groups,
                metric_fn=compute_pearson_r_vectorized,
                hyper_fn=create_grid,
                model_cls=RidgeWithNorm,
                n_splits=5,
            )
            best_alphas = [m['alpha'] for m in best_models]
            solutions = ridge_multi_alpha(X_tr, Y_tr, sorted(set(best_alphas)))
            pred_cache = {float(a): solutions[float(a)].predict(X_te) for a in set(best_alphas)}
            test_r = np.zeros(Y_te.shape[1], dtype=np.float32)
            for p in range(Y_te.shape[1]):
                r_val = np.corrcoef(Y_te[:, p], pred_cache[float(best_alphas[p])][:, p])[0, 1]
                test_r[p] = 0.0 if np.isnan(r_val) else r_val
            per_subject[s] = test_r.tolist()
        ceilings['reg_loso_per_subject_r'] = per_subject

    if rsa:
        items, flat = _sample_cneuromod_items(cn_dir, tau=tau, n_per_ep=n_per_ep, seed=seed)
        rois = _load_cneuromod_rois(results_bundle_dir)
        brain_X = {}
        for s in CNEUROMOD_SUBJECTS:
            M = np.zeros((len(flat), N_PARCELS), dtype=np.float32)
            ep_cache = {}
            for j, (ep, tr) in enumerate(flat):
                if ep not in ep_cache:
                    ep_cache[ep] = loaders[s].load_fmri(ep)
                M[j] = ep_cache[ep][tr + tau]
            brain_X[s] = M
        rsa_loso = {}
        for roi_name, idx in rois.items():
            loso_vals = []
            for s in CNEUROMOD_SUBJECTS:
                others = np.mean([brain_X[o][:, idx] for o in CNEUROMOD_SUBJECTS if o != s], axis=0)
                loso_vals.append(float(spearmanr(_condensed_rdm(brain_X[s][:, idx]), _condensed_rdm(others))[0]))
            rsa_loso[roi_name] = {
                'r_mean': float(np.mean(loso_vals)),
                'r_se': float(np.std(loso_vals, ddof=1) / np.sqrt(len(loso_vals))),
                'r_per_subject': loso_vals,
            }
            logger.info(f'LOSO RSA ceiling [{roi_name}]: {rsa_loso[roi_name]["r_mean"]:.4f}')
        ceilings['rsa_loso'] = rsa_loso

    out_json = out_dir / 'cneuromod_ceilings.json'
    out_json.write_text(json.dumps(ceilings, indent=2))
    logger.info(f'Saved CNeuroMod ceilings -> {out_json}')
    return ceilings


if __name__ == '__main__':
    fire.Fire(run_cneuromod_toplines)
