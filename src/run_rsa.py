"""Unified Cross-Validated RSA across NH2015, B2021, and CNeuroMod Friends.

Uses leave-one-fold-out / cross-validated layer selection (method='rdm_xval')
as the primary unbiased estimator for all three datasets, plus leave-one-subject-out
(LOSO) inter-subject noise ceilings (model='topline').
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import fire
import joblib
import numpy as np
from loguru import logger
from scipy.stats import rankdata, spearmanr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config import get_cneuromod_dir, get_data_dir, get_fold_file, get_results_bundle_dir
from cneuromod_data import CNeuroModLoader
from data import load_activations, load_fmri
from learning import RSA, rsa_layer_select
from specs import ALL_MODELS, layer_map

CNEUROMOD_SUBJECTS = ['sub-01', 'sub-02', 'sub-03', 'sub-05']
N_PARCELS = 1000


def _condensed_rdm(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float32))
    X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-10)
    S = np.corrcoef(X)
    iu = np.triu_indices(len(X), k=1)
    return (1.0 - S[iu]).astype(np.float32)


def _rank_z(v: np.ndarray) -> np.ndarray:
    r = rankdata(v).astype(np.float32)
    return (r - r.mean()) / (r.std() + 1e-12)


def _sample_cneuromod_items(cn_dir: Path, tau: int = 3, n_per_ep: int = 15, min_gap: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    loaders = {s: CNeuroModLoader(data_dir=cn_dir, subject=s) for s in CNEUROMOD_SUBJECTS}
    eps = sorted(set.intersection(*(set(l.get_available_episodes()) for l in loaders.values())))
    items = {}
    for ep in eps:
        t_ep = min(len(loaders[s].load_fmri(ep)) for s in CNEUROMOD_SUBJECTS) - tau
        n = max(1, min(n_per_ep, t_ep // max(1, min_gap)))
        block = max(1, t_ep // n)
        idx = [int(rng.integers(b * block, min((b + 1) * block, t_ep))) for b in range(n)]
        items[ep] = np.array(sorted(set(idx)), dtype=np.int64)
    return items, [(ep, int(tr)) for ep in sorted(items) for tr in items[ep]]


def _assign_episode_folds(eps, n_folds: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    folds, by_season = {}, {}
    for ep in eps:
        by_season.setdefault(ep[1:3], []).append(ep)
    for season in sorted(by_season):
        eplist = sorted(by_season[season])
        rng.shuffle(eplist)
        for i, ep in enumerate(eplist):
            folds[ep] = i % n_folds
    return folds


def _load_cneuromod_rois(results_bundle_dir: Path = None):
    bdir = get_results_bundle_dir(results_bundle_dir)
    rois = {'full_brain': np.arange(N_PARCELS, dtype=np.int64)}
    cov_path = bdir / 'nh2015_b2021_parcel_coverage.json'
    if cov_path.exists():
        cov = json.loads(cov_path.read_text())
        rois['nh2015_coverage'] = np.asarray(cov['intersection'], dtype=np.int64)
    npz_path = bdir / 'cneuromod_parcel_r.npz'
    if npz_path.exists():
        npz = np.load(npz_path, allow_pickle=True)
        if 'top50_indices' in npz:
            rois['top50_predictable'] = np.asarray(npz['top50_indices'], dtype=np.int64)
    return rois


def run_cneuromod_rsa(
    models='all',
    output_dir='results/rsa_cneuromod',
    cneuromod_dir=None,
    emb_root=None,
    results_bundle_dir=None,
    tau=3,
    n_per_ep=15,
    min_gap=5,
    n_folds=5,
    seed=42,
):
    """Cross-validated RSA on CNeuroMod Friends (episode-grouped 5-fold CV)."""
    cn_dir = get_cneuromod_dir(cneuromod_dir)
    emb_base = Path(emb_root) if emb_root else (cn_dir / 'embeddings')
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    items, flat = _sample_cneuromod_items(cn_dir, tau=tau, n_per_ep=n_per_ep, min_gap=min_gap, seed=seed)
    n_items = len(flat)
    ep_folds = _assign_episode_folds(sorted(items), n_folds=n_folds, seed=seed)
    item_folds = np.array([ep_folds[ep] for ep, _ in flat], dtype=np.int32)
    iu_i, iu_j = np.triu_indices(n_items, k=1)
    fi, fj = item_folds[iu_i], item_folds[iu_j]
    blocks = [
        (fi == a) & (fj == b) if a == b else ((fi == a) & (fj == b)) | ((fi == b) & (fj == a))
        for a in range(n_folds) for b in range(a, n_folds)
    ]

    rois = _load_cneuromod_rois(results_bundle_dir)
    logger.info(f'CNeuroMod CV-RSA: {n_items} TR items across {len(items)} episodes, ROIs={list(rois.keys())}')

    # Precompute brain RDMs per subject x ROI
    loaders = {s: CNeuroModLoader(data_dir=cn_dir, subject=s) for s in CNEUROMOD_SUBJECTS}
    brain_X = {}
    for s in CNEUROMOD_SUBJECTS:
        M = np.zeros((n_items, N_PARCELS), dtype=np.float32)
        ep_cache = {}
        for j, (ep, tr) in enumerate(flat):
            if ep not in ep_cache:
                ep_cache[ep] = loaders[s].load_fmri(ep)
            M[j] = ep_cache[ep][tr + tau]
        brain_X[s] = M

    brain_rdms = {
        roi_name: {s: _condensed_rdm(brain_X[s][:, idx]) for s in CNEUROMOD_SUBJECTS}
        for roi_name, idx in rois.items()
    }
    brain_rz = {
        roi_name: {s: _rank_z(rdm) for s, rdm in sdict.items()}
        for roi_name, sdict in brain_rdms.items()
    }

    if models == 'all':
        model_list = list(ALL_MODELS)
    elif isinstance(models, str):
        model_list = [m.strip() for m in models.split(',') if m.strip()]
    else:
        model_list = list(models)

    for m in model_list:
        out_pkl = out_root / m / 'RSA_cneuromod.pkl'
        if out_pkl.exists():
            logger.info(f'Skipping {m} (exists: {out_pkl})')
            continue

        # Load model activations at sampled TRs
        sample_ep = flat[0][0]
        sample_f = emb_base / m / f's{int(sample_ep[1:3])}' / f'friends_{sample_ep}.npz'
        if not sample_f.exists():
            logger.warning(f'Embeddings missing for {m} ({sample_f}), skipping.')
            continue
        avail_layers = list(np.load(sample_f).keys())
        layers = [l for l in (layer_map.get(m) or avail_layers) if l in avail_layers]

        ep_npzs = {}
        layer_mats = {}
        for j, (ep, tr) in enumerate(tqdm(flat, desc=f'Load TRs ({m})', leave=False)):
            if ep not in ep_npzs:
                f = emb_base / m / f's{int(ep[1:3])}' / f'friends_{ep}.npz'
                ep_npzs[ep] = dict(np.load(f))
            for l in layers:
                v = np.asarray(ep_npzs[ep][l][tr], dtype=np.float32)
                if l not in layer_mats:
                    layer_mats[l] = np.zeros((n_items, v.shape[-1]), dtype=np.float32)
                layer_mats[l][j] = v
        ep_npzs.clear()

        model_rdms = [(_condensed_rdm(layer_mats[l])) for l in layers]
        model_rz = [_rank_z(r) for r in model_rdms]
        n_pairs = len(model_rdms[0])

        cv_res, lw_res = {}, {}
        for roi_name in rois:
            per_subj = []
            sel_layers = []
            for s in CNEUROMOD_SUBJECTS:
                brdm = brain_rdms[roi_name][s]
                brz = brain_rz[roi_name][s]
                assembled = np.empty(n_pairs, dtype=np.float32)
                s_layers = []
                for bmask in blocks:
                    train_mask = ~bmask
                    best_l = max(
                        range(len(layers)),
                        key=lambda li: float(np.dot(model_rz[li][train_mask], brz[train_mask])),
                    )
                    assembled[bmask] = model_rdms[best_l][bmask]
                    s_layers.append(layers[best_l])
                r_cv = float(spearmanr(assembled, brdm)[0])
                per_subj.append(r_cv)
                sel_layers.append(s_layers)
            cv_res[roi_name] = {
                'r_per_subject': per_subj,
                'r_mean': float(np.mean(per_subj)),
                'r_se': float(np.std(per_subj, ddof=1) / np.sqrt(len(per_subj))),
                'selected_layers': sel_layers,
            }
            lw_res[roi_name] = {}
            for li, l in enumerate(layers):
                rs_l = [float(np.dot(model_rz[li], brain_rz[roi_name][s]) / n_pairs) for s in CNEUROMOD_SUBJECTS]
                lw_res[roi_name][l] = {
                    'r_per_subject': rs_l,
                    'r_mean': float(np.mean(rs_l)),
                    'r_se': float(np.std(rs_l, ddof=1) / np.sqrt(len(rs_l))),
                }

        out_pkl.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {'cv': cv_res, 'layerwise': lw_res, 'items': {'n_items': n_items, 'tau': tau, 'seed': seed}},
            out_pkl,
        )
        logger.info(f'Saved CNeuroMod CV-RSA for {m} -> {out_pkl}')


def run_rsa(
    model='all',
    dataset='NH2015',
    output_dir='results',
    data_dir=None,
    cneuromod_dir=None,
    emb_root=None,
    method='rdm_xval',
    roi='all',
):
    if dataset in ('cneuromod', 'friends'):
        return run_cneuromod_rsa(
            models=model,
            output_dir=str(Path(output_dir) / 'rsa_cneuromod'),
            cneuromod_dir=cneuromod_dir,
            emb_root=emb_root,
        )

    fold_file = get_fold_file()
    fmri_dir = get_data_dir(data_dir) / 'neural'
    fmri_data = load_fmri(fmri_dir, dataset)
    folds = joblib.load(fold_file)

    models = ALL_MODELS + ['topline'] if model == 'all' else [model]
    voxel_feats = np.mean(fmri_data['voxel_features'], axis=-1)
    subj_ids = fmri_data['voxel_metadata']['subj_idx'].values
    roi_metadata = fmri_data['roi_metadata'].set_index('voxel_id')
    rois = [
        roi_metadata.loc[vid]['roi_label_general'] if vid in roi_metadata.index else None
        for vid in fmri_data['voxel_metadata']['voxel_id'].values
    ]
    roi_suffix = '' if roi == 'all' else roi

    for m in models:
        out_path = Path(output_dir, m, f'RSA_{dataset}{roi_suffix}.pkl')
        if out_path.exists():
            continue
        if m != 'topline':
            activation_dir = Path(output_dir, m, 'activations', 'natural_sounds')
            activations = load_activations(activation_dir, fmri_data['stimuli_metadata'], layer_map.get(m))
            if method == 'rdm_xval':
                subjects_r, test_rdms, layer_selections = [], [], []
                for s in np.unique(subj_ids):
                    mask = (subj_ids == s) if roi == 'all' else np.logical_and(subj_ids == s, np.array(rois) == roi)
                    voxel_subset = voxel_feats[:, mask]
                    voxel_subset = voxel_subset[:, np.isnan(voxel_subset).sum(axis=0) == 0]
                    subject_r, test_rdm, layer_idxs = rsa_layer_select(voxel_subset, activations, folds=folds)
                    subjects_r.append(subject_r)
                    test_rdms.append(test_rdm)
                    layer_selections.append(layer_idxs)
            elif method == 'rdm_layerwise':
                subjects_r, test_rdms, layer_selections = [], None, None
                for k, v in activations.items():
                    for s in np.unique(subj_ids):
                        mask = (subj_ids == s) if roi == 'all' else np.logical_and(subj_ids == s, np.array(rois) == roi)
                        voxel_subset = voxel_feats[:, mask]
                        rsa_model = RSA()
                        rsa_model.fit(voxel_subset, v)
                        subjects_r.append({'subj_id': s, 'subj_r': rsa_model.r, 'layer': k})
            else:
                raise ValueError(f'Unknown RSA method: {method}')
        else:
            # Leave-one-subject-out (LOSO) inter-subject RSA noise ceiling
            voxel_metadata = fmri_data['voxel_metadata'].reset_index()
            subject_rdms, subjects_r = [], []
            for s in np.unique(subj_ids):
                idxs = voxel_metadata.loc[voxel_metadata['subj_idx'] == s, 'index']
                s_rdm = RSA().calculate_rdm(voxel_feats[:, idxs])
                if np.isnan(s_rdm).sum() == 0:
                    subject_rdms.append(s_rdm)
            subject_rdms = np.array(subject_rdms)
            for i in range(subject_rdms.shape[0]):
                mask = np.zeros(subject_rdms.shape[0], dtype=bool)
                mask[i] = True
                subjects_r.append(
                    RSA().calculate_matrix_distance(subject_rdms[~mask].mean(axis=0), subject_rdms[mask].mean(axis=0))
                )
            test_rdms, layer_selections = None, None

        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {'subject_test_rdms': test_rdms, 'subjects_r': subjects_r, 'subjects_layer_selection': layer_selections},
            out_path,
        )


if __name__ == '__main__':
    fire.Fire(run_rsa)
