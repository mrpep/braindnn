"""Voxelwise (NH2015, B2021, NH2015comp) and parcelwise (CNeuroMod) Ridge regression."""
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

warnings.filterwarnings("ignore")

import fire
import joblib
import joblib.parallel
import numpy as np
from joblib import Parallel, delayed
from joblib.parallel import BatchCompletionCallBack
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config import get_cneuromod_dir, get_data_dir, get_fold_file
from cneuromod_data import CNeuroModLoader
from data import load_activations, load_fmri
from hyper import GridSearch
from learning import RidgeWithNorm, nested_xval
from ridge_grid import ridge_multi_alpha, search_hyperparameters_cv_grouped_grid
from specs import ALL_MODELS, layer_map


@contextmanager
def tqdm_joblib(tqdm_object):
    class TqdmBatchCompletionCallback(BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_callback
        tqdm_object.close()


def r2_score_fn(x, y):
    if np.std(x) == 0:
        return 0
    r = np.corrcoef(x.ravel(), y.ravel())[1, 0]
    return 0 if r < 0 else r ** 2


def compute_pearson_r_vectorized(Y_true, Y_pred):
    y_dm = Y_true - Y_true.mean(axis=0, keepdims=True)
    p_dm = Y_pred - Y_pred.mean(axis=0, keepdims=True)
    num = np.sum(y_dm * p_dm, axis=0)
    den = np.sqrt(np.sum(y_dm ** 2, axis=0)) * np.sqrt(np.sum(p_dm ** 2, axis=0)) + 1e-12
    return num / den


def _assemble_delay_data(emb_dict, fmri_dict, episodes, layer, tau, group_fn):
    X_list, Y_list, groups_list = [], [], []
    for ep in episodes:
        y = fmri_dict[ep]
        x = np.nan_to_num(emb_dict[ep][layer].astype(np.float32))
        T = min(len(x), len(y) - tau)
        if T <= 0:
            continue
        X_list.append(x[:T])
        Y_list.append(y[tau:tau + T])
        groups_list.extend([group_fn(ep)] * T)
    return np.vstack(X_list), np.vstack(Y_list), np.array(groups_list)


def _normalize(X_train, X_test):
    x_mean = X_train.mean(axis=0, keepdims=True)
    x_std = X_train.std(axis=0, keepdims=True) + 1e-8
    return (X_train - x_mean) / x_std, (X_test - x_mean) / x_std


def run_regression(
    model='all',
    dataset='NH2015',
    output_dir='results',
    data_dir=None,
    cneuromod_dir=None,
    subject='all',
    season='all',
    emb_root=None,
    save_models=False,
    n_jobs=32,
):
    if dataset in ('cneuromod', 'friends'):
        if subject == 'all' or (isinstance(subject, str) and ',' in subject):
            subjects = (
                ['sub-01', 'sub-02', 'sub-03', 'sub-05']
                if subject == 'all'
                else [s.strip() for s in subject.split(',')]
            )
            for s in subjects:
                run_regression(
                    model=model, dataset=dataset, output_dir=output_dir,
                    cneuromod_dir=cneuromod_dir, subject=s, season=season,
                    emb_root=emb_root, save_models=save_models,
                )
            return

        outdir = Path(output_dir, model)
        outdir.mkdir(parents=True, exist_ok=True)
        out_pkl = outdir / f'REG_cneuromod_{subject}.pkl'

        cn_dir = get_cneuromod_dir(cneuromod_dir)
        loader = CNeuroModLoader(data_dir=cn_dir, subject=subject)
        emb_base = Path(emb_root) if emb_root else (cn_dir / 'embeddings')

        def get_emb_file(ep):
            return emb_base / model / f's{int(ep[1:3])}' / f'friends_{ep}.npz'

        available_eps = loader.get_available_episodes()
        if str(season).lower() == 'all':
            train_eps = [ep for ep in available_eps if int(ep[1:3]) in (1, 2, 3, 4, 5) and get_emb_file(ep).exists()]
            test_eps = [ep for ep in available_eps if int(ep[1:3]) == 6 and get_emb_file(ep).exists()]
            group_fn = lambda ep: int(ep[1:3])
        else:
            s_int = int(season)
            eps = [ep for ep in available_eps if ep.startswith(f's{s_int:02d}') and get_emb_file(ep).exists()]
            train_eps = [ep for ep in eps if int(ep[4:6]) <= 18]
            test_eps = [ep for ep in eps if int(ep[4:6]) > 18]
            group_fn = lambda ep: ep[:6]

        all_eps = train_eps + test_eps
        available_layers = list(np.load(get_emb_file(all_eps[0])).keys())
        layers = [l for l in layer_map[model] if l in available_layers] if model in layer_map else available_layers

        if out_pkl.exists():
            try:
                results_by_layer = joblib.load(out_pkl)
            except Exception:
                results_by_layer = {}
        else:
            results_by_layer = {}

        remaining_layers = [l for l in layers if l not in results_by_layer]
        if not remaining_layers:
            print(f'All {len(layers)} layers already completed in {out_pkl}, skipping.')
            return

        fmri_dict = {ep: loader.load_fmri(ep) for ep in tqdm(all_eps, desc=f'Loading fMRI ({subject})', leave=False)}
        emb_dict = {ep: np.load(get_emb_file(ep)) for ep in tqdm(all_eps, desc=f'Loading embeddings ({model})', leave=False)}

        delays = [1, 2, 3, 4]
        base_alphas = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]

        layer_pbar = tqdm(layers, desc=f'[{model} | {subject}] Layers')
        for layer in layer_pbar:
            if layer in results_by_layer:
                continue
            delay_results, train_test_data = {}, {}
            for tau in tqdm(delays, desc=f'  Delays ({layer})', leave=False):
                X_train, Y_train, groups = _assemble_delay_data(emb_dict, fmri_dict, train_eps, layer, tau, group_fn)
                X_test, Y_test, _ = _assemble_delay_data(emb_dict, fmri_dict, test_eps, layer, tau, group_fn)
                X_train, X_test = _normalize(X_train, X_test)
                train_test_data[tau] = (X_train, Y_train, X_test, Y_test)

                def create_grid():
                    return GridSearch(
                        grid=[{'alpha': a} for a in base_alphas],
                        extend_edges=['alpha'],
                        edge_limits={'alpha': [1e-49, 1e50]},
                    )

                best_models, results = search_hyperparameters_cv_grouped_grid(
                    X_train, Y_train, groups,
                    metric_fn=compute_pearson_r_vectorized,
                    hyper_fn=create_grid,
                    model_cls=RidgeWithNorm,
                    n_splits=5,
                )
                delay_results[tau] = {
                    'best_alpha': [m['alpha'] for m in best_models],
                    'best_val_r': results['scores'],
                }

            n_parcels = len(delay_results[delays[0]]['best_val_r'])
            best_tau_per_parcel, best_alpha_per_parcel = [], []
            best_val_r = np.zeros(n_parcels)
            for p in range(n_parcels):
                best_tau = max(delays, key=lambda t: delay_results[t]['best_val_r'][p])
                best_tau_per_parcel.append(best_tau)
                best_alpha_per_parcel.append(delay_results[best_tau]['best_alpha'][p])
                best_val_r[p] = delay_results[best_tau]['best_val_r'][p]

            test_r = np.zeros(n_parcels)
            models_by_tau = {}
            for tau in set(best_tau_per_parcel):
                X_tr, Y_tr, X_te, Y_te = train_test_data[tau]
                parcels_tau = [p for p in range(n_parcels) if best_tau_per_parcel[p] == tau]
                unique_alphas = set(best_alpha_per_parcel[p] for p in parcels_tau)
                solutions = ridge_multi_alpha(X_tr, Y_tr, sorted(unique_alphas))
                pred_cache = {a: solutions[float(a)].predict(X_te) for a in unique_alphas}
                if save_models:
                    models_by_tau[tau] = {
                        a: {
                            'coef': solutions[float(a)].coef.T,
                            'intercept': np.zeros(n_parcels),
                            'mean_x': solutions[float(a)].mean_x,
                            'mean_y': solutions[float(a)].mean_y,
                        }
                        for a in unique_alphas
                    }
                for p in parcels_tau:
                    r_val = np.corrcoef(Y_te[:, p], pred_cache[best_alpha_per_parcel[p]][:, p])[0, 1]
                    test_r[p] = 0.0 if np.isnan(r_val) else r_val

            results_by_layer[layer] = {
                'best_tau': best_tau_per_parcel,
                'best_alphas': best_alpha_per_parcel,
                'val_r': best_val_r,
                'test_r': test_r,
                'mean_val_r': float(np.mean(best_val_r)),
                'mean_test_r': float(np.mean(test_r)),
                'models': models_by_tau,
            }
            layer_pbar.set_postfix(val_r=f'{best_val_r.mean():.3f}', test_r=f'{test_r.mean():.3f}')
            joblib.dump(results_by_layer, out_pkl)

        joblib.dump(results_by_layer, out_pkl)
        print(f'Saved CNeuroMod results to {out_pkl}')
        return

    # NH2015 / B2021 / NH2015comp single-voxel nested-CV Ridge regression
    models = ALL_MODELS + ['topline'] if model == 'all' else [model]
    num_jobs = 1 if dataset == 'NH2015comp' else n_jobs
    fmri_dir = get_data_dir(data_dir) / 'neural'
    fmri_data = load_fmri(fmri_dir, dataset)
    folds = joblib.load(get_fold_file())

    for m in models:
        out_path = Path(output_dir, m, f'REG_{dataset}.pkl')
        if out_path.exists():
            continue
        activation_dir = Path(output_dir, m, 'activations', 'natural_sounds')
        activations = load_activations(activation_dir, fmri_data['stimuli_metadata'], layer_map.get(m))

        def create_grid():
            return GridSearch(
                grid=[
                    {'alpha': alpha_i, 'layer': layer_i}
                    for alpha_i in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
                    for layer_i in activations.keys()
                ],
                extend_edges=['alpha'],
                edge_limits={'alpha': [1e-49, 1e50]},
            )

        def regress_voxel(i):
            warnings.filterwarnings("ignore")
            y = fmri_data['voxel_features'][:, i].mean(axis=-1) if fmri_data['voxel_features'].ndim == 3 else fmri_data['voxel_features'][:, i]
            if np.any(np.isnan(y)):
                return None
            result_i = nested_xval(activations, y, folds, create_grid, RidgeWithNorm, [r2_score_fn])
            result_i['voxel_id'] = i
            return result_i

        num_voxels = fmri_data['voxel_features'].shape[1]
        with tqdm_joblib(tqdm(desc=f'Training {m} ({dataset})', total=num_voxels)):
            results = Parallel(n_jobs=num_jobs)(delayed(regress_voxel)(i) for i in range(num_voxels))
        voxel_results = [r for r in results if r is not None]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(voxel_results, out_path)


if __name__ == '__main__':
    fire.Fire(run_regression)
