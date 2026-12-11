"""Revision & robustness analyses operating directly on the summary results bundle.

Includes:
- Exact One-Model-Per-Family (OMPF) subsampling across all 2,560 family combinations
  (Table 1 & Annex G / Fig. S6)
- Parameter-count scaling statistics (Annex B / Fig. S2)
- Spatial consistency, peak-vs-median specificity, Primary vs. Lateral localization,
  and Ward hierarchical clustering (Annex D / Fig. S3)
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr, t as t_dist

from config import get_results_bundle_dir
from specs import MODEL_PARAMS_M, SUBSAMPLE_FAMILIES, model_family

TASK_COLUMNS = [
    ('NSynth', 'DOWNSTREAM_nsynth_pitch-v2.2.3-50h'),
    ('GC', 'DOWNSTREAM_tfds_gtzan-1.0.0-full'),
    ('SC', 'DOWNSTREAM_speech_commands-v0.0.2-full'),
    ('ER', 'DOWNSTREAM_tfds_crema_d-1.0.0-full'),
    ('FSD', 'DOWNSTREAM_fsd50k-v1.0-full'),
    ('ESC', 'DOWNSTREAM_esc50-v2.0.0-full'),
    ('Overall', 'DOWNSTREAM_global'),
]


def load_merged_summary(results_dir=None) -> pd.DataFrame:
    """Load and merge NH2015, B2021, and CNeuroMod (matched ROI & Top-50) metrics."""
    bdir = get_results_bundle_dir(results_dir)
    csv_gz = bdir / 'results_summarized.csv.gz'
    csv_plain = bdir / 'results_summarized.csv'
    df = pd.read_csv(csv_gz if csv_gz.exists() else csv_plain)
    df = df[df['model'] != 'mel256-ec-base-dynamic'].copy()

    cn_npz = np.load(bdir / 'cneuromod_parcel_r.npz', allow_pickle=True)
    cov = json.loads((bdir / 'nh2015_b2021_parcel_coverage.json').read_text())
    nh_idx = np.asarray(cov['intersection'], dtype=np.int64)
    top50_idx = np.asarray(cn_npz['top50_indices'], dtype=np.int64)
    cn_models = list(cn_npz['models'])
    test_r = cn_npz['test_r']  # (M, S, 1000)

    r2_nh, r2_top50, r2_full = {}, {}, {}
    for mi, m in enumerate(cn_models):
        r2_s = np.maximum(0.0, test_r[mi]) ** 2
        r2_nh[m] = float(np.mean(np.median(r2_s[:, nh_idx], axis=1)))
        r2_top50[m] = float(np.mean(np.median(r2_s[:, top50_idx], axis=1)))
        r2_full[m] = float(np.mean(np.median(r2_s, axis=1)))

    rsa_cn = pd.read_csv(bdir / 'cneuromod_rsa_summary.csv')
    rsa_nh = dict(zip(rsa_cn[rsa_cn['roi'] == 'nh2015_coverage']['model'],
                      rsa_cn[rsa_cn['roi'] == 'nh2015_coverage']['r_mean']))
    rsa_top50 = dict(zip(rsa_cn[rsa_cn['roi'] == 'top50_predictable']['model'],
                         rsa_cn[rsa_cn['roi'] == 'top50_predictable']['r_mean']))
    rsa_full = dict(zip(rsa_cn[rsa_cn['roi'] == 'full_brain']['model'],
                        rsa_cn[rsa_cn['roi'] == 'full_brain']['r_mean']))

    df['CN_REG_nh'] = df['model'].map(r2_nh)
    df['CN_REG_top50'] = df['model'].map(r2_top50)
    df['CN_REG_full'] = df['model'].map(r2_full)
    df['CN_RSA_nh'] = df['model'].map(rsa_nh)
    df['CN_RSA_top50'] = df['model'].map(rsa_top50)
    df['CN_RSA_full'] = df['model'].map(rsa_full)
    df['params_m'] = df['model'].map(MODEL_PARAMS_M)
    df['family'] = df['model'].map(model_family)
    return df


def exact_ompf_distribution(df: pd.DataFrame, xcol: str, ycol: str) -> dict:
    """Enumerate all K=2,560 exact one-model-per-family combinations."""
    sub = df[df['model'] != 'topline'].copy()
    sub = sub[np.isfinite(sub[xcol]) & np.isfinite(sub[ycol])].copy()
    sub['family'] = sub['model'].map(model_family)

    x_all = sub[xcol].to_numpy(dtype=float)
    y_all = sub[ycol].to_numpy(dtype=float)
    obs_r, obs_p = pearsonr(x_all, y_all)
    obs_rs, obs_rsp = spearmanr(x_all, y_all)

    fixed = sub[~sub['family'].isin(SUBSAMPLE_FAMILIES)]
    pools = [
        sub[sub['family'] == f][['model', xcol, ycol]].to_records(index=False)
        for f in SUBSAMPLE_FAMILIES if len(sub[sub['family'] == f])
    ]
    fx = fixed[xcol].to_numpy(dtype=float)
    fy = fixed[ycol].to_numpy(dtype=float)
    n_fixed = len(fx)
    n_per = n_fixed + len(pools)

    combos = list(itertools.product(*pools))
    K = len(combos)
    X = np.empty((K, n_per), dtype=np.float64)
    Y = np.empty((K, n_per), dtype=np.float64)
    X[:, :n_fixed] = fx
    Y[:, :n_fixed] = fy
    for ci, comb in enumerate(combos):
        for fi, rec in enumerate(comb):
            X[ci, n_fixed + fi] = rec[1]
            Y[ci, n_fixed + fi] = rec[2]

    Xm = X - X.mean(axis=1, keepdims=True)
    Ym = Y - Y.mean(axis=1, keepdims=True)
    den = np.sqrt((Xm ** 2).sum(axis=1) * (Ym ** 2).sum(axis=1))
    rs = np.where(den > 0, (Xm * Ym).sum(axis=1) / den, np.nan)
    df_t = n_per - 2
    t_stat = rs * np.sqrt(df_t / np.maximum(1.0 - rs ** 2, 1e-15))
    ps = 2.0 * t_dist.sf(np.abs(t_stat), df_t)

    Xr = np.apply_along_axis(rankdata, 1, X)
    Yr = np.apply_along_axis(rankdata, 1, Y)
    Xrm = Xr - Xr.mean(axis=1, keepdims=True)
    Yrm = Yr - Yr.mean(axis=1, keepdims=True)
    den_r = np.sqrt((Xrm ** 2).sum(axis=1) * (Yrm ** 2).sum(axis=1))
    rhos = np.where(den_r > 0, (Xrm * Yrm).sum(axis=1) / den_r, np.nan)

    return {
        'n_full': len(x_all),
        'n_per_draw': n_per,
        'K': K,
        'obs_r': float(obs_r),
        'obs_p': float(obs_p),
        'obs_r_s': float(obs_rs),
        'obs_r_s_p': float(obs_rsp),
        'r_mean': float(np.mean(rs)),
        'r_sd': float(np.std(rs, ddof=1)),
        'r_median': float(np.median(rs)),
        'r_q05': float(np.percentile(rs, 5)),
        'r_q95': float(np.percentile(rs, 95)),
        'r_min': float(np.min(rs)),
        'r_max': float(np.max(rs)),
        'p_median': float(np.median(ps)),
        'pct_sig_05': float(100.0 * np.mean(ps < 0.05)),
        'pct_sig_01': float(100.0 * np.mean(ps < 0.01)),
        'rs_array': rs,
        'ps_array': ps,
        'rhos_array': rhos,
    }


def compute_table1_per_task(results_dir=None) -> pd.DataFrame:
    """Compute Table 1: All (n=36) and OMPF (median across 2,560 draws) per-task Pearson r & p."""
    df = load_merged_summary(results_dir)
    targets = [
        ('Regression', 'NH2015', 'REG_NH2015_mean'),
        ('Regression', 'B2021', 'REG_B2021_mean'),
        ('Regression', 'CNeuroMod', 'CN_REG_nh'),
        ('RSA', 'NH2015', 'rsa_NH2015_mean'),
        ('RSA', 'B2021', 'rsa_B2021_mean'),
        ('RSA', 'CNeuroMod', 'CN_RSA_nh'),
    ]
    for ci in range(1, 7):
        col = f'REG_NH2015comp_{ci - 1}'
        if col in df.columns:
            targets.append(('Component', f'Comp. {ci}', col))

    rows = []
    for method, ds_label, ycol in targets:
        row_all = {'Method': method, 'Dataset': ds_label, 'Subset': 'All'}
        row_ompf = {'Method': method, 'Dataset': ds_label, 'Subset': 'OMPF'}
        for tname, xcol in TASK_COLUMNS:
            st = exact_ompf_distribution(df, xcol, ycol)
            row_all[f'{tname}_r'] = st['obs_r']
            row_all[f'{tname}_p'] = st['obs_p']
            row_ompf[f'{tname}_r'] = st['r_median']
            row_ompf[f'{tname}_p'] = st['p_median']
        rows.extend([row_all, row_ompf])
    return pd.DataFrame(rows)


def compute_ompf_summary(results_dir=None) -> pd.DataFrame:
    """Summary table of exact OMPF robustness distributions for Annex G."""
    df = load_merged_summary(results_dir)
    specs = [
        ('NH2015 Regression', 'REG_NH2015_mean'),
        ('B2021 Regression', 'REG_B2021_mean'),
        ('CNeuroMod Regression (NH∩B2)', 'CN_REG_nh'),
        ('NH2015 CV-RSA', 'rsa_NH2015_mean'),
        ('B2021 CV-RSA', 'rsa_B2021_mean'),
        ('CNeuroMod CV-RSA (NH∩B2)', 'CN_RSA_nh'),
    ]
    rows = []
    for label, ycol in specs:
        st = exact_ompf_distribution(df, 'DOWNSTREAM_global', ycol)
        rows.append({k: v for k, v in st.items() if not k.endswith('_array')} | {'Metric': label})
    return pd.DataFrame(rows)
