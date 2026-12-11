"""Annex Figures S1 (category-stratified), S2 (parameter scaling), S3 (spatial specificity), S4 (context sweep)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from scipy.stats import linregress, spearmanr

from analyses import load_merged_summary
from config import get_results_bundle_dir
from specs import assign_color, m_to_label, model_family


def _save(fig, save_dir, stem, dpi=220):
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'{stem}.{ext}', bbox_inches='tight', dpi=dpi)


# ---------------------------------------------------------------------------
# Annex A (Fig. S1): Stimulus-category stratified alignment
# ---------------------------------------------------------------------------
def plot_fig_s1_category_stratified(results_dir=None, save_dir=None):
    """Annex Fig. S1: Controlled pretraining-data ablation across stimulus domains (NH2015)."""
    bdir = get_results_bundle_dir(results_dir)
    res = pd.read_csv(bdir / 'category_stratified_summary.csv')
    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.22, 'legend.frameon': False,
    })

    plot_models = [
        ('mel256-ec-base', 'ECMAE (B)'),
        ('mel256-ec-base-as', 'ECMAE (AS)'),
        ('mel256-ec-base-ll', 'ECMAE (LL)'),
        ('mel256-ec-base-fma', 'ECMAE (FMA)'),
        ('BEATs_iter3', 'BEATs (It 3)'),
        ('dasheng_base', 'Dasheng (B)'),
        ('braindnn_wav2vec2', 'Wav2Vec 2.0'),
        ('braindnn_s2t', 'S2T'),
        ('braindnn_resnet50_word_speaker_audioset', 'CRN50 (MT)'),
        ('braindnn_spectemp_filters', 'SpectroTemporal'),
    ]
    doms_plot = [
        ('Speech+Voc (n=30)', 'Speech & Vocal (n=30)', '#D55E00'),
        ('Music (n=35)', 'Music & Song (n=35)', '#0072B2'),
        ('Environmental (n=100)', 'Environmental (n=100)', '#009E73'),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.255, top=0.90, wspace=0.18)
    x = np.arange(len(plot_models))
    width = 0.255

    for ax, kind, title, ylab, ylim_hi in [
        (axes[0], 'reg', 'A. Regression $R^2$', 'Held-out $R^2$', 0.34),
        (axes[1], 'rsa', 'B. RSA $\\rho$', 'Within-domain RSA $\\rho$', 0.86),
    ]:
        sub = res[res['dataset'] == 'NH2015'].set_index('model')
        ax.axvspan(-0.48, 3.48, color='#eef2ff', alpha=0.75, zorder=0)
        ax.axvline(3.5, color='#94a3b8', lw=1.0, ls='--', zorder=1)
        ax.text(1.5, 0.96, 'Controlled ECMAE ablation',
                transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=10.2, color='#3730a3', fontweight='bold')
        for di, (dkey, dlab, dcol) in enumerate(doms_plot):
            vals = [sub.loc[m, f'{kind}_{dkey}'] for m, _ in plot_models]
            errs = [sub.loc[m, f'{kind}_se_{dkey}'] for m, _ in plot_models]
            ax.bar(x + (di - 1) * width, vals, width=width * 0.92, yerr=errs,
                   color=dcol, alpha=0.88, edgecolor='white', lw=0.5,
                   error_kw=dict(lw=1.0, capsize=2.2, ecolor='#374151'),
                   label=dlab if kind == 'reg' else None, zorder=3)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=13.5, pad=8)
        ax.set_ylabel(ylab, fontsize=12.5)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in plot_models], fontsize=11.0, rotation=32, ha='right')
        ax.tick_params(axis='y', labelsize=11.0)
        ax.set_ylim(0, ylim_hi)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=11.5,
               frameon=False, bbox_to_anchor=(0.5, 0.005), columnspacing=1.8)
    _save(fig, save_dir, 'fig_category_stratified')
    return fig


# ---------------------------------------------------------------------------
# Annex B (Fig. S2): Model parameter count scaling
# ---------------------------------------------------------------------------
def plot_fig_s2_param_scaling(results_dir=None, save_dir=None):
    """Annex Fig. S2: Brain alignment vs. model parameter count across all 3 datasets."""
    bdir = get_results_bundle_dir(results_dir)
    df = load_merged_summary(bdir)
    df = df[df['params_m'].notna()].copy()
    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.dpi': 110, 'savefig.dpi': 220, 'font.size': 11.2,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.22, 'legend.frameon': False,
    })

    ladders = [
        ('EnCodecMAE (S→B→L)', ['mel256-ec-small', 'mel256-ec-base', 'mel256-ec-large'], assign_color('mel256-ec-base', False)),
        ('Dasheng (B→XL→XXL)', ['dasheng_base', 'dasheng_06B', 'dasheng_12B'], assign_color('dasheng_base', False)),
    ]
    pos_path = bdir / 'label_positions' / 'fig_param_scaling_label_positions.json'
    pos_cfg = json.loads(pos_path.read_text()) if pos_path.exists() else {}
    p_pos = pos_cfg.get('panels', {})
    conn_style = (pos_cfg.get('style') or {}).get('connector', 'arrow')

    def _panel(ax, ycol, title, ylabel, show_xlabel, ylim, show_ytick, pid):
        sub = df[df[ycol].notna()].copy()
        x = sub['params_m'].to_numpy(dtype=float)
        y = sub[ycol].to_numpy(dtype=float)
        logx = np.log10(x)
        models = sub['model'].to_numpy()
        colors = [assign_color(m, segment_cochdnn=False) for m in models]

        slope, intercept, r_val, _, _ = linregress(logx, y)
        ge40 = x >= 40.0
        r_ge40 = linregress(logx[ge40], y[ge40]).rvalue if ge40.sum() >= 3 else np.nan

        xg = np.logspace(np.log10(1.5), np.log10(1500), 120)
        ax.plot(xg, slope * np.log10(xg) + intercept, color='#4b5563', lw=1.4, ls='--', alpha=0.75, zorder=2)
        ax.axvline(40.0, color='#94a3b8', lw=1.0, ls=':', alpha=0.85, zorder=1)

        by_m = {m: (xi, yi) for m, xi, yi in zip(models, x, y)}
        for _, seq, lcol in ladders:
            pts = [by_m[m] for m in seq if m in by_m]
            if len(pts) >= 2:
                px, py = zip(*pts)
                ax.plot(px, py, color=lcol, lw=2.1, alpha=0.88, zorder=3)

        ax.scatter(x, y, s=48, c=colors, alpha=0.92, edgecolors='white', linewidths=0.55, zorder=4)

        data_pos = p_pos.get(pid)
        if data_pos:
            ap = (dict(arrowstyle='-|>,head_length=0.36,head_width=0.19',
                       color='#475569', lw=0.85, shrinkA=0.0, shrinkB=3.1, mutation_scale=7.2)
                  if conn_style == 'arrow' else
                  dict(arrowstyle='-', color='#475569', lw=0.85, shrinkA=0.0, shrinkB=3.1))
            for m, spec in data_pos.items():
                if not spec.get('show', True) or m not in by_m:
                    continue
                xi, yi = by_m[m]
                ax.annotate(m_to_label.get(m, m), xy=(xi, yi), xytext=(float(spec['x']), float(spec['y'])),
                            textcoords='data', ha='center', va='center', fontsize=8.0,
                            color='#1e293b', zorder=5,
                            bbox=dict(boxstyle='square,pad=0.04', fc='none', ec='none'), arrowprops=ap)

        ax.set_xscale('log')
        ax.set_xlim(1.3, 1900)
        ax.set_xticks([2, 10, 40, 100, 300, 1200])
        ax.set_xticklabels(['2M', '10M', '40M', '100M', '300M', '1.2B'], fontsize=10.0)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=12.4, pad=18)
        ax.text(0.0, 1.015, rf'$r_{{\log}} = {r_val:.2f}$ ($r_{{\geq 40\mathrm{{M}}}} = {r_ge40:+.2f}$)',
                transform=ax.transAxes, ha='left', va='bottom', fontsize=9.8, color='#374151')
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=12.0)
        if show_xlabel:
            ax.set_xlabel('Model parameters (log scale)', fontsize=11.4)
        if not show_ytick:
            ax.tick_params(axis='y', labelleft=False)

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.2), sharex=True)
    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.16, top=0.90, wspace=0.14, hspace=0.33)
    _panel(axes[0, 0], 'REG_NH2015_mean', 'A. Regression — NH2015', 'Regression $R^2$', False, (0.05, 0.52), True, 'A')
    _panel(axes[0, 1], 'REG_B2021_mean', 'B. Regression — B2021', None, False, (0.05, 0.52), False, 'B')
    _panel(axes[0, 2], 'CN_REG_nh', 'C. Regression — CNeuroMod', None, False, (0.02, 0.118), True, 'C')
    _panel(axes[1, 0], 'rsa_NH2015_mean', 'D. RSA — NH2015', r'RSA $\rho$', True, (0.17, 0.57), True, 'D')
    _panel(axes[1, 1], 'rsa_B2021_mean', 'E. RSA — B2021', None, True, (0.17, 0.57), False, 'E')
    _panel(axes[1, 2], 'CN_RSA_nh', 'F. RSA — CNeuroMod', None, True, (0.01, 0.17), True, 'F')
    for row in range(2):
        pos = axes[row, 2].get_position()
        axes[row, 2].set_position([pos.x0 + 0.045, pos.y0, pos.width - 0.02, pos.height])

    handles = [
        Line2D([0], [0], marker='o', ls='', markersize=8, markerfacecolor=assign_color(rep, False),
               markeredgecolor='white', markeredgewidth=0.6, label=lbl)
        for lbl, rep in [('EnCodecMAE', 'mel256-ec-base'), ('BEATs', 'BEATs_iter3'),
                         ('Dasheng', 'dasheng_base'), ('Others', 'braindnn_ast')]
    ] + [
        Line2D([0], [0], color=assign_color('mel256-ec-base', False), lw=2.2, label='ECMAE S→B→L'),
        Line2D([0], [0], color=assign_color('dasheng_base', False), lw=2.2, label='Dasheng B→XL→XXL'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=6, fontsize=10.2,
               frameon=False, bbox_to_anchor=(0.5, 0.005), columnspacing=1.1, handletextpad=0.4)
    _save(fig, save_dir, 'fig_param_scaling')
    return fig


# ---------------------------------------------------------------------------
# Annex D (Fig. S3): Spatial agreement & hierarchical clustering
# ---------------------------------------------------------------------------
def plot_fig_s3_spatial_specificity(results_dir=None, save_dir=None):
    """Annex Fig. S3: 36x36 pairwise spatial Spearman agreement + Ward/average cosine dendrogram."""
    bdir = get_results_bundle_dir(results_dir)
    df = load_merged_summary(bdir)
    df = df[df['model'] != 'topline'].copy()
    cn_npz = np.load(bdir / 'cneuromod_parcel_r.npz', allow_pickle=True)
    cov = json.loads((bdir / 'nh2015_b2021_parcel_coverage.json').read_text())
    nh_roi = np.asarray(cov['intersection'], dtype=np.int64)

    fam_order = ['EnCodecMAE', 'BEATs', 'Dasheng', 'CNN9 (Kell2018)', 'ResNet50', 'Others']
    cn_models = list(cn_npz['models'])
    cn_map = {m: np.mean(np.maximum(0.0, cn_npz['test_r'][i]) ** 2, axis=0) for i, m in enumerate(cn_models)}
    df = df[df['model'].isin(cn_map)].copy()
    df['fam_rank'] = df['model'].map(lambda m: 99 if m == 'braindnn_spectemp_filters' else fam_order.index(model_family(m)))
    df = df.sort_values(['fam_rank', 'REG_NH2015_mean'], ascending=[True, False]).reset_index(drop=True)

    models = df['model'].tolist()
    fams = ['SpectroTemporal' if m == 'braindnn_spectemp_filters' else model_family(m) for m in models]
    nh_cols = [c for c in df.columns if c.startswith('REG_NH2015_') and c.split('_')[-1].isdigit()]
    nh_mat = df[nh_cols].to_numpy(dtype=np.float64)
    cn_mat = np.vstack([cn_map[m] for m in models])
    cn_roi_mat = cn_mat[:, nh_roi]

    C_nh, _ = spearmanr(nh_mat, axis=1)
    C_cn_roi, _ = spearmanr(cn_roi_mat, axis=1)
    tri = np.triu_indices(len(models), k=1)

    mu = cn_mat.mean(axis=1, keepdims=True)
    sd = np.maximum(cn_mat.std(axis=1, keepdims=True), 1e-12)
    Z_cn = (cn_mat - mu) / sd
    Z_norm = Z_cn / np.maximum(np.linalg.norm(Z_cn, axis=1, keepdims=True), 1e-12)
    D_cos = np.clip(1.0 - Z_norm @ Z_norm.T, 0.0, 2.0)
    np.fill_diagonal(D_cos, 0.0)
    Z_link = linkage(squareform(D_cos, checks=False), method='average')

    cols_m = [assign_color(m, segment_cochdnn=True) for m in models]
    clean_lbls = ['SpectroTemporal' if m == 'braindnn_spectemp_filters' else m_to_label.get(m, m) for m in models]

    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    fig = plt.figure(figsize=(15.4, 7.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.34, left=0.11, right=0.98, top=0.92, bottom=0.22)

    axA = fig.add_subplot(gs[0, 0])
    comb = np.tril(C_nh, k=-1) + np.triu(C_cn_roi, k=1) + np.eye(len(models))
    im = axA.imshow(comb, vmin=0.55, vmax=1.0, cmap='viridis', aspect='equal', interpolation='nearest')
    for k in range(1, len(fams)):
        if fams[k] != fams[k - 1]:
            axA.axhline(k - 0.5, color='white', lw=1.0, alpha=0.85)
            axA.axvline(k - 0.5, color='white', lw=1.0, alpha=0.85)
    axA.plot([-0.5, len(models) - 0.5], [-0.5, len(models) - 0.5], color='white', lw=1.1, ls='--')
    ticks_all = np.arange(len(models))
    axA.set_xticks(ticks_all)
    axA.set_xticklabels(clean_lbls, fontsize=6.7, rotation=90, ha='center', va='top')
    axA.set_yticks(ticks_all)
    axA.set_yticklabels(clean_lbls, fontsize=6.7, va='center')
    for tick, c in zip(axA.get_xmajorticklabels(), cols_m):
        tick.set_color(c); tick.set_fontweight('semibold')
    for tick, c in zip(axA.get_ymajorticklabels(), cols_m):
        tick.set_color(c); tick.set_fontweight('semibold')
    axA.tick_params(length=2, width=0.5, pad=2)
    axA.set_title(r'A. Spatial agreement across 36 models (Spearman $r_{\mathrm{S}}$)',
                  loc='left', fontweight='bold', fontsize=11.8, pad=8)
    axA.text(0.025, 0.03, f'Lower: NH2015 voxels\n(median $r_{{\\mathrm{{S}}}}={np.median(C_nh[tri]):.3f}$)',
             transform=axA.transAxes, fontsize=8.4, color='white', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.22', fc='#111827', alpha=0.72, ec='none'))
    axA.text(0.975, 0.97, f'Upper: CNeuroMod ROI\n(median $r_{{\\mathrm{{S}}}}={np.median(C_cn_roi[tri]):.3f}$)',
             transform=axA.transAxes, ha='right', va='top', fontsize=8.4, color='white', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.22', fc='#111827', alpha=0.72, ec='none'))
    cbar = fig.colorbar(im, ax=axA, fraction=0.042, pad=0.025)
    cbar.set_label(r'Spatial Spearman $r_{\mathrm{S}}$', fontsize=10.0)
    cbar.ax.tick_params(labelsize=9.0)

    axB = fig.add_subplot(gs[0, 1])
    dendrogram(Z_link, labels=clean_lbls, orientation='right', ax=axB,
               color_threshold=0.0, above_threshold_color='#475569', leaf_font_size=7.6)
    lbl_to_col = {clean_lbls[i]: cols_m[i] for i in range(len(models))}
    for tick in axB.get_ymajorticklabels():
        if tick.get_text() in lbl_to_col:
            tick.set_color(lbl_to_col[tick.get_text()])
            tick.set_fontweight('semibold')
    for sp in ('top', 'right', 'left'):
        axB.spines[sp].set_visible(False)
    axB.tick_params(axis='y', length=0, pad=3)
    axB.grid(axis='x', alpha=0.25)
    axB.set_xlabel('Cosine distance (z-scored 1,000-parcel $R^2$ profile)', fontsize=10.2)
    axB.set_title('B. Hierarchical clustering of spatial fingerprints', loc='left', fontweight='bold', fontsize=11.5, pad=8)

    fam_handles = [
        Line2D([0], [0], marker='o', ls='', markersize=7.5,
               markerfacecolor=assign_color(m_ex, True), markeredgecolor='white', markeredgewidth=0.6, label=lbl)
        for lbl, m_ex in [
            ('EnCodecMAE', 'mel256-ec-base'), ('BEATs', 'BEATs_iter3'), ('Dasheng', 'dasheng_base'),
            ('CochCNN9', 'braindnn_kell2018_audioset'), ('CochResNet50', 'braindnn_resnet50_audioset'),
            ('Others', 'braindnn_ast'), ('SpectroTemporal', 'braindnn_spectemp_filters'),
        ]
    ]
    fig.legend(handles=fam_handles, loc='lower center', ncol=7, fontsize=9.4,
               frameon=False, bbox_to_anchor=(0.5, 0.015), columnspacing=1.1, handletextpad=0.35)
    _save(fig, save_dir, 'fig_spatial_specificity')
    return fig


# ---------------------------------------------------------------------------
# Annex E (Fig. S4): Context window sweep on CNeuroMod
# ---------------------------------------------------------------------------
def plot_fig_s4_context_sweep(results_dir=None, save_dir=None):
    """Annex Fig. S4: Causal context-window sweep (1.49s-10s) on CNeuroMod."""
    bdir = get_results_bundle_dir(results_dir)
    ctx_ps = json.loads((bdir / 'context_sweep_per_subject.json').read_text())
    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.22, 'legend.frameon': False,
    })

    SWEEP_MODELS = [
        ('BEATs_iter3', 'BEATs (It 3)', '-', 'o'),
        ('dasheng_06B', 'Dasheng (XL)', '--', 's'),
    ]
    ECMAE_REF = 'mel256-ec-base_st-nopn'
    ROIS = [
        ('nh', 'NH2015 ∩ B2021'),
        ('top50', 'Top-50 predictable'),
        ('full', 'Full brain'),
    ]

    def _gather(kind, roi_key):
        out = {}
        for base, _, _, _ in SWEEP_MODELS:
            pts = []
            for var, rec in ctx_ps[kind].items():
                if var == base or var.startswith(base + '_ctx'):
                    vals = rec['per_roi'].get(roi_key)
                    if vals:
                        pts.append((float(rec['window']), vals))
            out[base] = sorted(pts, key=lambda t: t[0])
        ec = ctx_ps[kind][ECMAE_REF]['per_roi'].get(roi_key, [])
        return out, ec

    def _panel(ax, sweep_data, ec_vals, title, ylabel, show_xlabel, ecmae_va):
        ec_col = assign_color(ECMAE_REF, segment_cochdnn=False)
        ec_mean = float(np.mean(ec_vals)) if ec_vals else np.nan
        if np.isfinite(ec_mean):
            ax.axhline(ec_mean, color=ec_col, lw=1.9, ls=':', zorder=3)
            for sv in ec_vals:
                ax.axhline(sv, color=ec_col, lw=0.75, ls=':', alpha=0.22, zorder=1)
        for model, label, ls, mk in SWEEP_MODELS:
            col = assign_color(model, segment_cochdnn=False)
            pts = sweep_data[model]
            xs = np.array([w for w, _ in pts])
            S = np.array([sv for _, sv in pts])
            for si in range(S.shape[1]):
                ax.plot(xs, S[:, si], color=col, lw=1.0, ls=ls, alpha=0.24, zorder=2)
            ax.plot(xs, S.mean(axis=1), color=col, lw=2.6, ls=ls, zorder=4,
                    marker=mk, markersize=6.8, markeredgecolor='white', markeredgewidth=0.7, label=label)
        if np.isfinite(ec_mean):
            dy = 3 if ecmae_va == 'bottom' else -4
            ax.annotate(f'ECMAE (It 2): {ec_mean:.3f}', xy=(0.985, ec_mean), xycoords=('axes fraction', 'data'),
                        xytext=(0, dy), textcoords='offset points', ha='right', va=ecmae_va,
                        fontsize=10.2, color=ec_col, bbox=dict(fc='white', ec='none', alpha=0.82, pad=1.0), zorder=5)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=13.2, pad=7)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=12.5)
        if show_xlabel:
            ax.set_xlabel('Context window (s)', fontsize=12.2)
        ax.set_xticks([1.49, 4, 6, 8, 10])
        ax.set_xticklabels(['1.49', '4', '6', '8', '10'], fontsize=11.5)
        ax.tick_params(axis='y', labelsize=11.2)
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5))
        ax.set_xlim(1.0, 10.55)
        ax.margins(y=0.11)

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 5.7), sharex=True)
    for ci, (rkey, rtitle) in enumerate(ROIS):
        sr, ecr = _gather('reg', rkey)
        _panel(axes[0, ci], sr, ecr, f'{["A","B","C"][ci]}. Regression — {rtitle}',
               'Regression $R^2$' if ci == 0 else None, False, 'bottom')
        ss, ecs = _gather('rsa', rkey)
        _panel(axes[1, ci], ss, ecs, f'{["D","E","F"][ci]}. RSA — {rtitle}',
               r'RSA $\rho$' if ci == 0 else None, True, 'top')

    handles = [
        Line2D([0], [0], color=assign_color(m, False), ls=ls, lw=2.6, marker=mk, markersize=7, label=l)
        for m, l, ls, mk in SWEEP_MODELS
    ] + [
        Line2D([0], [0], color=assign_color(ECMAE_REF, False), ls=':', lw=2.0, label='ECMAE (It 2) — 4 s training'),
        Line2D([0], [0], color='0.45', lw=1.1, alpha=0.45, label='Individual subjects (n=4)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=11.5,
               frameon=False, bbox_to_anchor=(0.5, -0.025), columnspacing=1.3, handletextpad=0.5)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.155, top=0.935, wspace=0.29, hspace=0.28)
    _save(fig, save_dir, 'fig_context_r2')
    return fig
