"""Figures 2, 3, 6, and Annex S5: NH2015/B2021 alignment, method comparison, and components."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

from analyses import load_merged_summary
from plot_utils import make_full_barplot, plot_components

COMPONENT_SUBSET = [
    'mel256-ec-base', 'mel256-ec-base-as', 'mel256-ec-base-fma', 'mel256-ec-base-ll',
    'mel256-ec-large', 'mel256-ec-base_st-nopn', 'mel256-ec-large_st-nopn',
    'BEATs_iter3', 'BEATs_iter3_finetuned_on_AS2M_cpt1',
    'dasheng_base', 'dasheng_12B', 'dasheng_base_ft-as',
    'braindnn_resnet50_word', 'braindnn_resnet50_speaker',
    'braindnn_resnet50_audioset', 'braindnn_resnet50_word_speaker_audioset',
    'braindnn_kell2018_word', 'braindnn_kell2018_speaker',
    'braindnn_kell2018_audioset', 'braindnn_kell2018_word_speaker_audioset',
    'braindnn_ast', 'braindnn_vggish', 'braindnn_wav2vec2', 'braindnn_dcase2020',
]


def _save(fig, save_dir, stem, dpi=200):
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'{stem}.{ext}', bbox_inches='tight', dpi=dpi)


def plot_fig2_full_alignment(results_dir=None, save_dir=None):
    """Figure 2: Voxelwise Ridge R^2 and Cross-Validated RSA on NH2015 and B2021."""
    df = load_merged_summary(results_dir)
    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'xtick.labelsize': 13.5, 'ytick.labelsize': 13.5,
        'axes.labelsize': 15, 'axes.titlesize': 16.5, 'legend.fontsize': 13.5,
    })
    fig, _ = make_full_barplot(df, None, remove_names=True, figsize=(14.5, 20.5), style='lollipop')
    _save(fig, save_dir, 'full_alignment', dpi=200)
    return fig


def plot_fig3_compare_methods(results_dir=None, save_dir=None):
    """Figure 3: Regression vs CV-RSA and cross-cohort consistency (NH2015 vs B2021)."""
    df = load_merged_summary(results_dir)
    dm = df[df['model'] != 'topline'].copy()
    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'xtick.labelsize': 12, 'ytick.labelsize': 12,
        'axes.labelsize': 13, 'axes.titlesize': 14, 'legend.fontsize': 12,
    })
    fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(15, 4.3))

    for xcol, ycol, col, lbl, tx, ty in [
        ('REG_NH2015_mean', 'rsa_NH2015_mean', 'b', 'NH2015', 0.11, 0.345),
        ('REG_B2021_mean', 'rsa_B2021_mean', 'r', 'B2021', 0.22, 0.255),
    ]:
        sub = dm[[xcol, ycol]].dropna()
        xv, yv = sub[xcol].values, sub[ycol].values
        slope, intercept, r_val, _, _ = linregress(xv, yv)
        bx = np.linspace(xv.min(), xv.max(), 200)
        ax[0].scatter(xv, yv, alpha=0.75, c=col, label=lbl, edgecolors='white', lw=0.4)
        ax[0].plot(bx, bx * slope + intercept, f'{col}--')
        ax[0].text(tx, ty, f'r={r_val:.2f}', rotation=22, color=col, fontsize=11.5)
    ax[0].set_xlabel(r'$R^2$')
    ax[0].set_ylabel(r'$\rho$ (CV-RSA)')

    for idx_p, (xcol, ycol, xl, yl, tx, ty, rot) in enumerate([
        ('rsa_B2021_mean', 'rsa_NH2015_mean', r'$\rho$ — B2021', r'$\rho$ — NH2015', 0.24, 0.32, 34),
        ('REG_B2021_mean', 'REG_NH2015_mean', r'$R^2$ — B2021', r'$R^2$ — NH2015', 0.22, 0.27, 32),
    ], start=1):
        sub = dm[[xcol, ycol]].dropna()
        xv, yv = sub[xcol].values, sub[ycol].values
        slope, intercept, r_val, _, _ = linregress(xv, yv)
        bx = np.linspace(xv.min(), xv.max(), 200)
        ax[idx_p].scatter(xv, yv, alpha=0.75, c='k', edgecolors='white', lw=0.4)
        ax[idx_p].plot(bx, bx * slope + intercept, 'k--')
        ax[idx_p].text(tx, ty, f'r={r_val:.2f}', rotation=rot, fontsize=11.5)
        ax[idx_p].set_xlabel(xl)
        ax[idx_p].set_ylabel(yl)

    for a in ax:
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)
        a.grid(True, alpha=0.22)

    fig.legend(ncols=2, loc='lower center', bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    _save(fig, save_dir, 'compare_datasets_methods', dpi=220)
    return fig


def plot_fig6_components(results_dir=None, save_dir=None, full=False):
    """Figure 6 (subset, full=False) and Annex Fig. S5 (all 35 neural models, full=True)."""
    df = load_merged_summary(results_dir)
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    if full:
        fig, _ = plot_components(df, figsize=(13.5, 15.8), models=None, style='lollipop')
        _save(fig, save_dir, 'components_full', dpi=200)
    else:
        fig, _ = plot_components(df, figsize=(13.5, 11.2), models=COMPONENT_SUBSET, style='lollipop')
        _save(fig, save_dir, 'components_subset', dpi=200)
    return fig
