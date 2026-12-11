"""Figure 8: EnCodecMAE pretraining dynamics (0-100k steps) across all 3 datasets."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

from config import get_results_bundle_dir

C_NH = '#E69F00'
C_B2 = '#0072B2'
C_CN_TOP50 = '#7B2CBF'
C_CN_NH = '#009E73'
C_DS = '#1f2937'

LAYER_INDICES = [0, 2, 4, 6, 8, 9]
LAYER_COLORS = {0: '#94D2BD', 2: '#2A9D8F', 4: '#3A86FF', 6: '#1D3557', 8: '#D62828', 9: '#F77F00'}


def _format_k(x, _):
    return '0' if x == 0 else f'{int(x // 1000)}k'


def _draw_panel_all3(ax, metric, nh_b2, cneu, ds_steps, ds_vals, title):
    steps_s = sorted(int(k) for k in cneu.keys() if k in nh_b2)
    xs = np.array(steps_s, dtype=float)
    ds_map = {int(s): v for s, v in zip(ds_steps, ds_vals)}
    s11 = sorted(s for s in ds_map if str(s) in nh_b2 and str(s) in cneu)
    g11 = [ds_map[s] for s in s11]

    if metric == 'reg':
        series = [
            ('B2021', C_B2, 's', '-',
             [nh_b2[str(s)]['reg_B2021']['mean'] for s in steps_s],
             [nh_b2[str(s)]['reg_B2021']['se'] for s in steps_s],
             [nh_b2[str(s)]['reg_B2021']['mean'] for s in s11]),
            ('NH2015', C_NH, 'o', '-',
             [nh_b2[str(s)]['reg_NH2015']['mean'] for s in steps_s],
             [nh_b2[str(s)]['reg_NH2015']['se'] for s in steps_s],
             [nh_b2[str(s)]['reg_NH2015']['mean'] for s in s11]),
            ('CNeuroMod (Top-50)', C_CN_TOP50, '^', '-',
             [cneu[str(s)]['top50']['r2_mean'] for s in steps_s],
             [cneu[str(s)]['top50']['r2_se'] for s in steps_s],
             [cneu[str(s)]['top50']['r2_mean'] for s in s11]),
            ('CNeuroMod (NH∩B2)', C_CN_NH, 'v', '-',
             [cneu[str(s)]['nh']['r2_mean'] for s in steps_s],
             [cneu[str(s)]['nh']['r2_se'] for s in steps_s],
             [cneu[str(s)]['nh']['r2_mean'] for s in s11]),
        ]
        ylabel, ylim = r'Voxelwise Regression $R^2$', (0.015, 0.45)
    else:
        series = [
            ('B2021', C_B2, 's', '-',
             [nh_b2[str(s)]['cv_rsa_B2021']['mean'] for s in steps_s],
             [nh_b2[str(s)]['cv_rsa_B2021']['se'] for s in steps_s],
             [nh_b2[str(s)]['cv_rsa_B2021']['mean'] for s in s11]),
            ('NH2015', C_NH, 'o', '-',
             [nh_b2[str(s)]['cv_rsa_NH2015']['mean'] for s in steps_s],
             [nh_b2[str(s)]['cv_rsa_NH2015']['se'] for s in steps_s],
             [nh_b2[str(s)]['cv_rsa_NH2015']['mean'] for s in s11]),
            ('CNeuroMod (Top-50)', C_CN_TOP50, '^', '-',
             [cneu[str(s)]['top50']['r_mean'] for s in steps_s],
             [cneu[str(s)]['top50']['r_se'] for s in steps_s],
             [cneu[str(s)]['top50']['r_mean'] for s in s11]),
            ('CNeuroMod (NH∩B2)', C_CN_NH, 'v', '-',
             [cneu[str(s)]['nh']['r_mean'] for s in steps_s],
             [cneu[str(s)]['nh']['r_se'] for s in steps_s],
             [cneu[str(s)]['nh']['r_mean'] for s in s11]),
        ]
        ylabel, ylim = r'Cross-Validated RSA $\rho$', (0.045, 0.56)

    handles, labels = [], []
    for name, col, mk, ls, y_all, se_all, y11 in series:
        y_arr, se_arr = np.array(y_all, float), np.array(se_all, float)
        rs, _ = spearmanr(g11, y11)
        ax.fill_between(xs, y_arr - se_arr, y_arr + se_arr, color=col, alpha=0.14, zorder=1)
        h, = ax.plot(xs, y_arr, color=col, lw=2.0, ls=ls, marker=mk, markersize=4.6,
                     markeredgecolor='white', markeredgewidth=0.5, zorder=4)
        handles.append(h)
        labels.append(rf'{name} ($r_{{\mathrm{{S}}}}={rs:+.2f}$)')

    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(True)
    ax2.spines['right'].set_color('#4b5563')
    ax2.grid(False)
    h_ds, = ax2.plot(ds_steps, ds_vals, color=C_DS, lw=1.9, ls='--', marker='D',
                     markersize=4.2, markeredgecolor='white', markeredgewidth=0.5, zorder=3)
    ax2.set_ylabel('Downstream score (z)', fontsize=10.2, color=C_DS)
    ax2.tick_params(axis='y', labelsize=9.3, colors=C_DS)
    ax2.set_ylim(-3.4, 1.15)

    handles.append(h_ds)
    labels.append('HEAREval downstream (z)')
    ax.legend(handles, labels, loc='center right', bbox_to_anchor=(0.99, 0.565 if metric == 'reg' else 0.53),
              fontsize=7.5, frameon=True, facecolor='white', framealpha=0.94,
              edgecolor='#e5e7eb', handlelength=1.6, labelspacing=0.32, borderpad=0.30)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_xlabel('Pretraining steps', fontsize=10.5)
    ax.set_title(title, loc='left', fontweight='bold', fontsize=11.3, pad=7)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(_format_k))
    ax.tick_params(labelsize=9.4)
    ax.set_xlim(-2500, 103000)
    ax.set_ylim(*ylim)


def _draw_panel_roi(ax, mat, steps, title, show_legend=False):
    xs = np.array(steps, dtype=float)
    for li in LAYER_INDICES:
        y = np.array([np.nan if v is None else float(v) for v in mat[li]])
        ys = savgol_filter(y, window_length=11, polyorder=3)
        ys[0] = y[0]
        ls = '--' if li == 9 else '-'
        lw = 2.1 if li in (6, 8, 9) else 1.7
        lbl = f'Layer {li + 1}' + (' (final)' if li == 9 else '')
        ax.plot(xs, ys, color=LAYER_COLORS[li], lw=lw, ls=ls, label=lbl, zorder=3)
    ax.set_ylabel(r'NH2015 layer-wise RSA $\rho$', fontsize=10.5)
    ax.set_xlabel('Pretraining steps', fontsize=10.5)
    ax.set_title(title, loc='left', fontweight='bold', fontsize=11.3, pad=7)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(_format_k))
    ax.tick_params(labelsize=9.4)
    ax.set_xlim(-2500, 103000)
    if show_legend:
        ax.legend(loc='lower right', ncol=2, fontsize=8.3, frameon=True,
                  facecolor='white', framealpha=0.92, edgecolor='#e5e7eb',
                  columnspacing=1.0, handlelength=1.7, borderpad=0.32)


def plot_fig8_pretraining_dynamics(results_dir=None, save_dir=None):
    """Figure 8: EnCodecMAE pretraining dynamics across NH2015, B2021, and CNeuroMod."""
    bdir = get_results_bundle_dir(results_dir)
    dyn = json.loads((bdir / 'dynamic_pretraining.json').read_text())

    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.dpi': 110, 'savefig.dpi': 220, 'font.size': 11.0,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.22, 'legend.frameon': False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    _draw_panel_all3(axes[0, 0], 'reg', dyn['nh_b2_reg_cvrsa'], dyn['cneuromod_reg'],
                     dyn['downstream_global_steps'], dyn['downstream_global_z'],
                     'A. Voxelwise Regression $R^2$ & downstream (0–100k)')
    _draw_panel_all3(axes[0, 1], 'rsa', dyn['nh_b2_reg_cvrsa'], dyn['cneuromod_rsa'],
                     dyn['downstream_global_steps'], dyn['downstream_global_z'],
                     'B. Cross-Validated RSA $\\rho$ & downstream (0–100k)')
    _draw_panel_roi(axes[1, 0], dyn['roi_layerwise_rsa']['Primary'], dyn['roi_layerwise_steps'],
                    "C. Primary auditory cortex (Heschl's gyrus / A1)", show_legend=False)
    _draw_panel_roi(axes[1, 1], dyn['roi_layerwise_rsa']['Posterior'], dyn['roi_layerwise_steps'],
                    'D. Posterior auditory cortex (planum temporale / pSTG)', show_legend=True)

    fig.subplots_adjust(left=0.068, right=0.932, bottom=0.075, top=0.94, wspace=0.36, hspace=0.34)
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'dynamics_full.{ext}', bbox_inches='tight', dpi=220)
    return fig
