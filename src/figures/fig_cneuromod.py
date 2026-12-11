"""Figure 5: CNeuroMod (Friends) Regression, CV-RSA, and NH2015 Cross-Dataset Consistency."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from analyses import load_merged_summary
from config import get_results_bundle_dir
from specs import assign_color, m_to_label

ROIS = [
    ('full', 'Full brain (all parcels)', 'o'),
    ('nh', 'NH2015 ∩ B2021 coverage', 'D'),
    ('top50', 'Top-50 predictable parcels', '*'),
]
MARKER_SIZE = {'o': 78, 'D': 82, '*': 175}
CONNECT = '#cbd5e1'
REF_COLOR = '0.42'


def plot_fig5_cneuromod_results(results_dir=None, save_dir=None):
    """Figure 5: 2x2 CNeuroMod regression, CV-RSA, and NH2015 generalization scatters."""
    bdir = get_results_bundle_dir(results_dir)
    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.dpi': 110, 'savefig.dpi': 200, 'font.size': 12.5,
        'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5,
        'axes.labelsize': 13, 'axes.titlesize': 14,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.22, 'legend.frameon': False,
    })

    paper = load_merged_summary(bdir)
    ceil = json.loads((bdir / 'cneuromod_ceilings.json').read_text())
    cov = json.loads((bdir / 'nh2015_b2021_parcel_coverage.json').read_text())
    cn_npz = np.load(bdir / 'cneuromod_parcel_r.npz', allow_pickle=True)
    roi_idx = {
        'full': np.arange(1000),
        'nh': np.asarray(cov['intersection'], dtype=np.int64),
        'top50': np.asarray(cn_npz['top50_indices'], dtype=np.int64),
    }

    pm = paper[paper['model'] != 'topline'].copy()
    r2_maps = {
        'full': dict(zip(pm['model'], pm['CN_REG_full'])),
        'nh': dict(zip(pm['model'], pm['CN_REG_nh'])),
        'top50': dict(zip(pm['model'], pm['CN_REG_top50'])),
    }
    rsa_maps = {
        'full': dict(zip(pm['model'], pm['CN_RSA_full'])),
        'nh': dict(zip(pm['model'], pm['CN_RSA_nh'])),
        'top50': dict(zip(pm['model'], pm['CN_RSA_top50'])),
    }

    sm = 'braindnn_spectemp_filters'
    order = sorted([m for m in pm['model'] if m != sm and np.isfinite(r2_maps['top50'].get(m, np.nan))],
                   key=lambda m: -r2_maps['top50'][m])
    colors = [assign_color(m, segment_cochdnn=False) for m in order]

    spec_r2 = {k: r2_maps[k].get(sm, np.nan) for k, _, _ in ROIS}
    spec_rsa = {k: rsa_maps[k].get(sm, np.nan) for k, _, _ in ROIS}
    isc_r2 = {
        k: float(np.mean([
            np.median(np.maximum(0.0, np.asarray(v)[roi_idx[k]]) ** 2)
            for v in ceil['reg_loso_per_subject_r'].values()
        ]))
        for k, _, _ in ROIS
    }
    ceil_loso = float(ceil['rsa_loso']['nh2015_coverage']['r_mean'])

    n = len(order)
    ypos = np.arange(n)[::-1]
    REF_TOP = ('isc', n + 0.4, 'Inter-subject topline')
    REF_BOT = ('spec', -1.3, 'Spectro-temporal')
    REF_STYLE = {'isc': dict(ls=':', color='0.30', lw=1.2), 'spec': dict(ls='--', color='0.55', lw=1.0)}
    ylim = (-2.3, n + 1.6)

    def dumbbell_panel(ax, vals, ref_vals, ref_lines=(), show_labels=True):
        stripe_colors = ['white', '#f4f6f8']
        for idx_y, y in enumerate(ypos):
            ax.axhspan(y - 0.5, y + 0.5, color=stripe_colors[idx_y % 2], zorder=0)
        for y, m in zip(ypos, order):
            lo, hi = vals['full'].get(m, np.nan), vals['top50'].get(m, np.nan)
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [y, y], color=CONNECT, lw=3.0, zorder=1)
        for y, m, c in zip(ypos, order, colors):
            for k, _, mk in ROIS:
                v = vals[k].get(m, np.nan)
                if np.isfinite(v):
                    ax.scatter([v], [y], marker=mk, s=MARKER_SIZE[mk], color=c,
                               zorder=3, edgecolors='white', linewidths=0.6)
        for name, y, rlabel in (REF_TOP, REF_BOT):
            rv = ref_vals.get(name)
            if not rv:
                continue
            fin = [v for v in rv.values() if np.isfinite(v)]
            if not fin:
                continue
            ax.plot([min(fin), max(fin)], [y, y], color='0.68', lw=2.2, zorder=1)
            for k, _, mk in ROIS:
                if np.isfinite(rv[k]):
                    ax.scatter([rv[k]], [y], marker=mk, s=MARKER_SIZE[mk], color=REF_COLOR,
                               zorder=3, edgecolors='white', linewidths=0.6)
            if show_labels:
                ax.text(-0.014, y, rlabel, transform=ax.get_yaxis_transform(),
                        ha='right', va='center', fontsize=11.0, fontweight='semibold',
                        color='0.30', clip_on=False)
            if name in ref_lines:
                for v in rv.values():
                    if np.isfinite(v):
                        ax.axvline(v, zorder=1, alpha=0.8, **REF_STYLE[name])
        ax.set_yticks(ypos)
        ax.set_yticklabels([])
        ax.yaxis.grid(False)
        ax.tick_params(axis='y', length=2.5)
        if show_labels:
            for y, m in zip(ypos, order):
                ax.text(-0.014, y, m_to_label.get(m, m), transform=ax.get_yaxis_transform(),
                        ha='right', va='center', fontsize=11.0, clip_on=False)
        ax.set_ylim(*ylim)

    fig = plt.figure(figsize=(13.8, 16.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.35, 1.0], wspace=0.20, hspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    dumbbell_panel(ax1, r2_maps, {'spec': spec_r2, 'isc': isc_r2}, ref_lines=('spec', 'isc'))
    ax1.set_xlabel('$R^2$ (CNeuroMod)', fontsize=13)
    ax1.set_title('A. Voxelwise Regression — CNeuroMod', loc='left', fontweight='bold', fontsize=14, pad=8)

    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    dumbbell_panel(ax2, rsa_maps, {'spec': spec_rsa}, ref_lines=('spec',), show_labels=False)
    ax2.set_xlabel(r'$\rho$ (CNeuroMod)', fontsize=13)
    ax2.set_title('B. RSA — CNeuroMod', loc='left', fontweight='bold', fontsize=14, pad=8)
    ax2.text(0.985, REF_TOP[1], f'Inter-subject ceiling: {ceil_loso:.2f} (off scale, see text)',
             transform=ax2.get_yaxis_transform(), ha='right', va='center', fontsize=10.5, color='0.32')

    pos_path = bdir / 'label_positions' / 'fig5_label_positions.json'
    pos_cfg = json.loads(pos_path.read_text()) if pos_path.exists() else {}
    p_pos = pos_cfg.get('panels', {})
    conn_style = (pos_cfg.get('style') or {}).get('connector', 'arrow')

    def scatter_panel(ax, xs, ys, xlabel, ylabel, title_prefix, extra, panel_id):
        xs2 = list(xs) + [extra[0]]
        ys2 = list(ys) + [extra[1]]
        r_p, p_p = pearsonr(xs2, ys2)
        ax.scatter(xs, ys, s=68, color=colors, edgecolors='white', linewidths=0.6, zorder=3)
        ax.scatter([extra[0]], [extra[1]], s=68, edgecolors='white', linewidths=0.6, zorder=3,
                   color=assign_color(sm, segment_cochdnn=False))
        k, b = np.polyfit(np.asarray(xs2, float), np.asarray(ys2, float), 1)
        xl = np.linspace(min(xs2), max(xs2), 50)
        ax.plot(xl, k * xl + b, color='0.45', lw=1.7, ls='--')
        ax.margins(x=0.14, y=0.15)
        data_pos = p_pos.get(panel_id)
        if data_pos:
            ap = (dict(arrowstyle='-|>,head_length=0.38,head_width=0.20',
                       color='#475569', lw=0.95, shrinkA=0.0, shrinkB=4.2, mutation_scale=8.5)
                  if conn_style == 'arrow' else
                  dict(arrowstyle='-', color='#475569', lw=0.95, shrinkA=0.0, shrinkB=4.2))
            by_m = {m: (xv, yv, m_to_label.get(m, m)) for m, xv, yv in zip(order, xs, ys)}
            by_m[sm] = (extra[0], extra[1], extra[2])
            for m, spec in data_pos.items():
                if not spec.get('show', True) or m not in by_m:
                    continue
                xv, yv, lbl_m = by_m[m]
                ax.annotate(lbl_m, xy=(xv, yv), xytext=(float(spec['x']), float(spec['y'])),
                            textcoords='data', ha='center', va='center', fontsize=10.2,
                            color='#1e293b', zorder=5,
                            bbox=dict(boxstyle='square,pad=0.06', fc='none', ec='none'), arrowprops=ap)
        ax.set_xlabel(xlabel, fontsize=12.5)
        ax.set_ylabel(ylabel, fontsize=12.5)
        mant, exp = f'{p_p:.1e}'.split('e')
        p_tex = rf'{mant} \times 10^{{{int(exp)}}}'
        ax.set_title(f'{title_prefix}\n$r={r_p:.2f}$, $p={p_tex}$ ($n={len(xs2)}$)',
                     loc='left', fontweight='bold', fontsize=13.5, pad=6)

    pm_idx = pm.set_index('model')
    y_r2 = [r2_maps['nh'][m] for m in order]
    y_rsa = [rsa_maps['nh'][m] for m in order]
    nh_r2 = [float(pm_idx.loc[m, 'REG_NH2015_mean']) for m in order]
    nh_rsa = [float(pm_idx.loc[m, 'rsa_NH2015_mean']) for m in order]

    scatter_panel(fig.add_subplot(gs[1, 0]), nh_r2, y_r2,
                  '$R^2$ — NH2015', '$R^2$ — CNeuroMod (matched ROI)',
                  'C1. Cross-Dataset Consistency — Regression',
                  (float(pm_idx.loc[sm, 'REG_NH2015_mean']), r2_maps['nh'][sm], 'SpectroTemporal'), 'C1')
    scatter_panel(fig.add_subplot(gs[1, 1]), nh_rsa, y_rsa,
                  r'$\rho$ — NH2015', r'$\rho$ — CNeuroMod (matched ROI)',
                  'C2. Cross-Dataset Consistency — RSA',
                  (float(pm_idx.loc[sm, 'rsa_NH2015_mean']), rsa_maps['nh'][sm], 'SpectroTemporal'), 'C2')

    roi_handles = [Line2D([0], [0], marker=mk, ls='', markersize=10.5 if mk == '*' else 8.5,
                          color=REF_COLOR, label=l) for _, l, mk in ROIS]
    fam_handles = [Line2D([0], [0], marker='o', ls='', markersize=9.5,
                          color=assign_color(rep, segment_cochdnn=False), label=nm)
                   for nm, rep in [('EnCodecMAE', 'mel256-ec-base'), ('BEATs', 'BEATs_iter3'),
                                   ('Dasheng', 'dasheng_06B'), ('Others', 'braindnn_vggish')]]
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.075, top=0.965, wspace=0.22, hspace=0.27)
    leg_kw = dict(loc='lower center', fontsize=11.0, frameon=True, framealpha=0.95,
                  edgecolor='#d1d5db', columnspacing=1.2, handletextpad=0.45)
    fig.legend(handles=roi_handles, bbox_to_anchor=(0.34, 0.005), ncol=3, **leg_kw)
    fig.legend(handles=fam_handles, bbox_to_anchor=(0.81, 0.005), ncol=4, **leg_kw)

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'fig_cneuromod_results.{ext}', bbox_inches='tight', dpi=200)
    return fig
