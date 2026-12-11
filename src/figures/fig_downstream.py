"""Figure 7 (HEAREval vs alignment), Table 1 (per-task All + OMPF), and Annex Fig. S6 (OMPF)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import linregress, spearmanr

from analyses import compute_table1_per_task, exact_ompf_distribution, load_merged_summary
from config import get_results_bundle_dir
from specs import assign_color, m_to_label

FAMILY_LEGEND = [
    ('EnCodecMAE', assign_color('mel256-ec-base', False)),
    ('BEATs', assign_color('BEATs_iter3', False)),
    ('Dasheng', assign_color('dasheng_base', False)),
    ('Others', assign_color('braindnn_ast', False)),
]


def _draw_scatter(ax, df, xcol, ycol, title, ylabel=None, show_xlabel=True,
                  ylim=None, show_yticklabels=True, data_positions=None, connector_style='line'):
    sub = df[df['model'] != 'topline'].copy()
    sub = sub[np.isfinite(sub[xcol]) & np.isfinite(sub[ycol])].copy()
    x = sub[xcol].to_numpy(dtype=float)
    y = sub[ycol].to_numpy(dtype=float)
    models = sub['model'].to_numpy()
    colors = [assign_color(m, segment_cochdnn=False) for m in models]

    slope, intercept, r_val, _, _ = linregress(x, y)
    r_s, _ = spearmanr(x, y)
    hi = x > -1.0
    r_hi = linregress(x[hi], y[hi]).rvalue if hi.sum() >= 3 else np.nan

    xg = np.linspace(x.min() - 0.12, x.max() + 0.12, 100)
    ax.plot(xg, slope * xg + intercept, color='#4b5563', lw=1.5, ls='--', alpha=0.78, zorder=2)
    ax.scatter(x, y, s=50, c=colors, alpha=0.92, edgecolors='white', linewidths=0.55, zorder=3)

    if data_positions:
        ap = (dict(arrowstyle='-', color='#475569', lw=0.85, shrinkA=0.0, shrinkB=3.1)
              if connector_style == 'line' else
              dict(arrowstyle='-|>,head_length=0.36,head_width=0.19',
                   color='#475569', lw=0.85, shrinkA=0.0, shrinkB=3.1, mutation_scale=7.2))
        by_m = {m: (xi, yi) for m, xi, yi in zip(models, x, y)}
        for m, spec in data_positions.items():
            if not spec.get('show', True) or m not in by_m:
                continue
            xi, yi = by_m[m]
            lbl = 'SpectroTemp' if m == 'braindnn_spectemp_filters' else m_to_label.get(m, m)
            ax.annotate(lbl, xy=(xi, yi), xytext=(float(spec['x']), float(spec['y'])),
                        textcoords='data', ha='center', va='center', fontsize=8.4,
                        color='#1e293b', zorder=5,
                        bbox=dict(boxstyle='square,pad=0.05', fc='none', ec='none'), arrowprops=ap)

    ax.set_xlim(-3.2, 1.35)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_title(title, loc='left', fontweight='bold', fontsize=12.6, pad=18)
    ax.text(0.0, 1.015, rf'$r = {r_val:.2f}$, $r_{{\mathrm{{S}}}} = {r_s:.2f}$ ($r_{{>-1}} = {r_hi:.2f}$)',
            transform=ax.transAxes, ha='left', va='bottom', fontsize=9.8, color='#374151')
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12.2)
    if show_xlabel:
        ax.set_xlabel('Downstream performance (z)', fontsize=11.8)
    ax.set_xticks([-3, -2, -1, 0, 1])
    ax.tick_params(labelsize=11.0)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5))
    if not show_yticklabels:
        ax.tick_params(axis='y', labelleft=False)


def plot_fig7_downstream_alignment(results_dir=None, save_dir=None):
    """Figure 7: HEAREval global downstream score vs alignment across all 3 datasets."""
    bdir = get_results_bundle_dir(results_dir)
    df = load_merged_summary(bdir)
    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.dpi': 110, 'savefig.dpi': 220, 'font.size': 11.2,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.22, 'legend.frameon': False,
    })

    pos_path = bdir / 'label_positions' / 'fig7_label_positions.json'
    pos_cfg = json.loads(pos_path.read_text()) if pos_path.exists() else {}
    p_pos = pos_cfg.get('panels', {})
    conn_style = (pos_cfg.get('style') or {}).get('connector', 'line')

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7.0), sharex=True)
    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.16, top=0.90, wspace=0.14, hspace=0.33)

    _draw_scatter(axes[0, 0], df, 'DOWNSTREAM_global', 'REG_NH2015_mean',
                  'A. Regression — NH2015', 'Regression $R^2$', False, (0.05, 0.52), True, p_pos.get('A'), conn_style)
    _draw_scatter(axes[0, 1], df, 'DOWNSTREAM_global', 'REG_B2021_mean',
                  'B. Regression — B2021', None, False, (0.05, 0.52), False, p_pos.get('B'), conn_style)
    _draw_scatter(axes[0, 2], df, 'DOWNSTREAM_global', 'CN_REG_nh',
                  'C. Regression — CNeuroMod', None, False, (0.02, 0.118), True, p_pos.get('C'), conn_style)

    _draw_scatter(axes[1, 0], df, 'DOWNSTREAM_global', 'rsa_NH2015_mean',
                  'D. RSA — NH2015', r'RSA $\rho$', True, (0.17, 0.57), True, p_pos.get('D'), conn_style)
    _draw_scatter(axes[1, 1], df, 'DOWNSTREAM_global', 'rsa_B2021_mean',
                  'E. RSA — B2021', None, True, (0.17, 0.57), False, p_pos.get('E'), conn_style)
    _draw_scatter(axes[1, 2], df, 'DOWNSTREAM_global', 'CN_RSA_nh',
                  'F. RSA — CNeuroMod', None, True, (0.01, 0.17), True, p_pos.get('F'), conn_style)

    for row in range(2):
        pos = axes[row, 2].get_position()
        axes[row, 2].set_position([pos.x0 + 0.045, pos.y0, pos.width - 0.02, pos.height])

    handles = [Line2D([0], [0], marker='o', ls='', markersize=8, markerfacecolor=col,
                      markeredgecolor='white', markeredgewidth=0.6, label=lbl)
               for lbl, col in FAMILY_LEGEND]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=11.0,
               frameon=False, bbox_to_anchor=(0.5, -0.01), columnspacing=1.5, handletextpad=0.4)

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'fig_downstream_alignment.{ext}', bbox_inches='tight', dpi=220)
    return fig


def build_table1(results_dir=None, save_dir=None):
    """Build Table 1 (per-task All + OMPF correlations) and optionally export CSV."""
    df_t1 = compute_table1_per_task(results_dir)
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        df_t1.to_csv(out / 'table1_per_task.csv', index=False)
    return df_t1


def plot_fig_s6_family_robustness(results_dir=None, save_dir=None):
    """Annex Fig. S6: Exact One-Model-Per-Family (K=2,560) correlation distributions."""
    df = load_merged_summary(results_dir)
    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.dpi': 110, 'savefig.dpi': 220, 'font.size': 11.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.22, 'legend.frameon': False,
    })

    panels = [
        ('A. Regression — NH2015', 'REG_NH2015_mean', '#0072B2'),
        ('B. Regression — B2021', 'REG_B2021_mean', '#009E73'),
        ('C. Regression — CNeuroMod', 'CN_REG_nh', '#D55E00'),
        ('D. RSA — NH2015', 'rsa_NH2015_mean', '#0072B2'),
        ('E. RSA — B2021', 'rsa_B2021_mean', '#009E73'),
        ('F. RSA — CNeuroMod', 'CN_RSA_nh', '#D55E00'),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.14, top=0.90, wspace=0.22, hspace=0.40)

    for idx, (title, ycol, col) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        st = exact_ompf_distribution(df, 'DOWNSTREAM_global', ycol)
        rs = st['rs_array']
        ax.hist(rs, bins=28, color=col, alpha=0.68, edgecolor='white', lw=0.4)
        ax.axvline(st['obs_r'], color='#111827', lw=2.0, ls='--', label='Full set (n=36)')
        ax.axvline(st['r_median'], color='#b91c1c', lw=2.0, ls='-', label='OMPF median (n=15)')
        ax.set_title(title, loc='left', fontweight='bold', fontsize=11.5, pad=6)
        ax.text(0.03, 0.94,
                f"Full $r={st['obs_r']:.2f}$\nOMPF med $r={st['r_median']:.2f}$\n"
                f"$p<0.05$: {st['pct_sig_05']:.1f}%",
                transform=ax.transAxes, ha='left', va='top', fontsize=9.2,
                bbox=dict(boxstyle='round,pad=0.25', fc='white', alpha=0.88, ec='#d1d5db'))
        if idx >= 3:
            ax.set_xlabel('Pearson $r$ (Downstream vs. Alignment)', fontsize=10.5)
        if idx % 3 == 0:
            ax.set_ylabel('Count (out of 2,560)', fontsize=10.5)

    handles = [
        Line2D([0], [0], color='#111827', lw=2.0, ls='--', label='Full 36-model set'),
        Line2D([0], [0], color='#b91c1c', lw=2.0, ls='-', label='OMPF median (n=15 families, K=2,560)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=11.0,
               frameon=False, bbox_to_anchor=(0.5, 0.01))

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'fig_family_robustness.{ext}', bbox_inches='tight', dpi=220)
    return fig
