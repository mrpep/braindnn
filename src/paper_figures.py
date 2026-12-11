"""Facade to reproduce all 13 paper figures (Figs. 2-8, Annex Figs. S1-S6) and Table 1."""
from pathlib import Path
import sys
import fire
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from figures import (  # noqa: E402
    build_table1,
    plot_fig2_full_alignment,
    plot_fig3_compare_methods,
    plot_fig4_brain_coverage,
    plot_fig5_cneuromod_results,
    plot_fig6_components,
    plot_fig7_downstream_alignment,
    plot_fig8_pretraining_dynamics,
    plot_fig_s1_category_stratified,
    plot_fig_s2_param_scaling,
    plot_fig_s3_spatial_specificity,
    plot_fig_s4_context_sweep,
    plot_fig_s6_family_robustness,
)


def generate_all_figures(results_dir=None, fig_dir='outputs/figures', close=True):
    """Generate every figure (Figs. 2-8, Annex Figs. S1-S6) and Table 1 from the summary bundle."""
    out = Path(fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        ('Fig. 2 (full_alignment)', lambda: plot_fig2_full_alignment(results_dir, out)),
        ('Fig. 3 (compare_datasets_methods)', lambda: plot_fig3_compare_methods(results_dir, out)),
        ('Fig. 4 (fig_brain_coverage_map)', lambda: plot_fig4_brain_coverage(results_dir, out)),
        ('Fig. 5 (fig_cneuromod_results)', lambda: plot_fig5_cneuromod_results(results_dir, out)),
        ('Fig. 6 (components_subset)', lambda: plot_fig6_components(results_dir, out, full=False)),
        ('Fig. 7 (fig_downstream_alignment)', lambda: plot_fig7_downstream_alignment(results_dir, out)),
        ('Fig. 8 (dynamics_full)', lambda: plot_fig8_pretraining_dynamics(results_dir, out)),
        ('Annex Fig. S1 (fig_category_stratified)', lambda: plot_fig_s1_category_stratified(results_dir, out)),
        ('Annex Fig. S2 (fig_param_scaling)', lambda: plot_fig_s2_param_scaling(results_dir, out)),
        ('Annex Fig. S3 (fig_spatial_specificity)', lambda: plot_fig_s3_spatial_specificity(results_dir, out)),
        ('Annex Fig. S4 (fig_context_r2)', lambda: plot_fig_s4_context_sweep(results_dir, out)),
        ('Annex Fig. S5 (components_full)', lambda: plot_fig6_components(results_dir, out, full=True)),
        ('Annex Fig. S6 (fig_family_robustness)', lambda: plot_fig_s6_family_robustness(results_dir, out)),
    ]
    for label, fn in jobs:
        print(f'Generating {label}...', flush=True)
        fig = fn()
        if close and fig is not None:
            plt.close(fig)
    print('Building Table 1 (per-task All + OMPF)...', flush=True)
    build_table1(results_dir, out)
    print(f'All paper figures & Table 1 saved to {out.resolve()}')


if __name__ == '__main__':
    fire.Fire(generate_all_figures)
