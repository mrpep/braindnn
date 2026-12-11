"""Publication figure generators reading strictly from the HuggingFace summary bundle."""
from .fig_alignment import plot_fig2_full_alignment, plot_fig3_compare_methods, plot_fig6_components
from .fig_brain_map import plot_fig4_brain_coverage
from .fig_cneuromod import plot_fig5_cneuromod_results
from .fig_downstream import build_table1, plot_fig7_downstream_alignment, plot_fig_s6_family_robustness
from .fig_dynamics import plot_fig8_pretraining_dynamics
from .fig_annexes import (
    plot_fig_s1_category_stratified,
    plot_fig_s2_param_scaling,
    plot_fig_s3_spatial_specificity,
    plot_fig_s4_context_sweep,
)

__all__ = [
    'plot_fig2_full_alignment',
    'plot_fig3_compare_methods',
    'plot_fig4_brain_coverage',
    'plot_fig5_cneuromod_results',
    'plot_fig6_components',
    'plot_fig7_downstream_alignment',
    'build_table1',
    'plot_fig8_pretraining_dynamics',
    'plot_fig_s1_category_stratified',
    'plot_fig_s2_param_scaling',
    'plot_fig_s3_spatial_specificity',
    'plot_fig_s4_context_sweep',
    'plot_fig_s6_family_robustness',
]
