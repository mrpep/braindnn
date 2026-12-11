"""Single unified CLI runner for all BrainDNN extraction, modeling, analyses, and figures.

Examples
--------
1. Reproduce all paper figures (Figs. 2-8, Annex Figs. S1-S6) & Table 1 from the
   lightweight HuggingFace summary results bundle:
       python src/run_full_analysis.py --analysis figures --results_dir outputs/paper_results --fig_dir outputs/figures

2. Run full extraction + regression + CV-RSA + downstream for a model on NH2015/B2021:
       python src/run_full_analysis.py --model BEATs_iter3 --dataset natural_sounds --extract --regression --rsa --downstream

3. Run CNeuroMod last-TR extraction + alpha-extended Ridge regression + CV-RSA:
       python src/run_full_analysis.py --model BEATs_iter3 --dataset cneuromod --extract --regression --rsa

4. Compute LOSO inter-subject noise ceilings (CNeuroMod Ridge & RSA):
       python src/run_full_analysis.py --dataset cneuromod --toplines

5. Run OMPF / Table 1 summary checks on the precomputed bundle:
       python src/run_full_analysis.py --analysis ompf --results_dir outputs/paper_results
"""
import sys
from pathlib import Path

import fire
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))


def run_all(
    model='all',
    dataset='natural_sounds',
    output_dir='results',
    data_dir=None,
    cneuromod_dir=None,
    results_dir=None,
    fig_dir='outputs/figures',
    emb_root=None,
    extract=False,
    regression=False,
    rsa=False,
    downstream=False,
    toplines=False,
    analysis=None,
    rsa_method='rdm_xval',
    subject='all',
    season='all',
    window_length=None,
    device='cuda:0',
    n_jobs=32,
):
    """Unified entry point for the BrainDNN paper pipeline."""
    # Analysis / figure reproduction modes (operate directly on the lightweight HF bundle)
    if analysis is not None:
        key = str(analysis).lower()
        if key == 'figures':
            from paper_figures import generate_all_figures
            generate_all_figures(results_dir=results_dir, fig_dir=fig_dir)
            return
        if key == 'ompf':
            from analyses import compute_ompf_summary, compute_table1_per_task
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            ompf_df = compute_ompf_summary(results_dir=results_dir)
            t1_df = compute_table1_per_task(results_dir=results_dir)
            ompf_df.to_csv(out / 'ompf_summary.csv', index=False)
            t1_df.to_csv(out / 'table1_per_task.csv', index=False)
            logger.info(f'Saved OMPF summary & Table 1 to {out}')
            print(ompf_df[['Metric', 'n_full', 'obs_r', 'r_median', 'pct_sig_05']].to_string(index=False))
            return
        raise ValueError(f"Unknown --analysis '{analysis}'. Choose 'figures' or 'ompf'.")

    # Default behavior if no stage flag is passed: run extract + regression + CV-RSA
    if not any([extract, regression, rsa, downstream, toplines]):
        extract = True
        regression = True
        rsa = True

    ds_list = ['natural_sounds', 'cneuromod'] if dataset == 'all' else [dataset]

    for ds in ds_list:
        if ds in ('cneuromod', 'friends'):
            if toplines:
                from run_cneuromod_toplines import run_cneuromod_toplines
                run_cneuromod_toplines(
                    output_dir=output_dir,
                    cneuromod_dir=cneuromod_dir,
                    results_bundle_dir=results_dir,
                )
            if extract:
                from get_stimuli_activations import extract_activations
                from specs import ALL_MODELS
                targets = ALL_MODELS if model == 'all' else [model]
                for m in targets:
                    extract_activations(
                        m, dataset='cneuromod', output_dir=output_dir,
                        cneuromod_dir=cneuromod_dir, emb_root=emb_root,
                        season=season, window_length=window_length, device=device,
                    )
            if regression:
                from run_voxel_regression import run_regression
                from specs import ALL_MODELS
                targets = ALL_MODELS if model == 'all' else [model]
                for m in targets:
                    run_regression(
                        model=m, dataset='cneuromod', output_dir=output_dir,
                        cneuromod_dir=cneuromod_dir, subject=subject,
                        season=season, emb_root=emb_root,
                    )
            if rsa:
                from run_rsa import run_rsa
                run_rsa(
                    model=model, dataset='cneuromod', output_dir=output_dir,
                    cneuromod_dir=cneuromod_dir, emb_root=emb_root,
                )
        else:
            # NH2015 / B2021 / NH2015comp
            if extract:
                from get_stimuli_activations import extract_activations
                from specs import ALL_MODELS
                targets = ALL_MODELS if model == 'all' else [model]
                for m in targets:
                    extract_activations(
                        m, dataset='natural_sounds', output_dir=output_dir,
                        data_dir=data_dir, device=device,
                    )
            if rsa:
                from run_rsa import run_rsa
                rsa_targets = ['NH2015', 'B2021'] if ds == 'natural_sounds' else [ds]
                for rds in rsa_targets:
                    logger.info(f'Running CV-RSA ({rsa_method}) for {model} on {rds}')
                    run_rsa(
                        model=model, dataset=rds, output_dir=output_dir,
                        data_dir=data_dir, method=rsa_method,
                    )
            if regression:
                from run_voxel_regression import run_regression
                reg_targets = ['NH2015', 'NH2015comp', 'B2021'] if ds == 'natural_sounds' else [ds]
                for rds in reg_targets:
                    logger.info(f'Running voxelwise Ridge regression for {model} on {rds}')
                    run_regression(
                        model=model, dataset=rds, output_dir=output_dir,
                        data_dir=data_dir, n_jobs=n_jobs,
                    )
            if downstream:
                from run_downstream import run_downstream
                from specs import ALL_MODELS
                targets = ALL_MODELS if model == 'all' else [model]
                for m in targets:
                    logger.info(f'Running HEAREval downstream evaluation for {m}')
                    run_downstream(m, output_dir=output_dir)


if __name__ == '__main__':
    fire.Fire(run_all)
