"""Download precomputed paper summary results (from HuggingFace) and/or raw datasets.

Examples
--------
1. Fast (~12 MB) download of precomputed paper results to run notebooks/results.ipynb:
       python scripts/download_data.py --results_only --hf_repo lpepino/braindnn-results

2. Download raw NH2015/B2021 neural data and/or HEAREval audio tasks (~70 GB):
       python scripts/download_data.py --neural=True --heareval=True
"""
import os
import shutil
import tarfile
from pathlib import Path

import fire
import requests
from tqdm import tqdm

NEURAL_DATA_URL = 'https://mcdermottlab.mit.edu//tuckute_feather_2023/data.tar'
HEAREVAL_URLS = [
    'https://zenodo.org/records/6332517/files/hear2021-esc50-v2.0.0-full-48000.tar.gz',
    'https://zenodo.org/records/6332517/files/hear2021-fsd50k-v1.0-full-48000.tar.gz',
    'https://zenodo.org/records/6332517/files/hear2021-nsynth_pitch-v2.2.3-50h-48000.tar.gz',
    'https://zenodo.org/records/6332517/files/hear2021-speech_commands-v0.0.2-full-48000.tar.gz',
    'https://zenodo.org/records/6332517/files/hear2021-tfds_crema_d-1.0.0-full-48000.tar.gz',
    'https://zenodo.org/records/6332517/files/hear2021-tfds_gtzan-1.0.0-full-48000.tar.gz',
]


def download_file(url: str, output_path: Path):
    output_path = Path(output_path).resolve()
    response = requests.get(url, stream=True)
    response.raise_for_status()
    total_size = int(response.headers.get('content-length', 0))
    with open(output_path, 'wb') as f, tqdm(
        total=total_size, unit='B', unit_scale=True, desc=output_path.name, ascii=True
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))
    print(f'Downloaded: {output_path}')


def extract_tar(file_path: Path, destination_path: Path):
    destination_path = Path(destination_path).resolve()
    destination_path.mkdir(parents=True, exist_ok=True)
    with tarfile.open(file_path, 'r:*') as tar:
        tar.extractall(path=destination_path)
    print(f'Extracted {file_path} -> {destination_path}')


def download_hf_results(
    hf_repo: str = 'lpepino/braindnn-results',
    output_dir: str = 'outputs/paper_results',
    include_full: bool = False,
):
    """Download the lightweight precomputed summary results bundle from HuggingFace.

    Set include_full=True to also download full_results/ (all-layer CNeuroMod R values
    and fitted Ridge regression weights across NH2015, B2021, and CNeuroMod).
    """
    from huggingface_hub import snapshot_download
    dest = Path(output_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    ignore = None if include_full else ['full_results', 'full_results/*']
    snapshot_download(
        repo_id=hf_repo,
        repo_type='dataset',
        local_dir=str(dest),
        ignore_patterns=ignore,
    )
    print(f'Downloaded precomputed paper results from hf://datasets/{hf_repo} -> {dest}')


def download_data(
    results_only: bool = False,
    results: bool = False,
    include_full: bool = False,
    hf_repo: str = 'lpepino/braindnn-results',
    results_dir: str = 'outputs/paper_results',
    neural: bool = True,
    heareval: bool = True,
    data_dir: str = 'data',
):
    if results_only or results:
        download_hf_results(hf_repo=hf_repo, output_dir=results_dir, include_full=include_full)
        if results_only:
            return

    base = Path(data_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)

    if neural:
        tar_path = base.parent / 'neural.tar'
        download_file(NEURAL_DATA_URL, tar_path)
        extract_tar(tar_path, base.parent)
        os.remove(tar_path)

    if heareval:
        tasks_dir = base / 'heareval' / 'tasks'
        tasks_dir.mkdir(parents=True, exist_ok=True)
        for url in HEAREVAL_URLS:
            tar_path = base / url.split('/')[-1]
            download_file(url, tar_path)
            extract_tar(tar_path, base / 'heareval')
            os.remove(tar_path)
        src_tasks = base / 'heareval' / 'hear-2021.0.6' / 'tasks'
        if src_tasks.exists():
            for item in src_tasks.iterdir():
                dst = tasks_dir / item.name
                if not dst.exists():
                    shutil.move(str(item), str(dst))


if __name__ == '__main__':
    fire.Fire(download_data)
