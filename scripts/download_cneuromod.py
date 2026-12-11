#!/usr/bin/env python3
"""
download_cneuromod.py

Downloads CNeuroMod (Algonauts 2025 Challenge) data:
- fMRI .h5 parcelled responses (Schaefer 1000 parcels, TR=1.49s) for subjects sub-01, sub-02, sub-03, sub-05
- Audio waveforms extracted directly from the video streams via ffmpeg (saving >100 GB of video storage)
- Supports multi-threaded parallel downloads with --num_workers (default: 4)

Data is served via the Canadian Open Neuroscience Platform (CONP) public HTTP mirror.
"""

import os
import sys
import shutil
import argparse
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm


CONP_FMRI_BASE_URL = (
    "https://sftp.conp.ca/users/cneuromod/ria-conp/5d2/0a1ae-3571-4de8-94c8-8ddb416cd3b0/annex/objects/"
)
CONP_STIM_BASE_URL = (
    "https://sftp.conp.ca/users/cneuromod/ria-conp/bbb/f34b9-31aa-4e35-b1ed-36525c6d7ce3/annex/objects/"
)

COMPETITORS_REPO = "https://github.com/courtois-neuromod/algonauts_2025.competitors.git"
FRIENDS_STIM_REPO = "https://github.com/courtois-neuromod/friends.stimuli.git"

ALL_SUBJECTS = ["sub-01", "sub-02", "sub-03", "sub-05"]
ALL_SEASONS = [1, 2, 3, 4, 5, 6]


def download_file_with_progress(url: str, dest_path: Path, chunk_size: int = 1024 * 1024):
    """Download a file via HTTP with a tqdm progress bar and atomic rename."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(part_path, "wb") as f:
        total_size = resp.headers.get("Content-Length")
        total_size = int(total_size) if total_size else None
        with tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest_path.name,
            ncols=80,
        ) as pbar:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                pbar.update(len(chunk))

    part_path.rename(dest_path)


def stream_audio_with_ffmpeg(
    url: str,
    dest_wav_path: Path,
    sample_rate: int = 16000,
    overwrite: bool = False,
) -> bool:
    """Stream audio directly from movie URL and save as 16kHz mono WAV."""
    if dest_wav_path.exists() and dest_wav_path.stat().st_size > 0 and not overwrite:
        return True

    dest_wav_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_wav_path.with_suffix(".wav.part")

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        url,
        "-vn",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-f",
        "wav",
        str(part_path),
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        if part_path.exists():
            part_path.unlink()
        return False

    part_path.rename(dest_wav_path)
    return True


def clone_metadata_repo(repo_url: str, target_dir: Path, checkout_paths: List[str]):
    """Clone a git repository without blob history and checkout specified paths."""
    if target_dir.exists():
        shutil.rmtree(target_dir)

    target_dir.parent.mkdir(parents=True, exist_ok=True)

    cmd_clone = ["git", "clone", "--depth", "1", "--no-checkout", repo_url, str(target_dir)]
    subprocess.run(cmd_clone, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    cmd_checkout = ["git", "-C", str(target_dir), "checkout", "HEAD", "--"] + checkout_paths
    subprocess.run(cmd_checkout, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def get_annex_key_from_symlink(symlink_path: Path) -> str:
    """Extract the relative annex object key from a git-annex symlink."""
    target = os.readlink(symlink_path)
    pattern = ".git/annex/objects/"
    if pattern in target:
        return target.split(pattern)[1]
    raise ValueError(f"Could not parse git-annex path from symlink target: {target}")


def download_fmri(
    output_dir: Path,
    subjects: List[str],
    overwrite: bool = False,
    dry_run: bool = False,
):
    """Download fMRI .h5 files for the specified subjects."""
    print("\n" + "=" * 60)
    print(f"Checking fMRI response files for subjects: {subjects}")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        meta_dir = Path(tmpdir) / "algonauts_meta"
        print("Cloning Algonauts metadata structure...")
        clone_metadata_repo(
            COMPETITORS_REPO,
            meta_dir,
            [f"fmri/{sub}/func/" for sub in subjects],
        )

        for sub in subjects:
            func_dir = meta_dir / "fmri" / sub / "func"
            if not func_dir.exists():
                print(f"Warning: directory not found for {sub}")
                continue

            for item in sorted(func_dir.iterdir()):
                if item.is_symlink() and "friends" in item.name and item.name.endswith(".h5"):
                    rel_annex_key = get_annex_key_from_symlink(item)
                    download_url = CONP_FMRI_BASE_URL + rel_annex_key
                    dest_file = output_dir / "fmri" / sub / item.name

                    if dest_file.exists() and dest_file.stat().st_size > 0 and not overwrite:
                        print(f"[{sub}] {item.name} already exists. Skipping.")
                        continue

                    if dry_run:
                        print(f"[DRY-RUN] Would download: {item.name} -> {dest_file}")
                    else:
                        print(f"[{sub}] Downloading {item.name} (~515 MB)...")
                        download_file_with_progress(download_url, dest_file)


def _process_single_stimulus(task):
    url, dest_path, is_video, sample_rate, overwrite = task
    if is_video:
        if dest_path.exists() and dest_path.stat().st_size > 0 and not overwrite:
            return dest_path.name, True, "exists"
        download_file_with_progress(url, dest_path)
        return dest_path.name, True, "downloaded"
    else:
        if dest_path.exists() and dest_path.stat().st_size > 0 and not overwrite:
            return dest_path.name, True, "exists"
        ok = stream_audio_with_ffmpeg(url, dest_path, sample_rate=sample_rate, overwrite=overwrite)
        return dest_path.name, ok, "extracted" if ok else "failed"


def download_stimuli(
    output_dir: Path,
    seasons: List[int],
    sample_rate: int = 16000,
    download_video: bool = False,
    num_workers: int = 4,
    overwrite: bool = False,
    dry_run: bool = False,
    episodes_filter: Optional[List[str]] = None,
):
    """Extract audio (or download video) for episodes in the specified seasons."""
    print("\n" + "=" * 60)
    print(f"Checking stimuli for seasons: {seasons}")
    print(f"Mode: {'Full Video (.mkv)' if download_video else f'Audio Only ({sample_rate}Hz mono .wav)'}")
    print(f"Parallel Workers: {num_workers}")
    print("=" * 60)

    season_paths = [f"s{s}/" for s in seasons]
    with tempfile.TemporaryDirectory() as tmpdir:
        meta_dir = Path(tmpdir) / "friends_stim_meta"
        print("Cloning Friends stimuli metadata structure...")
        clone_metadata_repo(FRIENDS_STIM_REPO, meta_dir, season_paths)

        tasks = []
        for s in seasons:
            s_dir = meta_dir / f"s{s}"
            if not s_dir.exists():
                continue

            mkv_files = [
                f
                for f in sorted(s_dir.glob("friends_s*.mkv"))
                if f.is_symlink() and f.stem[-1].isalpha()
            ]

            if episodes_filter:
                mkv_files = [
                    f for f in mkv_files if any(ep in f.stem for ep in episodes_filter)
                ]

            for mkv in mkv_files:
                rel_annex_key = get_annex_key_from_symlink(mkv)
                url = CONP_STIM_BASE_URL + rel_annex_key

                if download_video:
                    dest_file = output_dir / "video" / f"s{s}" / mkv.name
                else:
                    dest_file = output_dir / "audio" / f"s{s}" / (mkv.stem + ".wav")

                tasks.append((url, dest_file, download_video, sample_rate, overwrite))

        print(f"Total episode splits queued: {len(tasks)}")

        if dry_run:
            for url, dest, is_vid, sr, ow in tasks:
                print(f"[DRY-RUN] {dest.name} <- {url}")
            return

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            future_to_file = {executor.submit(_process_single_stimulus, t): t[1].name for t in tasks}
            with tqdm(total=len(tasks), desc="Stimuli progress", ncols=80) as pbar:
                for future in as_completed(future_to_file):
                    fname = future_to_file[future]
                    try:
                        name, success, status = future.result()
                        if not success:
                            print(f"\nFailed: {name}")
                    except Exception as e:
                        print(f"\nException on {fname}: {e}")
                    pbar.update(1)


def main():
    parser = argparse.ArgumentParser(
        description="Download CNeuroMod (Algonauts 2025) fMRI and audio data."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/cneuromod",
        help="Directory to save the downloaded files (default: data/cneuromod)",
    )
    parser.add_argument(
        "--subjects",
        type=str,
        default="all",
        help="Comma-separated list of subjects or 'all' (options: sub-01, sub-02, sub-03, sub-05)",
    )
    parser.add_argument(
        "--seasons",
        type=str,
        default="all",
        help="Comma-separated list of seasons or 'all' (options: 1, 2, 3, 4, 5, 6)",
    )
    parser.add_argument(
        "--episodes",
        type=str,
        default=None,
        help="Optional comma-separated list of specific episode splits (e.g. s01e01a,s01e01b)",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Sample rate for extracted audio (default: 16000 Hz)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of parallel download/extraction workers (default: 4)",
    )
    parser.add_argument(
        "--download_video",
        action="store_true",
        help="Download full .mkv videos instead of audio-only (warning: ~109 GB for all seasons)",
    )
    parser.add_argument(
        "--skip_fmri",
        action="store_true",
        help="Skip downloading fMRI response files",
    )
    parser.add_argument(
        "--skip_audio",
        action="store_true",
        help="Skip extracting/downloading audio",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print files that would be downloaded without actually downloading",
    )

    args = parser.parse_args()

    if args.subjects.lower() == "all":
        subjects = ALL_SUBJECTS
    else:
        subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]

    if args.seasons.lower() == "all":
        seasons = ALL_SEASONS
    else:
        seasons = [int(s.strip()) for s in args.seasons.split(",") if s.strip()]

    episodes_filter = (
        [ep.strip() for ep in args.episodes.split(",") if ep.strip()]
        if args.episodes
        else None
    )

    out_path = Path(args.output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CNeuroMod (Algonauts 2025) Download Pipeline")
    print(f"Target Directory : {out_path}")
    print(f"Subjects         : {subjects}")
    print(f"Seasons          : {seasons}")
    print(f"Workers          : {args.num_workers}")
    if episodes_filter:
        print(f"Episodes Filter  : {episodes_filter}")
    print("=" * 60)

    # 1. Download fMRI
    if not args.skip_fmri:
        download_fmri(out_path, subjects, overwrite=args.overwrite, dry_run=args.dry_run)

    # 2. Download / Extract Stimuli
    if not args.skip_audio:
        download_stimuli(
            out_path,
            seasons,
            sample_rate=args.sample_rate,
            download_video=args.download_video,
            num_workers=args.num_workers,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            episodes_filter=episodes_filter,
        )

    print("\nDownload pipeline completed successfully!")


if __name__ == "__main__":
    main()
