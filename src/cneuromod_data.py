import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
import h5py
import soundfile as sf
import torch
from torch.utils.data import Dataset

TR_DURATION = 1.49  # Repetition time in seconds
NUM_PARCELS = 1000   # Schaefer 2018 parcellation (1000 parcels)


class CNeuroModLoader:
    """
    Manager for CNeuroMod (Algonauts 2025) fMRI and audio files.
    """
    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        subject: str = "sub-01",
    ):
        from config import get_cneuromod_dir
        self.data_dir = get_cneuromod_dir(data_dir)
        self.subject = subject
        self.fmri_dir = self.data_dir / "fmri" / subject
        self.audio_dir = self.data_dir / "audio"

        self.h5_path = self._find_h5_file()
        self._keys_map = {}
        if self.h5_path and self.h5_path.exists():
            self._index_h5_keys()

    def _find_h5_file(self) -> Optional[Path]:
        if not self.fmri_dir.exists():
            return None
        h5_files = list(self.fmri_dir.glob("*.h5"))
        friends_h5 = [f for f in h5_files if "friends" in f.name]
        return friends_h5[0] if friends_h5 else (h5_files[0] if h5_files else None)

    def _index_h5_keys(self):
        with h5py.File(self.h5_path, "r") as f:
            for k in f.keys():
                # Format: ses-003_task-s01e01a -> task: s01e01a
                if "task-" in k:
                    task_name = k.split("task-")[1]
                    self._keys_map[task_name] = k

    def get_available_episodes(self) -> List[str]:
        """Return list of episode task names (e.g. ['s01e01a', 's01e01b', ...])."""
        return sorted(list(self._keys_map.keys()))

    def get_audio_path(self, episode: str) -> Optional[Path]:
        """Find the matching .wav audio file for the episode."""
        # Episode format: s01e01a -> season 1
        season_num = int(episode[1:3])
        cand = self.audio_dir / f"s{season_num}" / f"friends_{episode}.wav"
        if cand.exists():
            return cand
        for p in self.audio_dir.rglob(f"*{episode}.wav"):
            return p
        return None

    def load_fmri(self, episode: str) -> np.ndarray:
        """
        Load fMRI parcel responses for an episode.
        Returns array of shape (N_TRs, 1000).
        """
        if not self.h5_path or not self.h5_path.exists():
            raise FileNotFoundError(f"fMRI .h5 file not found in {self.fmri_dir}")
        if episode not in self._keys_map:
            raise KeyError(f"Episode {episode} not found in fMRI dataset {self.h5_path.name}")

        key = self._keys_map[episode]
        with h5py.File(self.h5_path, "r") as f:
            data = f[key][:]
        return data

    def load_audio(
        self,
        episode: str,
        target_sr: Optional[int] = 16000,
    ) -> Tuple[np.ndarray, int]:
        """
        Load audio waveform for an episode.
        Returns:
            (waveform [numpy 1D float32], sample_rate)
        """
        wav_path = self.get_audio_path(episode)
        if not wav_path or not wav_path.exists():
            raise FileNotFoundError(f"Audio file for episode {episode} not found in {self.audio_dir}")

        waveform, sr = sf.read(wav_path, dtype="float32")
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)  # mono

        if target_sr is not None and sr != target_sr:
            import librosa
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)
            sr = target_sr

        return waveform, sr


class CNeuroModPairDataset(Dataset):
    """
    PyTorch Dataset pairing audio waveform slices with fMRI parcel response vectors.

    For each sample at TR index t:
    - waveform: Audio slice corresponding to the window [t*TR - lag_sec - window_sec, t*TR - lag_sec]
    - brain: 1000-dimensional vector of parcel activations at TR t
    """
    def __init__(
        self,
        loader: CNeuroModLoader,
        episodes: Optional[List[str]] = None,
        window_sec: float = 2.0,
        lag_sec: float = 3.0,
        sample_rate: int = 16000,
    ):
        self.loader = loader
        self.window_sec = window_sec
        self.lag_sec = lag_sec
        self.sample_rate = sample_rate
        self.window_samples = int(round(window_sec * sample_rate))

        avail = loader.get_available_episodes()
        if episodes is None:
            # Only keep episodes that have both fMRI and audio downloaded
            self.episodes = [ep for ep in avail if loader.get_audio_path(ep) is not None]
        else:
            self.episodes = [ep for ep in episodes if ep in avail and loader.get_audio_path(ep) is not None]

        # Build index map: (episode, tr_idx)
        self.samples = []
        self._cached_audio = {}
        self._cached_fmri = {}

        for ep in self.episodes:
            fmri = self.loader.load_fmri(ep)
            self._cached_fmri[ep] = fmri
            audio, _ = self.loader.load_audio(ep, target_sr=self.sample_rate)
            self._cached_audio[ep] = audio

            n_trs = fmri.shape[0]
            # Discard initial TRs where the audio pre-window falls before t=0
            min_tr = int(np.ceil((self.window_sec + self.lag_sec) / TR_DURATION))
            for t in range(min_tr, n_trs):
                self.samples.append((ep, t))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, int, float]]:
        ep, t = self.samples[idx]
        fmri = self._cached_fmri[ep][t]  # shape: (1000,)
        audio = self._cached_audio[ep]

        # End time of audio window in seconds
        t_end_sec = t * TR_DURATION - self.lag_sec
        t_start_sec = t_end_sec - self.window_sec

        start_sample = int(round(t_start_sec * self.sample_rate))
        end_sample = start_sample + self.window_samples

        if start_sample < 0:
            pad_before = -start_sample
            waveform_slice = audio[:end_sample]
            waveform = np.pad(waveform_slice, (pad_before, 0), mode="constant")
        elif end_sample > len(audio):
            pad_after = end_sample - len(audio)
            waveform_slice = audio[start_sample:]
            waveform = np.pad(waveform_slice, (0, pad_after), mode="constant")
        else:
            waveform = audio[start_sample:end_sample]

        return {
            "waveform": torch.from_numpy(waveform.astype(np.float32)),
            "brain": torch.from_numpy(fmri.astype(np.float32)),
            "episode": ep,
            "tr_idx": t,
            "timestamp_sec": float(t * TR_DURATION),
        }


def prepare_delay_regression_data(
    features: np.ndarray,
    bold: np.ndarray,
    delays: List[int] = [1, 2, 3, 4],
    mode: str = "single",
) -> Union[Dict[int, Tuple[np.ndarray, np.ndarray]], Tuple[np.ndarray, np.ndarray]]:
    """
    Prepare feature and brain response matrices for delay regression.

    Parameters:
        features : np.ndarray of shape (N_TRs, D_features)
            DNN features extracted at each TR step.
        bold : np.ndarray of shape (N_TRs, N_targets)
            fMRI BOLD parcel responses (e.g. 1000 parcels).
        delays : list of ints
            Delay values in TRs (e.g. [1, 2, 3, 4] corresponds to 1.5s, 3.0s, 4.5s, 6.0s).
        mode : str
            - "single": returns dict {d: (X_d, Y_d)} where X_d is shifted by delay d.
              Fit separate regression for each delay and pick the best delay per parcel (Approach 1).
            - "fir": returns (X_fir, Y_fir) where all delays are concatenated into [N, len(delays)*D_features].
              Fit a multi-delay FIR ridge regression (Approach 2).
    """
    max_d = max(delays)
    N = features.shape[0]

    # Valid time indices where all requested delays exist
    valid_idx = np.arange(max_d, N)
    Y = bold[valid_idx]

    if mode == "single":
        data_by_delay = {}
        for d in delays:
            X_d = features[valid_idx - d]
            data_by_delay[d] = (X_d, Y)
        return data_by_delay
    elif mode == "fir":
        fir_blocks = [features[valid_idx - d] for d in delays]
        X_fir = np.concatenate(fir_blocks, axis=1)
        return X_fir, Y
    else:
        raise ValueError(f"Unknown mode '{mode}', expected 'single' or 'fir'")
