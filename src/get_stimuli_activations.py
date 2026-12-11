"""Unified activation extraction for NH2015/B2021 (165 natural sounds) and CNeuroMod Friends."""
from pathlib import Path
import sys
import fire
import joblib
import librosa
import numpy as np
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config import get_cneuromod_dir, get_data_dir
from cneuromod_data import CNeuroModLoader
from cneuromod_extractors import (
    BRAINDNN_LASTTR_DISPATCH,
    extract_braindnn_lasttr_episode,
    extract_encodecmae_episode,
)
from specs import get_cneuromod_window, layer_map, m_to_invariant_key


def _is_encodecmae(model_name: str) -> bool:
    return ('-ec-' in model_name) or model_name.startswith('ec-ec') or model_name.startswith('spec-ec')


def extract_activations(
    model,
    dataset='natural_sounds',
    output_dir='results',
    data_dir=None,
    cneuromod_dir=None,
    emb_root=None,
    season='all',
    window_length=None,
    hop_length=1.49,
    pool_segment=1.49,
    causal=True,
    device='cuda:0',
    batch_size=32,
):
    from invariant.representations import AudioFeature

    inv_model_key = m_to_invariant_key.get(model, model) if isinstance(model, str) else model

    if dataset == 'natural_sounds':
        stimuli_dir = get_data_dir(data_dir) / 'stimuli' / '165_natural_sounds'
        m = AudioFeature(inv_model_key, device=device) if isinstance(inv_model_key, str) else inv_model_key
        layers = layer_map.get(model)
        logger.info(f'Extracting activations for {model} on 165 natural sounds ({stimuli_dir})')
        for fname in tqdm(sorted(stimuli_dir.rglob('*.wav')), desc=f'Natural sounds ({model})'):
            out_path = Path(output_dir, model, 'activations', 'natural_sounds', fname.stem + '.pkl')
            if out_path.exists():
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            x, _ = librosa.core.load(fname, sr=m.sr)
            feats = m(x)
            if layers is not None:
                feats = {k: v for k, v in feats.items() if k in layers}
            joblib.dump(feats, out_path)
        return

    if dataset in ('cneuromod', 'friends'):
        cn_dir = get_cneuromod_dir(cneuromod_dir)
        emb_base = Path(emb_root) if emb_root else (cn_dir / 'embeddings')
        loader = CNeuroModLoader(data_dir=cn_dir)
        win = float(window_length) if window_length is not None else get_cneuromod_window(model)

        if str(season).lower() == 'all':
            seasons = [1, 2, 3, 4, 5, 6]
        elif isinstance(season, (list, tuple)):
            seasons = [int(s) for s in season]
        elif isinstance(season, str) and ',' in season:
            seasons = [int(s.strip()) for s in season.split(',')]
        else:
            seasons = [int(season)]

        use_ecmae_batched = _is_encodecmae(model) and causal and abs(win - 4.0) < 1e-6
        use_braindnn_batched = (model in BRAINDNN_LASTTR_DISPATCH) and causal

        logger.info(
            f'Extracting CNeuroMod activations for {model} | seasons={seasons} | '
            f'window={win}s, hop={hop_length}s, pool={pool_segment}s, causal={causal}'
        )
        if use_ecmae_batched or use_braindnn_batched:
            m = AudioFeature(inv_model_key, device=device, time_pool=False)
        else:
            m = AudioFeature(
                inv_model_key,
                device=device,
                window_length=win,
                hop_length=hop_length,
                pool_segment=pool_segment,
                causal=causal,
                left_pad=True,
            )

        keep_layers = layer_map.get(model)
        for s in seasons:
            episodes = [ep for ep in loader.get_available_episodes() if ep.startswith(f's{s:02d}')]
            target_dir = emb_base / model / f's{s}'
            target_dir.mkdir(parents=True, exist_ok=True)
            for ep in tqdm(episodes, desc=f'CNeuroMod {model} S{s}'):
                out_npz = target_dir / f'friends_{ep}.npz'
                if out_npz.exists():
                    continue
                audio_path = loader.get_audio_path(ep)
                if not audio_path or not audio_path.exists():
                    logger.warning(f'Audio missing for {ep}, skipping.')
                    continue
                wav, _ = loader.load_audio(ep, target_sr=m.sr)
                if use_ecmae_batched:
                    feats = extract_encodecmae_episode(
                        m, wav, model_key=model, window_len=win,
                        hop_len=hop_length, pool_seg=pool_segment, batch_size=batch_size,
                    )
                elif use_braindnn_batched:
                    feats = extract_braindnn_lasttr_episode(
                        m, model, wav, window_len=win, hop_len=hop_length, pool_seg=pool_segment,
                    )
                else:
                    feats = m(wav)
                    if keep_layers is not None:
                        feats = {k: v for k, v in feats.items() if k in keep_layers}
                tmp_npz = target_dir / f'.friends_{ep}.tmp.npz'
                np.savez_compressed(tmp_npz, **{k: np.asarray(v, dtype=np.float16) for k, v in feats.items()})
                tmp_npz.replace(out_npz)
        return

    raise ValueError(f"Unknown dataset: {dataset}. Expected 'natural_sounds' or 'cneuromod'.")


if __name__ == '__main__':
    fire.Fire(extract_activations)
