"""Data loading helpers for NH2015, B2021, NH2015comp, and CNeuroMod Friends."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import get_cneuromod_dir
from cneuromod_data import CNeuroModLoader

NUM_STIMULI = 165


def load_fmri(path, dataset='B2021', **kwargs):
    if dataset in ('cneuromod', 'friends'):
        subject = kwargs.get('subject', 'sub-01')
        return CNeuroModLoader(data_dir=path or get_cneuromod_dir(), subject=subject)

    fmri_path = Path(path, dataset)
    stim_data = np.load(Path(path, 'NH2015', 'neural_stim_meta.npy'))
    if dataset == 'B2021':
        voxel_data = np.load(Path(fmri_path, 'voxel_features_array.npy'))[:NUM_STIMULI]
        voxel_metadata = pd.read_pickle(Path(fmri_path, 'df_roi_meta.pkl'))
        stimuli_metadata = loadmat(Path(fmri_path, 'stim_info_v4.mat'))['stim_info']
        stimuli_metadata = {
            'cat_assignment': [stimuli_metadata[0][0][0][idx - 1][0][0][0] for idx in stimuli_metadata[0][0][1][:NUM_STIMULI]],
            'cat_assignment_idx': stimuli_metadata[0][0][1][:NUM_STIMULI, 0],
            'fmri_stim_num': stimuli_metadata[0][0][3][:NUM_STIMULI, 0],
            'filename': [x[0][0] + '.wav' for x in stimuli_metadata[0][0][7][:NUM_STIMULI]],
            'embedded-wav-end-idx': 32000,
            'embedded-wav-start-idx': 0,
            'fmri_stim_idx': np.arange(NUM_STIMULI),
            'id': np.arange(NUM_STIMULI),
        }
        roi_metadata = voxel_metadata
    elif dataset == 'NH2015comp':
        data = loadmat(Path(fmri_path, 'components.mat'))
        response = data['R']
        stim_names = [x[0] + '.wav' for x in data['stim_names'][0]]
        stim_order = {x: i for i, x in enumerate(stim_names)}
        stim_reorder = [stim_order[s.decode('utf8')] for s in stim_data['filename'][:]]
        voxel_data = response[stim_reorder]
        voxel_metadata = pd.read_pickle(Path(fmri_path, 'df_roi_meta.pkl'))
        stimuli_metadata = stim_data
        roi_metadata = voxel_metadata
    elif dataset == 'NH2015':
        voxel_data = np.load(Path(fmri_path, 'voxel_features_array.npy'))
        voxel_metadata = np.load(Path(fmri_path, 'voxel_features_meta.npy'))
        stimuli_metadata = stim_data
        roi_metadata = pd.read_pickle(Path(fmri_path, 'df_roi_meta.pkl'))
    else:
        raise ValueError(f'Unknown dataset name: {dataset}')

    return {
        'voxel_features': voxel_data,
        'voxel_metadata': pd.DataFrame(voxel_metadata),
        'stimuli_metadata': pd.DataFrame(stimuli_metadata).set_index('id'),
        'roi_metadata': roi_metadata,
    }


def load_activations(path, stimuli_metadata, layer_filter=None, dataset='natural_sounds', **kwargs):
    if dataset in ('cneuromod', 'friends'):
        model = kwargs.get('model', 'mel256-ec-base')
        season = kwargs.get('season', 1)
        emb_root = Path(kwargs.get('emb_root') or (get_cneuromod_dir() / 'embeddings'))
        emb_dir = emb_root / model / f's{season}'
        emb_dict = {}
        for ep in stimuli_metadata:
            f = emb_dir / f'friends_{ep}.npz'
            if f.exists():
                emb_dict[ep] = np.load(f)
        return emb_dict

    activations = []
    for _, row in stimuli_metadata.iterrows():
        filename = row['filename']
        if not isinstance(filename, str):
            filename = filename.decode('utf-8')
        activations.append(joblib.load(Path(path, filename.replace('.wav', '.pkl'))))
    out = {k: [a[k] for a in activations] for k in activations[0].keys()}
    if layer_filter is not None:
        out = {k: v for k, v in out.items() if k in layer_filter}
    return out


class AudioDataset(torch.utils.data.Dataset):
    def __init__(self, embeddings, labels):
        super().__init__()
        self.embeddings = embeddings
        self.labels = labels

    def __getitem__(self, idx):
        return {'embeddings': self.embeddings[idx].astype(np.float16), 'y': self.labels[idx]}

    def __len__(self):
        return len(self.embeddings)
