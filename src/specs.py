"""Model registry, layer maps, display labels, families, parameter counts, and color palettes."""

# Canonical 36 models evaluated in the paper (35 neural audio models + spectro-temporal baseline)
PAPER_MODELS = [
    'BEATs_iter1',
    'BEATs_iter2',
    'BEATs_iter3',
    'BEATs_iter3_finetuned_on_AS2M_cpt1',
    'dasheng_base',
    'dasheng_base_ft-as',
    'dasheng_06B',
    'dasheng_12B',
    'ec-ec-base',
    'spec-ec-base',
    'mel256-ec-small',
    'mel256-ec-base',
    'mel256-ec-base-as',
    'mel256-ec-base-fma',
    'mel256-ec-base-ll',
    'mel256-ec-base_st-nopn',
    'mel256-ec-large',
    'mel256-ec-large_st-nopn',
    'braindnn_kell2018_audioset',
    'braindnn_kell2018_word_speaker_audioset',
    'braindnn_kell2018_speaker',
    'braindnn_kell2018_word',
    'braindnn_resnet50_audioset',
    'braindnn_resnet50_word_speaker_audioset',
    'braindnn_resnet50_speaker',
    'braindnn_resnet50_word',
    'braindnn_ast',
    'braindnn_vggish',
    'braindnn_dcase2020',
    'braindnn_sepformer',
    'braindnn_metricgan',
    'braindnn_wav2vec2',
    'braindnn_s2t',
    'braindnn_zerospeech',
    'braindnn_deepspeech',
    'braindnn_spectemp_filters',
]

ALL_MODELS = list(PAPER_MODELS)

# Layer keys extracted and evaluated per model
layer_map = {}

_kell_layers = ['relu0', 'maxpool0', 'relu1', 'maxpool1', 'relu2', 'relu3', 'relu4', 'avgpool', 'relufc']
_resnet_layers = ['conv1_relu1', 'maxpool1', 'layer1', 'layer2', 'layer3', 'layer4', 'avgpool']
_coch_suffixes = ['audioset', 'word_speaker_audioset', 'speaker', 'word', 'music']
for _k in _coch_suffixes:
    layer_map[f'braindnn_kell2018_{_k}'] = [f'braindnn_kell2018_{_k}_{l}' for l in _kell_layers]
    _rl = ['relu1', 'maxpool1', 'layer1', 'layer2', 'layer3', 'layer4', 'avgpool'] if _k == 'music' else _resnet_layers
    layer_map[f'braindnn_resnet50_{_k}'] = [f'braindnn_resnet50_{_k}_{l}' for l in _rl]

for _ec in [
    'mel256-ec-base', 'mel256-ec-base-as', 'mel256-ec-base-fma',
    'mel256-ec-base-ll', 'mel256-ec-base_st-nopn', 'ec-ec-base', 'spec-ec-base',
]:
    layer_map[_ec] = [f'{_ec}_{i}' for i in range(10)]
layer_map['mel256-ec-small'] = [f'mel256-ec-small_{i}' for i in range(5)]
layer_map['mel256-ec-large'] = [f'mel256-ec-large_{i}' for i in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 19]]
layer_map['mel256-ec-large_st-nopn'] = [f'mel256-ec-large_st-nopn_{i}' for i in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 19]]

for _b in ['BEATs_iter1', 'BEATs_iter2', 'BEATs_iter3', 'BEATs_iter3_finetuned_on_AS2M_cpt1']:
    layer_map[_b] = [f'{_b}_{i}' for i in range(13)]

layer_map['dasheng_base'] = [f'dasheng_base_{i}' for i in range(12)]
layer_map['dasheng_base_ft-as'] = [f'dasheng_base_ft-as_{i}' for i in range(12)]
layer_map['dasheng_06B'] = [f'dasheng_06B_{i}' for i in [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31]]
layer_map['dasheng_12B'] = [f'dasheng_12B_{i}' for i in [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39]]

layer_map['braindnn_ast'] = (
    ['Conv2d(1, 768, kernel_size=(16, 16), stride=(10, 10))--0']
    + [f'Linear(in_features=3072, out_features=768, bias=True)--{i}' for i in range(12)]
    + ['Final']
)
layer_map['braindnn_vggish'] = (
    [f'ReLU(inplace=True)--{i}' for i in range(9)]
    + [f'MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)--{i}' for i in range(4)]
)
layer_map['braindnn_dcase2020'] = [
    'GRU(64, 256, batch_first=True, bidirectional=True)--0--hidden',
    'GRU(512, 256, batch_first=True, bidirectional=True)--0--hidden',
    'GRU(512, 256, batch_first=True, bidirectional=True)--1--hidden',
    'GRU(512, 256, batch_first=True)--0--hidden',
    'Linear(in_features=256, out_features=4367, bias=True)--0',
]
layer_map['braindnn_sepformer'] = (
    ['Conv1d(1, 256, kernel_size=(16,), stride=(8,), bias=False)--0']
    + [f'Linear(in_features=1024, out_features=256, bias=True)--{i}' for i in range(32)]
)
layer_map['braindnn_metricgan'] = [
    'LSTM(257, 200, num_layers=2, batch_first=True, bidirectional=True)--l1--cell',
    'LSTM(257, 200, num_layers=2, batch_first=True, bidirectional=True)--l2--cell',
    'Linear(in_features=400, out_features=300, bias=True)--0',
    'Linear(in_features=300, out_features=257, bias=True)--0',
]
layer_map['braindnn_wav2vec2'] = ['Embedding'] + [f'Encoder_{i}' for i in range(1, 13)]
layer_map['braindnn_s2t'] = ['Embedding'] + [f'Encoder_{i}' for i in range(1, 13)]
layer_map['braindnn_zerospeech'] = [f'ReLU(inplace=True)--{i}' for i in range(5)]
layer_map['braindnn_spectemp_filters'] = ['braindnn_spectemp_filters_avgpool']
layer_map['braindnn_deepspeech'] = [
    'Hardtanh(min_val=0, max_val=20)--0',
    'Hardtanh(min_val=0, max_val=20)--1',
    'LSTM(1312, 1024, bidirectional=True)--0--cell',
    'LSTM(1024, 1024, bidirectional=True)--0--cell',
    'LSTM(1024, 1024, bidirectional=True)--1--cell',
    'LSTM(1024, 1024, bidirectional=True)--2--cell',
    'LSTM(1024, 1024, bidirectional=True)--3--cell',
]

# Publication display labels
m_to_label = {
    'braindnn_resnet50_word_speaker_audioset': 'CRN50 (MT)',
    'braindnn_resnet50_audioset': 'CRN50 (AS)',
    'braindnn_resnet50_word': 'CRN50 (Word)',
    'braindnn_resnet50_speaker': 'CRN50 (Spk)',
    'braindnn_kell2018_word_speaker_audioset': 'CNN9 (MT)',
    'braindnn_kell2018_audioset': 'CNN9 (AS)',
    'braindnn_kell2018_word': 'CNN9 (Word)',
    'braindnn_kell2018_speaker': 'CNN9 (Spk)',
    'BEATs_iter3': 'BEATs (It 3)',
    'BEATs_iter3_finetuned_on_AS2M_cpt1': 'BEATs (FT)',
    'BEATs_iter2': 'BEATs (It 2)',
    'BEATs_iter1': 'BEATs (B)',
    'spec-ec-base': 'ECMAE (Spec)',
    'ec-ec-base': 'ECMAE (EC)',
    'mel256-ec-base': 'ECMAE (B)',
    'mel256-ec-small': 'ECMAE (S)',
    'mel256-ec-base_st-nopn': 'ECMAE (It 2)',
    'mel256-ec-base-fma': 'ECMAE (FMA)',
    'mel256-ec-base-ll': 'ECMAE (LL)',
    'mel256-ec-base-as': 'ECMAE (AS)',
    'mel256-ec-large': 'ECMAE (L)',
    'mel256-ec-large_st-nopn': 'ECMAE (L+It 3)',
    'dasheng_base': 'Dasheng (B)',
    'dasheng_06B': 'Dasheng (XL)',
    'dasheng_12B': 'Dasheng (XXL)',
    'dasheng_base_ft-as': 'Dasheng (FT)',
    'braindnn_ast': 'AST',
    'braindnn_vggish': 'VGGish',
    'braindnn_wav2vec2': 'Wav2Vec 2.0',
    'braindnn_sepformer': 'Sepformer',
    'braindnn_metricgan': 'MetricGAN',
    'braindnn_dcase2020': 'DCASE2020',
    'braindnn_zerospeech': 'Zerospeech',
    'braindnn_deepspeech': 'Deepspeech',
    'braindnn_s2t': 'S2T',
    'braindnn_spectemp_filters': 'SpectroTemporal',
    'topline': 'Topline',
}

# Mapping from paper model names to invariant AudioFeature keys (identity if omitted)
m_to_invariant_key = {}

# Model parameter counts in millions (for Annex B scaling analysis; excludes spectro-temporal baseline)
MODEL_PARAMS_M = {
    'mel256-ec-base': 86.6, 'mel256-ec-base-as': 86.6, 'mel256-ec-base-fma': 86.6,
    'mel256-ec-base-ll': 86.6, 'mel256-ec-base_st-nopn': 86.6, 'ec-ec-base': 86.6,
    'spec-ec-base': 86.6,
    'mel256-ec-large': 261.6, 'mel256-ec-large_st-nopn': 261.6,
    'mel256-ec-small': 43.6,
    'BEATs_iter1': 90.0, 'BEATs_iter2': 90.0, 'BEATs_iter3': 90.0,
    'BEATs_iter3_finetuned_on_AS2M_cpt1': 90.0,
    'dasheng_base': 86.0, 'dasheng_base_ft-as': 86.0,
    'dasheng_06B': 600.0, 'dasheng_12B': 1200.0,
    'braindnn_kell2018_audioset': 114.114, 'braindnn_kell2018_word': 114.114,
    'braindnn_kell2018_speaker': 114.114, 'braindnn_kell2018_word_speaker_audioset': 114.114,
    'braindnn_resnet50_audioset': 27.075, 'braindnn_resnet50_word': 27.075,
    'braindnn_resnet50_speaker': 27.075, 'braindnn_resnet50_word_speaker_audioset': 27.075,
    'braindnn_ast': 87.0, 'braindnn_vggish': 62.0, 'braindnn_s2t': 162.95,
    'braindnn_wav2vec2': 95.0, 'braindnn_sepformer': 26.0, 'braindnn_deepspeech': 38.076096,
    'braindnn_zerospeech': 7.982664, 'braindnn_dcase2020': 4.573711, 'braindnn_metricgan': 1.895514,
}

# Multi-variant model families for One-Model-Per-Family (OMPF) robustness analysis (Table 1, Annex G)
SUBSAMPLE_FAMILIES = ['BEATs', 'EnCodecMAE', 'Dasheng', 'CNN9 (Kell2018)', 'ResNet50']


def model_family(m: str) -> str:
    if 'BEATs' in m:
        return 'BEATs'
    if '-ec-' in m or m.startswith('ec-ec') or m.startswith('spec-ec'):
        return 'EnCodecMAE'
    if 'dasheng' in m:
        return 'Dasheng'
    if 'kell2018' in m:
        return 'CNN9 (Kell2018)'
    if 'resnet50' in m:
        return 'ResNet50'
    return 'Others'


def get_cneuromod_window(model: str) -> float:
    """Default causal context window (seconds) used in CNeuroMod last-TR extraction."""
    if '-ec-' in model or model.startswith('ec-ec') or model.startswith('spec-ec'):
        return 4.0
    if 'kell2018' in model or 'resnet50' in model:
        return 2.0
    if 'spectemp' in model:
        return 1.49
    return 10.0


# HEAREval downstream tasks & primary metrics
downstream_scores = {
    'esc50-v2.0.0-full': 'test_top1_acc',
    'fsd50k-v1.0-full': 'test_mAP',
    'nsynth_pitch-v2.2.3-50h': 'test_pitch_acc',
    'speech_commands-v0.0.2-full': 'test_top1_acc',
    'tfds_crema_d-1.0.0-full': 'test_top1_acc',
    'tfds_gtzan-1.0.0-full': 'test_top1_acc',
}


def assign_color(x: str, segment_cochdnn: bool = True) -> str:
    if '-ec-' in x or x.startswith('ec-ec') or x.startswith('spec-ec'):
        return '#4c4c9b'
    if 'braindnn' in x:
        if ('kell2018' in x) and segment_cochdnn:
            return '#f542f5'
        if ('resnet50' in x) and segment_cochdnn:
            return '#f542a7'
        if 'spectemp' in x:
            return '#000000'
        return '#bc8f8f'
    if 'dasheng' in x:
        return '#009999'
    if 'BEATs' in x:
        return '#e69d00'
    return '#bc8f8f'


def assign_color_by_domain(x: str) -> str:
    if ('fma' in x) or ('music' in x):
        return '#5e02c7'
    if x in [
        'mel256-ec-base-ll', 'braindnn_sepformer', 'braindnn_metricgan',
        'braindnn_wav2vec2', 'braindnn_deepspeech', 'braindnn_zerospeech', 'braindnn_s2t',
    ]:
        return '#f542f5'
    if ('word' in x) or ('speaker' in x):
        return '#f542f5'
    return '#4287f5'


legend_names = {
    'EnCodecMAE': '#4c4c9b',
    'CochCNN9': '#f542f5',
    'CochResNet50': '#f542a7',
    'Dasheng': '#009999',
    'BEATs': '#e69d00',
    'Others': '#bc8f8f',
}

model_to_color = {k: assign_color(k) for k in layer_map}
domain_to_color = {k: assign_color_by_domain(k) for k in layer_map}
unique_labels = {
    'braindnn_ast': 'AST',
    'braindnn_vggish': 'VGGish',
    'braindnn_dcase2020': 'DCASE2020',
    'braindnn_sepformer': 'SepFormer',
    'braindnn_metricgan': 'MetricGAN',
    'braindnn_wav2vec2': 'Wav2Vec2',
    'braindnn_s2t': 'S2T',
    'braindnn_zerospeech': 'ZeroSpeech',
    'braindnn_deepspeech': 'DeepSpeech',
    'braindnn_spectemp_filters': 'SpectroTemporal',
}
