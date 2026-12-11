"""Fast GPU-batched causal last-TR (1.49 s) extractors for CNeuroMod Friends.

Handles:
1. EnCodecMAE models (4.0 s causal window matching native pretraining length,
   pooling the final 1.49 s TR).
2. The 8 BrainDNN models whose patched submodule hooks pool over the full
   input window unless intercepted directly (wav2vec2, s2t, zerospeech, vggish,
   metricgan, deepspeech, dcase2020, sepformer).
"""
import librosa
import numpy as np
import torch

from specs import layer_map

DEFAULT_WINDOW_LEN = 10.0
DEFAULT_HOP_LEN = 1.49
DEFAULT_POOL_SEG = 1.49


def build_causal_chunks(
    audio: np.ndarray,
    sr: int,
    window_len: float = DEFAULT_WINDOW_LEN,
    hop_len: float = DEFAULT_HOP_LEN,
    pool_seg: float = DEFAULT_POOL_SEG,
):
    """Build causal left-padded sliding windows stepped every hop_len seconds."""
    if audio.ndim > 1:
        audio = audio.squeeze()
    total_samples = len(audio)
    win_samples = int(round(window_len * sr))
    hop_samples = int(round(hop_len * sr))
    pool_samples = int(round(pool_seg * sr))
    num_hops = int(np.ceil(total_samples / hop_samples))
    chunks = []
    ratios = []
    for k in range(num_hops):
        target_start = int(round(k * hop_samples))
        if target_start >= total_samples:
            break
        target_end = min(total_samples, int(round((k + 1) * hop_samples)))
        win_start = max(0, target_end - win_samples)
        chunk = audio[win_start:target_end]
        if len(chunk) < win_samples:
            chunk = np.pad(chunk, (win_samples - len(chunk), 0), mode='constant')
        chunk_len = len(chunk)
        actual_pool_len = min(pool_samples, chunk_len)
        chunks.append(chunk.astype(np.float32, copy=False))
        ratios.append(((chunk_len - actual_pool_len) / chunk_len, 1.0))
    return chunks, ratios


def _slice_last_tr(arr: np.ndarray, time_axis: int, start_ratio: float):
    T = arr.shape[time_axis]
    s = max(0, min(T - 1, int(np.floor(start_ratio * T))))
    sl = [slice(None)] * arr.ndim
    sl[time_axis] = slice(s, T)
    return arr[tuple(sl)].mean(axis=time_axis)


@torch.no_grad()
def extract_encodecmae_episode(
    af,
    audio: np.ndarray,
    model_key: str,
    window_len: float = 4.0,
    hop_len: float = DEFAULT_HOP_LEN,
    pool_seg: float = DEFAULT_POOL_SEG,
    batch_size: int = 32,
):
    """Fast GPU-batched EnCodecMAE extraction with exact causal last-TR pooling."""
    ec_model = af._model._model
    sr = af.sr
    chunks_list, ratios = build_causal_chunks(audio, sr, window_len, hop_len, pool_seg)
    chunks = np.stack(chunks_list, axis=0)
    N = chunks.shape[0]
    chunk_size = int(sr * ec_model.processor._processors[0].max_length)
    start_ratio, end_ratio = ratios[0]

    all_batches = None
    for b0 in range(0, N, batch_size):
        b1 = min(N, b0 + batch_size)
        feats = ec_model.extract_features_from_array(
            chunks[b0:b1], layer='all', chunk_size=chunk_size, overlap=0, return_type='torch'
        )
        if feats.ndim == 3:
            feats = feats.unsqueeze(1)
        L, _, T_frames, D = feats.shape
        f_start = max(0, min(T_frames - 1, int(round(start_ratio * T_frames))))
        f_end = max(f_start + 1, min(T_frames, int(round(end_ratio * T_frames))))
        pooled = feats[:, :, f_start:f_end, :].mean(dim=2).cpu().numpy()
        if all_batches is None:
            all_batches = [np.empty((N, D), dtype=np.float32) for _ in range(L)]
        for li in range(L):
            all_batches[li][b0:b1] = pooled[li]

    keep = set(layer_map.get(model_key, []))
    out = {}
    for li, arr in enumerate(all_batches):
        k = f'{model_key}_{li}'
        if not keep or k in keep:
            out[k] = arr
    return out


@torch.no_grad()
def _extract_wav2vec2(af, chunks, start_ratio, batch_size=16):
    model, tok, dev = af._model._model, af._model._tokenizer, af.device
    expected = layer_map['braindnn_wav2vec2']
    out_lists = {k: [] for k in expected}
    for i in range(0, len(chunks), batch_size):
        inp = tok(chunks[i:i + batch_size], sampling_rate=af.sr, return_tensors='pt', padding=True).input_values.to(dev)
        hidden = model(inp)['hidden_states']
        for li, h in enumerate(hidden):
            k = 'Embedding' if li == 0 else f'Encoder_{li}'
            if k in out_lists:
                T = h.shape[1]
                s = max(0, min(T - 1, int(np.floor(start_ratio * T))))
                out_lists[k].append(h[:, s:, :].mean(dim=1).detach().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in out_lists.items()}


@torch.no_grad()
def _extract_s2t(af, chunks, start_ratio, batch_size=16):
    enc, proc, dev = af._model._model.model.encoder, af._model._processor, af.device
    expected = layer_map['braindnn_s2t']
    out_lists = {k: [] for k in expected}
    for i in range(0, len(chunks), batch_size):
        feats = proc(chunks[i:i + batch_size], sampling_rate=af.sr, return_tensors='pt').input_features.to(dev)
        hidden = enc(feats)['hidden_states']
        for li, h in enumerate(hidden):
            k = 'Embedding' if li == 0 else f'Encoder_{li}'
            if k in out_lists:
                T = h.shape[1]
                s = max(0, min(T - 1, int(np.floor(start_ratio * T))))
                out_lists[k].append(h[:, s:, :].mean(dim=1).detach().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in out_lists.items()}


@torch.no_grad()
def _extract_zerospeech(af, chunks, start_ratio, batch_size=32):
    wrapper, dev = af._model, af.device
    expected = layer_map['braindnn_zerospeech']
    out_lists = {k: [] for k in expected}
    fb = torch.from_numpy(librosa.filters.mel(sr=af.sr, n_fft=2048, n_mels=80, fmin=50).astype(np.float32)).to(dev)
    win = torch.zeros(2048, device=dev)
    win[(2048 - 400) // 2:(2048 - 400) // 2 + 400] = torch.from_numpy(
        librosa.filters.get_window('hann', 400, fftbins=True).astype(np.float32)
    ).to(dev)
    for i in range(0, len(chunks), batch_size):
        xt = torch.from_numpy(np.stack(chunks[i:i + batch_size], axis=0)).to(dev)
        max_abs = xt.abs().amax(dim=1, keepdim=True)
        xt = torch.where(max_abs > 0, xt / torch.clamp(max_abs, min=1e-12) * 0.999, xt)
        xp = torch.cat([xt[:, :1], xt[:, 1:] - 0.97 * xt[:, :-1]], dim=1)
        stft = torch.stft(xp, n_fft=2048, hop_length=160, win_length=2048,
                          window=win, center=True, pad_mode='constant', return_complex=True)
        db = 20.0 * torch.log10(torch.clamp(torch.matmul(fb, stft.abs()), min=1e-5))
        db = torch.maximum(db, db.amax(dim=(1, 2), keepdim=True) - 80.0)
        bt = db / 80.0 + 1.0
        wrapper.save_output.clear()
        wrapper._model.encode(bt)
        raw = wrapper.save_output.activations
        for k in expected:
            v = raw[k]
            T = v.shape[2]
            s = max(0, min(T - 1, int(np.floor(start_ratio * T))))
            out_lists[k].append(v[:, :, s:].mean(dim=2).detach().cpu().numpy())
        wrapper.save_output.clear()
    return {k: np.concatenate(v, axis=0) for k, v in out_lists.items()}


@torch.no_grad()
def _extract_vggish(af, chunks, start_ratio, pool_seg=DEFAULT_POOL_SEG):
    wrapper = af._model
    expected = layer_map['braindnn_vggish']
    relu_4d = {0, 1, 2, 3, 4, 5}
    tail_samples = int(round(1.92 * af.sr)) + 160
    out_lists = {k: [] for k in expected}
    for x in chunks:
        wrapper.save_output.clear()
        wrapper._model(x[-tail_samples:], af.sr)
        raw = wrapper.save_output.activations
        for k in expected:
            act = raw[k].detach().cpu().numpy()
            sr_vgg = max(0.0, (act.shape[0] * 0.96 - pool_seg) / (act.shape[0] * 0.96))
            if k.startswith('MaxPool2d') or (k.startswith('ReLU') and int(k.split('--')[1]) in relu_4d):
                act_r = np.moveaxis(act, 2, 1)
                act_2d = act_r.reshape(act_r.shape[0] * act_r.shape[1], -1)
                pooled = _slice_last_tr(act_2d, time_axis=0, start_ratio=sr_vgg)
            else:
                pooled = _slice_last_tr(act, time_axis=0, start_ratio=sr_vgg)
            out_lists[k].append(pooled)
        wrapper.save_output.clear()
    return {k: np.stack(v, axis=0) for k, v in out_lists.items()}


@torch.no_grad()
def _extract_metricgan(af, chunks, start_ratio, batch_size=32):
    wrapper, dev = af._model, af.device
    expected = layer_map['braindnn_metricgan']
    out_lists = {k: [] for k in expected}
    for i in range(0, len(chunks), batch_size):
        bt = torch.from_numpy(np.stack(chunks[i:i + batch_size], axis=0)).to(dev)
        wrapper.save_output.clear()
        wrapper._model.enhance_batch(bt, lengths=torch.ones(len(bt), device=dev))
        raw = wrapper.save_output.activations
        for k in expected:
            if k.startswith('Linear'):
                v = raw[k]
                T = v.shape[1]
                s = max(0, min(T - 1, int(np.floor(start_ratio * T))))
                out_lists[k].append(v[:, s:, :].mean(dim=1).detach().cpu().numpy())
            elif k.endswith('--l2--cell'):
                seq, _ = torch.nn.utils.rnn.pad_packed_sequence(raw[k.replace('--l2--cell', '--0')][0], batch_first=True)
                T = seq.shape[1]
                s = max(0, min(T - 1, int(np.floor(start_ratio * T))))
                out_lists[k].append(seq[:, s:, :].mean(dim=1).detach().cpu().numpy())
            elif k.endswith('--l1--cell'):
                c_all = raw[k.replace('--l1--cell', '--0')][1][1]
                out_lists[k].append(c_all[:2].permute(1, 0, 2).reshape(len(bt), -1).detach().cpu().numpy())
        wrapper.save_output.clear()
    return {k: np.concatenate(v, axis=0) for k, v in out_lists.items()}


@torch.no_grad()
def _extract_deepspeech(af, chunks, start_ratio):
    wrapper = af._model
    expected = layer_map['braindnn_deepspeech']
    out_lists = {k: [] for k in expected}
    for x in chunks:
        wrapper.save_output.clear()
        orig_detach = wrapper.save_output.detach_activations
        orig_clear = wrapper.save_output.clear
        wrapper.save_output.detach_activations = lambda *a, **kw: ({}, {})
        wrapper.save_output.clear = lambda: None
        try:
            wrapper(x)
            raw = wrapper.save_output.activations
            for k in expected:
                if k.startswith('Hardtanh'):
                    v = raw[k].detach().cpu().numpy()[0]
                    out_lists[k].append(_slice_last_tr(v.reshape(v.shape[0] * v.shape[1], v.shape[2]), 1, start_ratio))
                elif k.endswith('--cell'):
                    seq = raw[k[:-6]][0].data.detach().cpu().numpy()
                    out_lists[k].append(_slice_last_tr(seq, 0, start_ratio))
        finally:
            wrapper.save_output.detach_activations = orig_detach
            wrapper.save_output.clear = orig_clear
            wrapper.save_output.clear()
    return {k: np.stack(v, axis=0) for k, v in out_lists.items()}


@torch.no_grad()
def _extract_dcase2020(af, chunks, start_ratio, batch_size=32):
    wrapper, dev = af._model, af.device
    expected = layer_map['braindnn_dcase2020']
    out_lists = {k: [] for k in expected}
    fb = torch.from_numpy(
        librosa.filters.mel(sr=af.sr, n_fft=1024, n_mels=64, fmin=0.0, fmax=None, htk=False, norm=1).astype(np.float32)
    ).to(dev)
    win = torch.from_numpy(librosa.filters.get_window('hann', 1024, fftbins=True).astype(np.float32)).to(dev)
    eps = float(np.finfo(np.float32).eps)
    for i in range(0, len(chunks), batch_size):
        batch_np = np.stack(chunks[i:i + batch_size], axis=0)
        xt = torch.from_numpy(batch_np).to(dev)
        max_abs = xt.abs().amax(dim=1, keepdim=True)
        xt = torch.where(max_abs > 0, xt / torch.clamp(max_abs, min=1e-12), xt)
        stft = torch.stft(xt, n_fft=1024, hop_length=512, win_length=1024,
                          window=win, center=True, pad_mode='constant', return_complex=True)
        feats = torch.log(torch.matmul(fb, stft.abs()).transpose(1, 2) + eps)
        wrapper.save_output.clear()
        wrapper._model.forward(x=feats)
        raw = wrapper.save_output.activations
        B = len(batch_np)
        for k in expected:
            if k.startswith('GRU') and 'bidirectional=True' in k:
                seq = raw[k[:-8]][0]
                T = seq.shape[1]
                s = max(0, min(T - 1, int(np.floor(start_ratio * T))))
                out_lists[k].append(seq[:, s:, :].mean(dim=1).detach().cpu().numpy())
            elif k.startswith('GRU'):
                out_lists[k].append(raw[k[:-8]][1].permute(1, 0, 2).reshape(B, -1).detach().cpu().numpy())
            elif k.startswith('Linear'):
                out_lists[k].append(raw[k].mean(dim=1).detach().cpu().numpy())
        wrapper.save_output.clear()
    return {k: np.concatenate(v, axis=0) for k, v in out_lists.items()}


@torch.no_grad()
def _extract_sepformer(af, chunks, start_ratio, batch_size=8):
    wrapper, dev = af._model, af.device
    expected = layer_map['braindnn_sepformer']
    out_lists = {k: [] for k in expected}
    for i in range(0, len(chunks), batch_size):
        batch_np = np.stack(chunks[i:i + batch_size], axis=0).astype(np.float32)
        B = len(batch_np)
        xt = torch.from_numpy(batch_np).to(dev)
        wrapper.save_output.clear()
        with torch.amp.autocast('cuda', dtype=torch.float16):
            mix_w = wrapper._model.mods.encoder(xt)
            _ = wrapper._model.mods.masknet(mix_w)
        raw = wrapper.save_output.activations
        for k in expected:
            v = raw[k].float()
            if k.startswith('Conv1d'):
                T = v.shape[2]
                s = max(0, min(T - 1, int(np.floor(start_ratio * T))))
                out_lists[k].append(v[:, :, s:].mean(dim=2).detach().cpu().numpy())
            elif k.startswith('Linear'):
                if v.shape[0] == 250:
                    S = v.shape[1] // B
                    chunk_seq = v.reshape(250, B, S, -1).mean(dim=0)
                else:
                    S = v.shape[0]
                    K = v.shape[1] // B
                    chunk_seq = v.reshape(S, B, K, -1).mean(dim=2).permute(1, 0, 2)
                s = max(0, min(S - 1, int(np.floor(start_ratio * S))))
                out_lists[k].append(chunk_seq[:, s:, :].mean(dim=1).detach().cpu().numpy())
        wrapper.save_output.clear()
    return {k: np.concatenate(v, axis=0) for k, v in out_lists.items()}


BRAINDNN_LASTTR_DISPATCH = {
    'braindnn_wav2vec2': _extract_wav2vec2,
    'braindnn_s2t': _extract_s2t,
    'braindnn_zerospeech': _extract_zerospeech,
    'braindnn_vggish': _extract_vggish,
    'braindnn_metricgan': _extract_metricgan,
    'braindnn_deepspeech': _extract_deepspeech,
    'braindnn_dcase2020': _extract_dcase2020,
    'braindnn_sepformer': _extract_sepformer,
}


def extract_braindnn_lasttr_episode(
    af,
    model_name: str,
    audio: np.ndarray,
    window_len: float = DEFAULT_WINDOW_LEN,
    hop_len: float = DEFAULT_HOP_LEN,
    pool_seg: float = DEFAULT_POOL_SEG,
):
    chunks, ratios = build_causal_chunks(audio, af.sr, window_len, hop_len, pool_seg)
    start_ratio = ratios[0][0]
    fn = BRAINDNN_LASTTR_DISPATCH[model_name]
    if model_name == 'braindnn_vggish':
        return fn(af, chunks, start_ratio, pool_seg=pool_seg)
    return fn(af, chunks, start_ratio)
