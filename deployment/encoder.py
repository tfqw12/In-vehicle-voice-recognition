"""Tensor-only audio encoder adapter. Length bookkeeping is performed on the host."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class PackedAudioLayout:
    valid_indices: np.ndarray
    attention_bias: np.ndarray
    token_lengths: list[int]
    window_lengths: list[int]


def prepare_layout(feature_mask, chunk_size=100, inference_window=800):
    mask = np.asarray(feature_mask)
    if mask.ndim != 2 or mask.shape[1] % chunk_size:
        raise ValueError('Mask must have shape [batch, padded_frames], with padded_frames divisible by chunk_size.')
    if not np.isin(mask, [0, 1]).all():
        raise ValueError('The feature mask must be binary.')
    if np.any(np.diff(mask.astype(np.int64), axis=1) > 0):
        raise ValueError('Each feature mask must have a valid prefix followed by padding.')
    frame_lengths = mask.sum(axis=-1).astype(np.int64)
    if np.any(frame_lengths <= 0):
        raise ValueError('At least one valid mel frame per sample is required.')
    chunk_lengths = mask.reshape(-1, chunk_size).sum(-1).astype(np.int64)
    post_lengths = (chunk_lengths + 7) // 8
    steps = (chunk_size + 7) // 8
    valid = np.flatnonzero((np.arange(steps)[None, :] < post_lengths[:, None]).reshape(-1)).astype(np.int64)
    tokens = post_lengths.reshape(mask.shape[0], -1).sum(-1)
    # Match the upstream get_audio_cu_seqlens, including its short-input convention.
    window_size = int(post_lengths.max()) * (inference_window // chunk_size)
    if window_size <= 0:
        raise ValueError('Inference window must contain at least one chunk.')
    windows = []
    labels = []
    for token_count in tokens:
        for start in range(0, int(token_count), window_size):
            length = min(window_size, int(token_count) - start)
            labels.extend([len(windows)] * length)
            windows.append(length)
    labels = np.asarray(labels)
    bias = np.where(labels[:, None] == labels[None, :], 0.0, -10000.0).astype(np.float32)[None, None]
    return PackedAudioLayout(valid, np.ascontiguousarray(bias), tokens.tolist(), windows)


class ExportableAudioEncoder(nn.Module):
    """Reuse trained weights and replace Python-packed attention with a tensor mask.

    For inference with dropout=0, masking different windows is mathematically
    equivalent to the upstream per-window loop. The dense attention matrix costs
    O(total_tokens**2), so this first implementation targets short bounded chunks.
    """
    def __init__(self, tower, projector):
        super().__init__()
        self.tower = tower
        self.projector = projector
        self.chunk_size = tower.n_window * 2
        self.num_mel_bins = tower.config.num_mel_bins

    def forward(self, input_features, valid_indices, attention_bias):
        batch, _, frames = input_features.shape
        chunks = input_features.reshape(batch, self.num_mel_bins, frames // self.chunk_size, self.chunk_size)
        chunks = chunks.permute(0, 2, 1, 3).reshape(-1, 1, self.num_mel_bins, self.chunk_size)
        x = F.gelu(self.tower.conv2d1(chunks))
        x = F.gelu(self.tower.conv2d2(x))
        x = F.gelu(self.tower.conv2d3(x))
        count, channels, bins, steps = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().reshape(count, steps, channels * bins)
        x = self.tower.conv_out(x)
        x = x + self.tower.positional_embedding.positional_embedding[:steps].to(x.dtype)
        x = torch.index_select(x.reshape(-1, x.shape[-1]), 0, valid_indices)
        length = x.shape[0]
        for layer in self.tower.layers:
            residual = x
            normalized = layer.self_attn_layer_norm(x)
            attention = layer.self_attn
            heads = attention.num_heads
            q = attention.q_proj(normalized).reshape(length, heads, attention.head_dim).permute(1, 0, 2).unsqueeze(0)
            k = attention.k_proj(normalized).reshape(length, heads, attention.head_dim).permute(1, 0, 2).unsqueeze(0)
            v = attention.v_proj(normalized).reshape(length, heads, attention.head_dim).permute(1, 0, 2).unsqueeze(0)
            scores = torch.matmul(q, k.transpose(-1, -2)) * attention.scaling
            scores = scores + attention_bias.to(scores.dtype)
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attended = torch.matmul(weights, v).transpose(1, 2).reshape(length, -1)
            x = residual + attention.out_proj(attended)
            residual = x
            x = layer.final_layer_norm(x)
            x = layer.fc2(layer.activation_fn(layer.fc1(x))) + residual
            if x.dtype == torch.float16:
                bound = torch.finfo(torch.float16).max - 1000
                x = torch.clamp(x, -bound, bound)
        return self.projector(self.tower.ln_post(x))


def compare_arrays(reference, candidate):
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f'Shape mismatch {a.shape} vs {b.shape}')
    delta = a - b
    norm_a = max(float(np.linalg.norm(a)), 1e-12)
    norm_b = max(float(np.linalg.norm(b)), 1e-12)
    return dict(shape=list(a.shape), max_abs=float(np.abs(delta).max()),
                mean_abs=float(np.abs(delta).mean()), rel_l2=float(np.linalg.norm(delta) / norm_a),
                cosine=float(np.dot(a.ravel(), b.ravel()) / (norm_a * norm_b)),
                finite=bool(np.isfinite(b).all()))
