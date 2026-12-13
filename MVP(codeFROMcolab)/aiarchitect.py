import os, math, json, time, random, subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
import pretty_midi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.signal import resample_poly
from scipy.optimize import linear_sum_assignment
from tqdm.auto import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

if "MANIFEST" not in globals():
    with open(f"{CONFIG['data_dir']}/manifest_v2.json", "r") as f:
        MANIFEST = json.load(f)

GROUP13_TO_6 = {0: 0, 1: 0, 2: 0, 3: 1, 4: 2, 5: 3, 6: 3, 10: 3, 11: 3, 7: 4, 8: 4, 9: 4, 12: 5}
G6_NAMES = ["piano", "guitar", "bass", "strings", "brass", "drums"]
G6_GM_PROG = [0, 25, 33, 48, 65, 0]
NUM_GROUPS = 6

TF_CFG = {
    "sr": 16000,
    "chunk_sec": 5.0,
    "hop_length": 320,
    "n_frames": 250,
    "n_semitones": 96,
    "bins_per_semi": 3,
    "n_pitches": 88,
    "d_model": 80,
    "n_heads": 4,
    "n_blocks": 4,
    "dropout": 0.1,
    "batch_size": 4,
    "epochs": 25,
    "steps_per_epoch": 200,
    "lr": 1.2e-3,
    "ckpt_path": f"{CONFIG['ckpt_dir']}/notsai_v2_tfconformer_best.pt",
    "onnx_path": f"{CONFIG['export_dir']}/notsai_v2_tfconformer.onnx",
}

def build_semitone_filterbank(sr, n_fft, midi_min=21, n_semitones=96, bins_per_semi=3):
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    df = sr / n_fft
    n_bins = n_semitones * bins_per_semi
    midi_grid = midi_min + np.arange(n_bins) / float(bins_per_semi)
    center_freqs = 440.0 * (2.0 ** ((midi_grid - 69.0) / 12.0))
    fb = np.zeros((n_bins, n_freqs), dtype=np.float32)
    for i, fc in enumerate(center_freqs):
        bw = max(fc * (2.0 ** (1.0 / (bins_per_semi * 12.0)) - 1.0) * 1.5, df * 1.5)
        tri = np.maximum(0.0, 1.0 - np.abs(fft_freqs - fc) / bw)
        s = tri.sum()
        if s > 1e-8:
            fb[i] = tri / s
    return torch.from_numpy(fb)

class MultiResSemitoneFrontend(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.hop = cfg["hop_length"]
        self.n_frames = cfg["n_frames"]
        self.register_buffer("win_hi", torch.hann_window(2048), persistent=False)
        self.register_buffer("win_lo", torch.hann_window(512), persistent=False)
        self.register_buffer("fb_hi", build_semitone_filterbank(cfg["sr"], 2048, 21, cfg["n_semitones"], cfg["bins_per_semi"]), persistent=False)
        self.register_buffer("fb_lo", build_semitone_filterbank(cfg["sr"], 512, 21, cfg["n_semitones"], cfg["bins_per_semi"]), persistent=False)

    @torch.no_grad()
    def forward(self, wav):
        w = wav.float()
        mag_hi = torch.stft(w, 2048, self.hop, window=self.win_hi, return_complex=True).abs()[:, :, :self.n_frames]
        mag_lo = torch.stft(w, 512, self.hop, window=self.win_lo, return_complex=True).abs()[:, :, :self.n_frames]
        s_hi = torch.log1p(torch.matmul(self.fb_hi, mag_hi) * 10.0)
        s_lo = torch.log1p(torch.matmul(self.fb_lo, mag_lo) * 10.0)
        x = torch.stack([s_hi, s_lo], dim=1)
        if x.shape[-1] < self.n_frames:
            x = F.pad(x, (0, self.n_frames - x.shape[-1]))
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True).clamp(min=1e-5)
        return (x - mean) / std

class RMSNorm2D(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight

class RoPE1D(nn.Module):
    def __init__(self, head_dim, max_len=512):
        super().__init__()
        inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len).float()
        emb = torch.cat([torch.outer(t, inv), torch.outer(t, inv)], dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def apply_rotary(self, q, k):
        S = q.shape[2]
        c = self.cos[:S].to(q.dtype)[None, None, :, :]
        s = self.sin[:S].to(q.dtype)[None, None, :, :]
        d = q.shape[-1] // 2
        q_rot = torch.cat([-q[..., d:], q[..., :d]], dim=-1)
        k_rot = torch.cat([-k[..., d:], k[..., :d]], dim=-1)
        return q * c + q_rot * s, k * c + k_rot * s

class MHSA(nn.Module):
    def __init__(self, dim, n_heads, dropout=0.1, use_rope=False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout
        self.rope = RoPE1D(self.head_dim, max_len=512) if use_rope else None
        self.use_sdpa = True

    def forward(self, x):
        B, S, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        if self.rope is not None:
            q, k = self.rope.apply_rotary(q, k)
        if self.use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            out = torch.matmul(F.softmax(scores, dim=-1), v)
        return self.proj(out.transpose(1, 2).contiguous().view(B, S, D))

class AxialTFConformerBlock(nn.Module):
    def __init__(self, dim, n_heads, dropout=0.1):
        super().__init__()
        self.f_norm1 = RMSNorm2D(dim)
        self.f_attn = MHSA(dim, n_heads, dropout, use_rope=False)
        self.f_norm2 = RMSNorm2D(dim)
        self.f_ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))

        self.t_conv_norm = RMSNorm2D(dim)
        self.t_pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.t_dw = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.t_gn = nn.GroupNorm(4, dim)
        self.t_pw2 = nn.Conv1d(dim, dim, kernel_size=1)

        self.t_norm1 = RMSNorm2D(dim)
        self.t_attn = MHSA(dim, n_heads, dropout, use_rope=True)
        self.t_norm2 = RMSNorm2D(dim)
        self.t_ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))

    def forward(self, x):
        B, C, F_dim, T = x.shape
        xf = x.permute(0, 3, 2, 1).reshape(B * T, F_dim, C)
        xf = xf + self.f_attn(self.f_norm1(xf))
        xf = xf + self.f_ffn(self.f_norm2(xf))
        x = xf.view(B, T, F_dim, C).permute(0, 3, 2, 1)

        xt = x.permute(0, 2, 3, 1).reshape(B * F_dim, T, C)
        c_in = self.t_conv_norm(xt).transpose(1, 2)
        c_a, c_b = self.t_pw1(c_in).chunk(2, dim=1)
        c_h = F.silu(self.t_gn(self.t_dw(c_a * torch.sigmoid(c_b))))
        xt = xt + self.t_pw2(c_h).transpose(1, 2)
        xt = xt + self.t_attn(self.t_norm1(xt))
        xt = xt + self.t_ffn(self.t_norm2(xt))
        return xt.view(B, F_dim, T, C).permute(0, 3, 1, 2)

class NotsAITFConformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C = cfg["d_model"]
        self.n_pitches = cfg["n_pitches"]
        self.stem_in = nn.Sequential(nn.Conv2d(2, 48, kernel_size=(5, 3), padding=(2, 1)), nn.GroupNorm(6, 48), nn.GELU())
        self.harm_local = nn.Conv2d(48, 48, kernel_size=(3, 3), padding=(1, 1))
        self.harm_octave = nn.Conv2d(48, 48, kernel_size=(3, 3), padding=(36, 1), dilation=(36, 1))
        self.harm_norm = nn.GroupNorm(6, 48)
        self.down_freq = nn.Sequential(nn.Conv2d(48, C, kernel_size=(5, 3), stride=(3, 1), padding=(2, 1)), nn.GroupNorm(4, C), nn.GELU())
        self.freq_pos = nn.Parameter(torch.randn(1, C, cfg["n_semitones"], 1) * 0.02)
        self.blocks = nn.ModuleList([AxialTFConformerBlock(C, cfg["n_heads"], cfg["dropout"]) for _ in range(cfg["n_blocks"])])
        self.any_onset = nn.Conv2d(C, 1, kernel_size=1)
        self.any_frame = nn.Conv2d(C, 1, kernel_size=1)
        self.inst_onset = nn.Conv2d(C, NUM_GROUPS, kernel_size=1)
        self.inst_frame = nn.Conv2d(C + NUM_GROUPS, NUM_GROUPS, kernel_size=1)
        self.inst_vel = nn.Conv2d(C + NUM_GROUPS, NUM_GROUPS, kernel_size=1)

    def forward(self, feat):
        h = self.stem_in(feat)
        h = h + F.gelu(self.harm_norm(self.harm_local(h) + self.harm_octave(h)))
        x = self.down_freq(h) + self.freq_pos
        for blk in self.blocks:
            x = blk(x)
        p = x[:, :, :self.n_pitches, :]
        a_on = self.any_onset(p)
        a_fr = self.any_frame(p)
        i_on = self.inst_onset(p)
        p_cond = torch.cat([p, torch.sigmoid(i_on).detach()], dim=1)
        i_fr = self.inst_frame(p_cond)
        i_vel = torch.sigmoid(self.inst_vel(p_cond))
        return a_on, a_fr, i_on, i_fr, i_vel

    def set_sdpa(self, enabled):
        for blk in self.blocks:
            blk.f_attn.use_sdpa = enabled
            blk.t_attn.use_sdpa = enabled

class BalancedRollDataset(Dataset):
    def __init__(self, tracks, stems, vocals, cfg, is_train=True, virtual_len=1600):
        self.tracks = tracks
        self.stems = stems
        self.vocals = vocals
        self.cfg = cfg
        self.is_train = is_train
        self.virtual_len = virtual_len
        self.sr = cfg["sr"]
        self.chunk_sec = cfg["chunk_sec"]
        self.chunk_samples = int(self.sr * self.chunk_sec)
        self.fps = cfg["sr"] / cfg["hop_length"]
        self.p_cross_mix = 0.0
        self.p_vocal_noise = 0.0
        self.p_stem_dropout = 0.35
        self.by_source = {}
        for tr in tracks:
            self.by_source.setdefault(tr.get("source", "other"), []).append(tr)
        self.sources = list(self.by_source.keys())

    def __len__(self):
        return self.virtual_len if self.is_train else max(48, len(self.tracks) * 2)

    def _pick_window(self, duration, rng):
        mx = max(0.0, duration - self.chunk_sec - 0.1)
        return rng.uniform(0.0, mx) if mx > 0 else 0.0

    def __getitem__(self, idx):
        rng = random if self.is_train else random.Random(idx + 2026)
        if self.is_train:
            tr = rng.choice(self.by_source[rng.choice(self.sources)])
        else:
            tr = self.tracks[idx % len(self.tracks)]
        win_s = self._pick_window(tr["duration"], rng)

        if self.is_train and "stems" in tr and len(tr["stems"]) > 1 and rng.random() < self.p_stem_dropout:
            chosen = rng.sample(tr["stems"], rng.randint(1, len(tr["stems"])))
            wav = np.zeros(self.chunk_samples, dtype=np.float32)
            notes = []
            for st in chosen:
                wav += rng.uniform(0.6, 1.2) * read_audio_slice(st["audio"], win_s, self.chunk_sec, self.sr)
                notes.extend(st["notes"])
        else:
            wav = read_audio_slice(tr["audio"], win_s, self.chunk_sec, self.sr)
            notes = list(tr["notes"])

        local_notes = []
        for s, e, p, v, g in notes:
            if e > win_s and s < win_s + self.chunk_sec and 21 <= p <= 108:
                local_notes.append([s - win_s, e - win_s, int(p), int(v), GROUP13_TO_6.get(int(g), 0)])

        if self.is_train and self.stems and rng.random() < self.p_cross_mix:
            extra = rng.choice(self.stems)
            ex_s = self._pick_window(extra["duration"], rng)
            wav = wav + rng.uniform(0.45, 0.95) * read_audio_slice(extra["audio"], ex_s, self.chunk_sec, self.sr)
            for s, e, p, v, g in extra["notes"]:
                if e > ex_s and s < ex_s + self.chunk_sec and 21 <= p <= 108:
                    local_notes.append([s - ex_s, e - ex_s, int(p), int(v), GROUP13_TO_6.get(int(g), 0)])

        if self.is_train and self.vocals and rng.random() < self.p_vocal_noise:
            voc = rng.choice(self.vocals)
            v_s = self._pick_window(voc["duration"], rng)
            wav = wav + rng.uniform(0.25, 0.75) * read_audio_slice(voc["audio"], v_s, self.chunk_sec, self.sr)

        if self.is_train and rng.random() < 0.25:
            wav = wav + np.random.randn(self.chunk_samples).astype(np.float32) * rng.uniform(0.001, 0.008)

        peak = np.max(np.abs(wav))
        if peak > 1e-4:
            wav = (wav / peak) * (rng.uniform(0.55, 0.98) if self.is_train else 0.9)

        T = self.cfg["n_frames"]
        any_on = np.zeros((1, 88, T), dtype=np.float32)
        any_fr = np.zeros((1, 88, T), dtype=np.float32)
        inst_on = np.zeros((NUM_GROUPS, 88, T), dtype=np.float32)
        inst_fr = np.zeros((NUM_GROUPS, 88, T), dtype=np.float32)
        inst_vel = np.zeros((NUM_GROUPS, 88, T), dtype=np.float32)
        vel_mask = np.zeros((NUM_GROUPS, 88, T), dtype=np.float32)

        valid_ref_notes = []
        for s, e, p, v, g6 in local_notes:
            p_idx = p - 21
            f_s = int(round(s * self.fps))
            f_e = int(round(e * self.fps))
            if 0 <= f_s < T:
                valid_ref_notes.append([s, min(self.chunk_sec, e), p, v, g6])
                any_on[0, p_idx, f_s] = 1.0
                inst_on[g6, p_idx, f_s] = 1.0
                if f_s - 1 >= 0:
                    any_on[0, p_idx, f_s - 1] = max(any_on[0, p_idx, f_s - 1], 0.5)
                    inst_on[g6, p_idx, f_s - 1] = max(inst_on[g6, p_idx, f_s - 1], 0.5)
                if f_s + 1 < T:
                    any_on[0, p_idx, f_s + 1] = max(any_on[0, p_idx, f_s + 1], 0.5)
                    inst_on[g6, p_idx, f_s + 1] = max(inst_on[g6, p_idx, f_s + 1], 0.5)
                inst_vel[g6, p_idx, f_s] = v / 127.0
                vel_mask[g6, p_idx, f_s] = 1.0
            f0 = max(0, f_s)
            f1 = min(T, f_s + 3) if g6 == 5 else min(T, max(f_s + 1, f_e))
            if f1 > f0:
                any_fr[0, p_idx, f0:f1] = 1.0
                inst_fr[g6, p_idx, f0:f1] = 1.0

        return (
            torch.from_numpy(wav),
            torch.from_numpy(any_on), torch.from_numpy(any_fr),
            torch.from_numpy(inst_on), torch.from_numpy(inst_fr),
            torch.from_numpy(inst_vel), torch.from_numpy(vel_mask),
            valid_ref_notes
        )

def collate_roll(batch):
    cols = list(zip(*batch))
    return tuple(torch.stack(c, dim=0) for c in cols[:-1]) + (cols[-1],)

TF_FRONTEND = MultiResSemitoneFrontend(TF_CFG).to(DEVICE)
TF_MODEL = NotsAITFConformer(TF_CFG).to(DEVICE)
print(f"[model] params: {sum(p.numel() for p in TF_MODEL.parameters())/1e6:.2f}m")