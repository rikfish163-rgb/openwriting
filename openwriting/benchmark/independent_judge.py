"""Independent cross-architecture Style Judge trained STRICTLY on `judge_train` writers.

Strict anti-leakage guarantees (consensus Round 2):
1. Architecture is deliberately distinct (depthwise-separable ConvNeXt-style blocks +
   multi-scale spatial statistics pooling) from `ContentNormalizedStyleEncoder`.
2. Trained ONLY on `judge_train` writers, calibrated ONLY on `judge_calib` writers.
3. NEVER used as a generator loss, reward model, distillation target, or checkpoint selector
   on `Final-Test`!
4. Pre-validates real human same-writer vs different-writer EER & Top-1 on `judge_calib`
   before scoring any generative model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.data.hwdb_pairs import HWDBShardStore


class _ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(dim * 3)
        self.pw2 = nn.Conv2d(dim * 3, dim, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(dim)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        h = F.gelu(self.bn1(self.pw1(h)))
        h = self.bn2(self.pw2(h))
        return x + self.gamma * h


@dataclass
class JudgeConfig:
    dims: Tuple[int, int, int, int] = (48, 96, 160, 256)
    embed_dim: int = 256
    dropout: float = 0.10

    @classmethod
    def tiny(cls) -> "JudgeConfig":
        return cls(dims=(24, 48, 80, 128), embed_dim=128, dropout=0.05)

    @classmethod
    def full(cls) -> "JudgeConfig":
        return cls(dims=(48, 96, 160, 256), embed_dim=256, dropout=0.10)


class IndependentStyleJudge(nn.Module):
    """Independent per-glyph visual writer-style embedding extractor `phi(Y) in S^{D-1}`."""

    def __init__(self, config: Optional[JudgeConfig] = None) -> None:
        super().__init__()
        self.config = config or JudgeConfig.full()
        c0, c1, c2, c3 = self.config.dims

        self.stem = nn.Sequential(
            nn.Conv2d(1, c0, kernel_size=4, stride=2, padding=1, bias=False),  # 128 -> 64
            nn.BatchNorm2d(c0),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            _ConvNeXtBlock(c0),
            nn.Conv2d(c0, c1, kernel_size=2, stride=2, bias=False),  # 64 -> 32
            nn.BatchNorm2d(c1),
        )
        self.stage2 = nn.Sequential(
            _ConvNeXtBlock(c1),
            _ConvNeXtBlock(c1),
            nn.Conv2d(c1, c2, kernel_size=2, stride=2, bias=False),  # 32 -> 16
            nn.BatchNorm2d(c2),
        )
        self.stage3 = nn.Sequential(
            _ConvNeXtBlock(c2),
            _ConvNeXtBlock(c2),
            nn.Conv2d(c2, c3, kernel_size=2, stride=2, bias=False),  # 16 -> 8
            nn.BatchNorm2d(c3),
        )
        self.stage4 = nn.Sequential(
            _ConvNeXtBlock(c3),
            _ConvNeXtBlock(c3),
        )

        # Multi-scale mean + std pooling across stage2 (stroke edges/curves) and stage4 (structure)
        pool_dim = (c2 + c3) * 2
        self.head = nn.Sequential(
            nn.BatchNorm1d(pool_dim),
            nn.Dropout(self.config.dropout),
            nn.Linear(pool_dim, self.config.embed_dim, bias=False),
            nn.BatchNorm1d(self.config.embed_dim),
            nn.GELU(),
            nn.Linear(self.config.embed_dim, self.config.embed_dim, bias=False),
            nn.BatchNorm1d(self.config.embed_dim, affine=False),
        )

    @staticmethod
    def _mean_std_pool(feat: torch.Tensor) -> torch.Tensor:
        mean = feat.mean(dim=(2, 3))
        std = feat.flatten(2).std(dim=2, unbiased=False).clamp_min(1e-5)
        return torch.cat([mean, std], dim=-1)

    def forward(self, ink: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized style embeddings `[B, embed_dim]`."""
        x = ink * 2.0 - 1.0
        h0 = self.stem(x)
        h1 = self.stage1(h0)
        h2 = self.stage2(h1)
        h3 = self.stage3(h2)
        h4 = self.stage4(h3)
        pooled = torch.cat([self._mean_std_pool(h2), self._mean_std_pool(h4)], dim=-1)
        return F.normalize(self.head(pooled).float(), dim=-1)


@dataclass
class JudgeCalibrationReport:
    """Real-human calibration quality on `judge_calib` before evaluating any generator."""

    num_calib_writers: int
    same_writer_cos_mean: float
    diff_writer_cos_mean: float
    eer: float
    single_char_top1: float
    set20_top1: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def _compute_eer(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    if pos_scores.size == 0 or neg_scores.size == 0:
        return 0.5
    thresholds = np.quantile(np.concatenate([pos_scores, neg_scores]), np.linspace(0.0, 1.0, 201))
    best_gap = float("inf")
    best_eer = 0.5
    for th in thresholds:
        frr = float((pos_scores < th).mean())
        far = float((neg_scores >= th).mean())
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap = gap
            best_eer = 0.5 * (far + frr)
    return float(best_eer)


@torch.no_grad()
def calibrate_judge_on_real_writers(
    judge: IndependentStyleJudge,
    calib_store: HWDBShardStore,
    *,
    device: torch.device,
    max_chars_per_writer: int = 40,
    seed: int = 42,
) -> JudgeCalibrationReport:
    """Verify that the independent judge cleanly separates real unseen writers on `judge_calib`."""
    judge.eval()
    rng = np.random.default_rng(seed)

    writer_embs: List[np.ndarray] = []
    for w_idx in range(calib_store.num_writers):
        s_ids = list(calib_store.by_writer.get(w_idx, []))
        if len(s_ids) < 4:
            continue
        rng.shuffle(s_ids)
        chosen = s_ids[:max_chars_per_writer]
        imgs = np.stack([calib_store.get_image_float(s) for s in chosen], axis=0)[:, None, :, :]
        t = torch.from_numpy(imgs).to(device=device, dtype=torch.float32)
        emb = judge(t).cpu().numpy()  # [M, D]
        writer_embs.append(emb)

    n_w = len(writer_embs)
    if n_w < 2:
        return JudgeCalibrationReport(n_w, 0.0, 0.0, 0.5, 0.0, 0.0)

    # Split each writer's glyphs into half gallery / half query (disjoint characters!).
    gals = []
    q_single = []
    q_set = []
    pos_scores = []
    neg_scores = []
    for i, embs in enumerate(writer_embs):
        mid = max(1, len(embs) // 2)
        gal = embs[:mid]
        qry = embs[mid:]
        g_proto = gal.mean(axis=0)
        g_proto = g_proto / max(float(np.linalg.norm(g_proto)), 1e-8)
        gals.append(g_proto)

        q_proto = qry.mean(axis=0)
        q_proto = q_proto / max(float(np.linalg.norm(q_proto)), 1e-8)
        q_set.append((i, q_proto))
        for qv in qry:
            q_single.append((i, qv))
            pos_scores.append(float(np.dot(qv, g_proto)))

    gal_mat = np.stack(gals, axis=0)  # [W, D]
    single_hits = 0
    for wid, qv in q_single:
        sims = gal_mat @ qv
        if int(np.argmax(sims)) == wid:
            single_hits += 1
        for j in range(n_w):
            if j != wid:
                neg_scores.append(float(sims[j]))

    set_hits = 0
    for wid, qp in q_set:
        sims = gal_mat @ qp
        if int(np.argmax(sims)) == wid:
            set_hits += 1

    pos_arr = np.asarray(pos_scores, dtype=np.float32)
    neg_arr = np.asarray(neg_scores, dtype=np.float32)
    return JudgeCalibrationReport(
        num_calib_writers=n_w,
        same_writer_cos_mean=float(pos_arr.mean()),
        diff_writer_cos_mean=float(neg_arr.mean()),
        eer=_compute_eer(pos_arr, neg_arr),
        single_char_top1=float(single_hits) / float(max(len(q_single), 1)),
        set20_top1=float(set_hits) / float(max(len(q_set), 1)),
    )


def _supcon_loss(embs: torch.Tensor, labels: torch.Tensor, temp: float = 0.10) -> torch.Tensor:
    sim = (embs @ embs.T) / float(temp)
    bsz = embs.shape[0]
    eye = torch.eye(bsz, device=embs.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos_mask.sum(dim=1)
    valid = pos_cnt > 0
    if not bool(valid.any().item()):
        return embs.new_zeros(())
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_cnt.clamp_min(1).float()
    return (-mean_log_pos[valid]).mean()


def train_independent_judge(
    judge_train_store: HWDBShardStore,
    judge_calib_store: HWDBShardStore,
    *,
    config: Optional[JudgeConfig] = None,
    steps: int = 800,
    writers_per_batch: int = 12,
    chars_per_writer: int = 4,
    lr: float = 5e-4,
    device: torch.device = torch.device("cpu"),
    seed: int = 2027,
    save_path: Optional[Path] = None,
) -> Tuple[IndependentStyleJudge, JudgeCalibrationReport]:
    """Train a strictly isolated `IndependentStyleJudge` ONLY on `judge_train` writers."""
    if set(judge_train_store.writers) & set(judge_calib_store.writers):
        raise ValueError("Leakage detected between judge_train and judge_calib writers!")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    cfg = config or JudgeConfig.full()
    judge = IndependentStyleJudge(cfg).to(device)
    n_writers = judge_train_store.num_writers
    # Cosine-margin classifier head used ONLY during judge training
    cls_weight = nn.Parameter(F.normalize(torch.randn(n_writers, cfg.embed_dim, device=device), dim=-1))
    opt = torch.optim.AdamW(list(judge.parameters()) + [cls_weight], lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    eligible_writers = [
        w for w in range(n_writers) if len(judge_train_store.by_writer.get(w, [])) >= chars_per_writer
    ]
    k_w = min(writers_per_batch, len(eligible_writers))

    judge.train()
    all_chars = list(judge_train_store.pairable_chars)
    for step in range(1, steps + 1):
        chosen_w = rng.choice(eligible_writers, size=k_w, replace=False)
        imgs_b: List[np.ndarray] = []
        labels_b: List[int] = []
        # 50% content-matched hard-negative batches so judge learns writer style rather than char identity!
        use_matched_chars = bool(len(all_chars) >= chars_per_writer and (step % 2 == 0))
        shared_chars = (
            rng.choice(all_chars, size=chars_per_writer, replace=False).tolist()
            if use_matched_chars
            else None
        )
        for w_id in chosen_w:
            pool = judge_train_store.by_writer[int(w_id)]
            s_ids: List[int] = []
            if shared_chars is not None:
                for ch_i in shared_chars:
                    s_hit = judge_train_store.by_wc.get((int(w_id), int(ch_i)))
                    if s_hit is not None:
                        s_ids.append(int(s_hit))
            while len(s_ids) < chars_per_writer:
                s_cand = int(pool[int(rng.integers(0, len(pool)))])
                if s_cand not in s_ids or len(pool) <= len(s_ids):
                    s_ids.append(s_cand)
            for s in s_ids[:chars_per_writer]:
                imgs_b.append(judge_train_store.get_image_float(int(s)))
                labels_b.append(int(w_id))

        x = torch.from_numpy(np.stack(imgs_b, axis=0)[:, None, :, :]).to(device=device, dtype=torch.float32)
        y = torch.tensor(labels_b, device=device, dtype=torch.long)

        emb = judge(x)
        w_norm = F.normalize(cls_weight, dim=-1)
        logits = (emb @ w_norm.T) * 24.0
        # Additive cosine margin (CosFace s=24, m=0.30) + crisp SupCon (temp=0.07)
        one_hot = F.one_hot(y, num_classes=n_writers).to(logits.dtype)
        logits_m = logits - 24.0 * 0.30 * one_hot
        loss = F.cross_entropy(logits_m, y) + 0.5 * _supcon_loss(emb, y, temp=0.07)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 2.0)
        opt.step()
        sched.step()

    calib = calibrate_judge_on_real_writers(judge, judge_calib_store, device=device, seed=seed + 1)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(cfg),
                "state_dict": judge.state_dict(),
                "judge_train_writers": list(judge_train_store.writers),
                "judge_calib_writers": list(judge_calib_store.writers),
                "calibration": calib.to_dict(),
                "steps": steps,
            },
            save_path,
        )
    return judge, calib
