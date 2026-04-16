# -*- coding: utf-8 -*-
"""
SVD + 无Patch全注意力 训练 v2
==============================
- 自适应 batch size (填满 8GB 显存)
- CSI 指标 (SVD→像素空间重建, 阈值同 NowcastNet)
- TensorBoard 日志
- 输出格式参考 NowcastNet

按日期划分:
  Train: 2017-06-13 ~ 2017-08-15
  Val:   2017-08-15 ~ 2017-09-15
  Test:  2017-09-15 ~ 2017-10-15

3 个配置:
  ① d=15 nopatch d128 4L
  ② d=15 nopatch d128 8L
  ③ d=40 nopatch d64  4L
"""

import math, os, time, gc, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset, DataLoader
import h5py
from datetime import datetime

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

SEVIR_DIR = r"C:\Users\97290\Desktop\datasets\sevir\data\vil\2017"

TRAIN_START = datetime(2017, 6, 13)
TRAIN_END   = datetime(2017, 8, 15)
VAL_START   = datetime(2017, 8, 15)
VAL_END     = datetime(2017, 9, 15)
TEST_START  = datetime(2017, 9, 15)
TEST_END    = datetime(2017, 10, 15)

# VIL 阈值 (kg/m²), 对应 NowcastNet 的像素阈值
VIL_THRESHOLDS = {
    '16px':  16 * 47.0 / 255.0,   # ~2.95
    '74px':  74 * 47.0 / 255.0,   # ~13.64
    '133px': 133 * 47.0 / 255.0,  # ~24.53
    '181px': 181 * 47.0 / 255.0,  # ~33.37
    '219px': 219 * 47.0 / 255.0,  # ~40.38
}

# ============================================================
# 数据加载 (同 v1)
# ============================================================

def parse_event_date(event_id: str) -> datetime:
    if event_id.startswith('R'):
        yy = int(event_id[1:3])
        mm = int(event_id[3:5])
        dd = int(event_id[5:7])
        return datetime(2000 + yy, mm, dd)
    return None


def get_split_indices():
    h5_files = sorted([os.path.join(SEVIR_DIR, f) for f in os.listdir(SEVIR_DIR) if f.endswith('.h5')])
    file_indices = {}
    for fp in h5_files:
        fname = os.path.basename(fp)
        if 'STORMEVENTS' in fname:
            continue
        with h5py.File(fp, 'r') as f:
            ids = [x.decode() if isinstance(x, bytes) else x for x in f['id'][:]]
        split_idx = {'train': [], 'val': [], 'test': []}
        for i, eid in enumerate(ids):
            dt = parse_event_date(eid)
            if dt is None:
                continue
            if TRAIN_START <= dt < TRAIN_END:
                split_idx['train'].append(i)
            elif VAL_START <= dt < VAL_END:
                split_idx['val'].append(i)
            elif TEST_START <= dt < TEST_END:
                split_idx['test'].append(i)
        if any(split_idx.values()):
            file_indices[fp] = split_idx
            for k, v in split_idx.items():
                if v:
                    print(f"    {fname} -> {k}: {len(v)} events")
    return file_indices


def load_split_frames_chunked(file_indices, split_name):
    all_frames = []
    for fp, splits in file_indices.items():
        indices = splits[split_name]
        if not indices:
            continue
        with h5py.File(fp, 'r') as f:
            vil = f['vil']
            for i in indices:
                raw = vil[i, :, :, :]
                frames = raw.astype(np.float32) * (47.0 / 255.0)
                frames = frames.transpose(2, 0, 1)
                all_frames.append(frames)
                if len(all_frames) * 49 >= 2000:
                    break
            if len(all_frames) * 49 >= 2000:
                break
    if all_frames:
        return np.concatenate(all_frames, axis=0)
    return np.zeros((0, 384, 384), dtype=np.float32)


def load_and_project(file_indices, split_name, Vt_basis, rank):
    V = Vt_basis[:rank].T
    all_coeffs = []
    n_events = 0
    for fp, splits in file_indices.items():
        indices = splits[split_name]
        if not indices:
            continue
        with h5py.File(fp, 'r') as f:
            vil = f['vil']
            for i in indices:
                raw = vil[i, :, :, :]
                frames = raw.astype(np.float32) * (47.0 / 255.0)
                frames = frames.transpose(2, 0, 1)
                coeffs = np.einsum('nhw,wr->nhr', frames, V)
                all_coeffs.append(coeffs.astype(np.float32))
                n_events += 1
                del raw, frames
    if all_coeffs:
        result = np.concatenate(all_coeffs, axis=0)
        print(f"    {split_name} d={rank}: {n_events} events -> {result.shape[0]} frames -> {result.shape}")
        return result
    return np.zeros((0, 384, rank), dtype=np.float32)


def compute_svd_basis(frames, max_rank=50):
    N, H, W = frames.shape
    n_samples = min(30000, N * H)
    mat = frames.reshape(N * H, W).astype(np.float32)
    idx = np.random.RandomState(42).choice(mat.shape[0], n_samples, replace=False)
    _, S, Vt = np.linalg.svd(mat[idx], full_matrices=False)
    return Vt[:max_rank], S[:max_rank]


# ============================================================
# Dataset
# ============================================================

class SVDVILDataset(Dataset):
    def __init__(self, svd_coeffs, in_len=12, out_len=12, stride=6):
        self.in_len = in_len
        self.out_len = out_len
        self.seq_len = in_len + out_len
        self.samples = []
        N = svd_coeffs.shape[0]
        for start in range(0, N - self.seq_len + 1, stride):
            self.samples.append(svd_coeffs[start:start + self.seq_len])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = self.samples[idx]
        x = torch.from_numpy(seq[:self.in_len]).float()
        y = torch.from_numpy(seq[self.in_len:]).float()
        return x, y


# ============================================================
# 模型
# ============================================================

class SimpleBlock(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

    def forward(self, x):
        B, N, D = x.shape
        xn = self.norm1(x)
        qkv = self.qkv(xn).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        o = o.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(o)
        x = x + self.mlp(self.norm2(x))
        return x


class NoPatchTransformer(nn.Module):
    def __init__(self, in_len=12, out_len=12, spatial=384, rank=15,
                 d_model=128, num_layers=4, num_heads=4):
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        self.spatial = spatial
        self.rank = rank
        self.d_model = d_model
        self.N_in = in_len * spatial * rank
        self.N_out = out_len * spatial * rank

        self.embed = nn.Linear(1, d_model)
        self.embed_norm = nn.LayerNorm(d_model)
        self.pos_enc_in = nn.Parameter(torch.randn(1, self.N_in, d_model) * 0.02)
        self.pos_enc_out = nn.Parameter(torch.randn(1, self.N_out, d_model) * 0.02)
        self.output_queries = nn.Parameter(torch.randn(1, self.N_out, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            SimpleBlock(d_model, num_heads) for _ in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        B = x.shape[0]
        xt = x.reshape(B, self.N_in, 1)
        xt = self.embed_norm(self.embed(xt))
        xt = xt + self.pos_enc_in
        oq = self.output_queries.expand(B, -1, -1) + self.pos_enc_out
        tokens = torch.cat([xt, oq], dim=1)
        for blk in self.blocks:
            if self.training:
                tokens = checkpoint(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
        out = self.norm_out(tokens[:, self.N_in:, :])
        out = self.head(out)
        out = out.reshape(B, self.out_len, self.spatial, self.rank)
        return out


# ============================================================
# CSI 计算 (SVD → 像素空间重建)
# ============================================================

def compute_csi_metrics(pred_coeffs, target_coeffs, V_np, device):
    """pred/target: (B, T, 384, rank) tensor, V_np: (384, rank) numpy"""
    VT = torch.from_numpy(V_np.T.copy()).to(device=device, dtype=torch.float32)
    pred_px = torch.matmul(pred_coeffs.float(), VT).clamp(min=0)
    tgt_px = torch.matmul(target_coeffs.float(), VT).clamp(min=0)
    metrics = {}
    for name, th in VIL_THRESHOLDS.items():
        p = pred_px >= th
        t = tgt_px >= th
        tp = (p & t).sum().float()
        fp = (p & ~t).sum().float()
        fn = (~p & t).sum().float()
        metrics[f'csi_{name}'] = (tp / (tp + fp + fn + 1e-8)).item()
    metrics['mse'] = F.mse_loss(pred_px, tgt_px).item()
    metrics['mae'] = F.l1_loss(pred_px, tgt_px).item()
    return metrics


# ============================================================
# 自适应 Batch Size
# ============================================================

def find_max_batch_size(model, device, max_mem_gb=7.5):
    """试运行找到能填满 GPU 的最大 batch size (含 optimizer + backward)"""
    print(f"  自适应 batch size (目标 <= {max_mem_gb:.1f} GB)...")
    saved_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.train()

    in_shape = (model.in_len, model.spatial, model.rank)
    out_shape = (model.out_len, model.spatial, model.rank)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda')

    best_bs = 1
    for bs in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]:
        try:
            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.reset_peak_memory_stats()
            x = torch.randn(bs, *in_shape, device=device)
            y = torch.randn(bs, *out_shape, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x)
                loss = F.mse_loss(pred, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1024**3
            del x, y, pred, loss
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            gc.collect()
            if peak <= max_mem_gb:
                best_bs = bs
                print(f"    bs={bs:3d} -> {peak:.2f} GB  ok")
            else:
                print(f"    bs={bs:3d} -> {peak:.2f} GB  over")
                break
        except torch.cuda.OutOfMemoryError:
            print(f"    bs={bs:3d} -> OOM")
            torch.cuda.empty_cache()
            gc.collect()
            break

    del opt, scaler
    model.load_state_dict(saved_state)
    del saved_state
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    gc.collect()
    print(f"  -> batch size = {best_bs}")
    return best_bs


# ============================================================
# 训练 (参考 NowcastNet 输出格式)
# ============================================================

def train_one_config(config_name, model, train_loader, val_loader,
                     num_epochs, lr, save_prefix, V_matrix, writer,
                     global_step_offset=0):
    device = torch.device('cuda')
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    bs = train_loader.batch_size

    # ---- NowcastNet 风格 header ----
    print(f"\n{'=' * 70}")
    print(f"  {config_name}")
    print(f"  {model.in_len}in -> {model.out_len}out  |  384x{model.rank} SVD  |  bs={bs}")
    print(f"  d_model={model.d_model}  layers={len(model.blocks)}  "
          f"heads={model.blocks[0].num_heads}  params={n_params:.2f}M")
    print(f"  LR={lr}  epochs={num_epochs}  loss=MSE+L1")
    print(f"  train: {len(train_loader.dataset)} samples ({len(train_loader)} batches)")
    print(f"  val:   {len(val_loader.dataset)} samples ({len(val_loader)} batches)")
    print(f"  output: {save_prefix}")
    print(f"{'=' * 70}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = num_epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler('cuda')

    best_val_loss = float('inf')
    best_val_csi = {}
    global_step = global_step_offset
    total_fwd = 0.0
    total_bwd = 0.0
    total_batches = 0

    # 每 epoch 打印 ~20 行
    print_every = max(1, len(train_loader) // 20)

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_mse = 0.0
        epoch_l1 = 0.0
        epoch_steps = 0
        t_epoch = time.time()

        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x)
                loss_mse = F.mse_loss(pred, y)
                loss_l1 = F.l1_loss(pred, y)
                loss = loss_mse + loss_l1
            torch.cuda.synchronize()
            t_fwd = time.perf_counter() - t0

            t1 = time.perf_counter()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            torch.cuda.synchronize()
            t_bwd = time.perf_counter() - t1

            epoch_loss += loss.item()
            epoch_mse += loss_mse.item()
            epoch_l1 += loss_l1.item()
            epoch_steps += 1
            total_fwd += t_fwd
            total_bwd += t_bwd
            total_batches += 1
            global_step += 1

            # TensorBoard
            if writer is not None:
                writer.add_scalar(f'{config_name}/train/loss', loss.item(), global_step)
                writer.add_scalar(f'{config_name}/train/mse', loss_mse.item(), global_step)
                writer.add_scalar(f'{config_name}/train/l1', loss_l1.item(), global_step)
                writer.add_scalar(f'{config_name}/train/grad_norm', gnorm, global_step)
                writer.add_scalar(f'{config_name}/train/lr', scheduler.get_last_lr()[0], global_step)

            mem = torch.cuda.max_memory_allocated() / 1024**2
            if batch_idx % print_every == 0 or batch_idx == len(train_loader) - 1:
                throughput = bs / (t_fwd + t_bwd)
                print(f"  [E{epoch+1} B{batch_idx:4d}/{len(train_loader)}] "
                      f"loss={loss.item():.4f} (mse={loss_mse.item():.4f} l1={loss_l1.item():.4f}) "
                      f"fwd={t_fwd*1000:.0f}ms bwd={t_bwd*1000:.0f}ms "
                      f"gnorm={gnorm:.3f} {throughput:.1f}samp/s mem={mem:.0f}MB")

        avg_train = epoch_loss / max(epoch_steps, 1)

        # ---- Validation (CSI 在像素空间) ----
        model.eval()
        val_loss_sum = 0.0
        csi_accum = {}
        val_n = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    pred = model(x)
                    loss_mse = F.mse_loss(pred, y)
                    loss_l1 = F.l1_loss(pred, y)
                csi = compute_csi_metrics(pred, y, V_matrix, device)
                for k, v in csi.items():
                    csi_accum[k] = csi_accum.get(k, 0.0) + v
                val_loss_sum += (loss_mse + loss_l1).item()
                val_n += 1

        avg_val = val_loss_sum / max(val_n, 1)
        avg_csi = {k: v / max(val_n, 1) for k, v in csi_accum.items()}

        # TensorBoard val
        if writer is not None:
            writer.add_scalar(f'{config_name}/val/loss', avg_val, global_step)
            writer.add_scalar(f'{config_name}/val/mse_pixel', avg_csi.get('mse', 0), global_step)
            writer.add_scalar(f'{config_name}/val/mae_pixel', avg_csi.get('mae', 0), global_step)
            for th_name in VIL_THRESHOLDS:
                writer.add_scalar(f'{config_name}/val/csi_{th_name}',
                                  avg_csi.get(f'csi_{th_name}', 0), global_step)

        # Checkpoint
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_val_csi = avg_csi.copy()
            torch.save(model.state_dict(), f"{save_prefix}_best.pt")

        t_ep = time.time() - t_epoch
        avg_fwd = total_fwd / max(total_batches, 1) * 1000
        avg_bwd = total_bwd / max(total_batches, 1) * 1000

        # NowcastNet 风格 epoch summary
        csi_str = "  ".join(f"csi_{n}={avg_csi.get(f'csi_{n}', 0):.4f}"
                            for n in ['16px', '74px', '133px', '181px', '219px'])
        print(f"\n  [Epoch {epoch+1}/{num_epochs}] train/loss={avg_train:.4f}  val/loss={avg_val:.4f}")
        print(f"    val/mse={avg_csi.get('mse',0):.4f}  val/mae={avg_csi.get('mae',0):.4f}")
        print(f"    {csi_str}")
        print(f"    fwd={avg_fwd:.0f}ms  bwd={avg_bwd:.0f}ms  "
              f"time={t_ep:.1f}s  lr={scheduler.get_last_lr()[0]:.2e}\n")

    # Save last
    torch.save(model.state_dict(), f"{save_prefix}_last.pt")

    peak_mem = torch.cuda.max_memory_allocated() / 1024**2
    summary = {
        'config': config_name,
        'batch_size': bs,
        'n_params_M': round(n_params, 2),
        'avg_fwd_ms': round(total_fwd / max(total_batches, 1) * 1000, 1),
        'avg_bwd_ms': round(total_bwd / max(total_batches, 1) * 1000, 1),
        'peak_mem_MB': round(peak_mem, 0),
        'best_val_loss': round(best_val_loss, 4),
        'best_val_csi': {k: round(v, 4) for k, v in best_val_csi.items()},
    }

    print(f"  Best checkpoint: {save_prefix}_best.pt")
    print(f"  best_val={best_val_loss:.4f}  mse_px={best_val_csi.get('mse',0):.4f}  "
          f"csi_74={best_val_csi.get('csi_74px',0):.4f}  peak={peak_mem:.0f}MB")

    del optimizer, scheduler, scaler
    torch.cuda.empty_cache()
    gc.collect()
    return summary, global_step


# ============================================================
# Main
# ============================================================

def main():
    device = torch.device('cuda')
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM: {total_mem:.1f} GB")
    print(f"PyTorch: {torch.__version__}")

    out_dir = "runs_nopatch"
    os.makedirs(out_dir, exist_ok=True)

    writer = None
    if SummaryWriter is not None:
        writer = SummaryWriter(log_dir=os.path.join(out_dir, "tb_logs"))

    # 1. 扫描 event -> split
    print("\n=== 扫描 SEVIR event, 按日期划分 ===")
    file_indices = get_split_indices()

    # 2. SVD 基底
    print("\n=== 计算 SVD 基底 ===")
    t0 = time.time()
    sample_frames = load_split_frames_chunked(file_indices, 'train')
    print(f"  采样 {sample_frames.shape[0]} 帧, {time.time()-t0:.1f}s")

    Vt_basis, S_basis = compute_svd_basis(sample_frames, max_rank=50)
    del sample_frames
    gc.collect()
    energy = np.cumsum(S_basis**2) / np.sum(S_basis**2) * 100
    for d in [15, 40]:
        print(f"  d={d}: 累积能量 {energy[d-1]:.1f}%")

    # V 矩阵 (用于 CSI 重建: coeffs @ V.T -> 像素空间)
    V_matrices = {}
    for rank in [15, 40]:
        V_matrices[rank] = Vt_basis[:rank].T.copy()  # (384, rank)

    # 4. 配置
    configs = [
        {
            'name': 'd=15 nopatch d128 4L',
            'rank': 15, 'd_model': 128, 'num_layers': 4, 'num_heads': 4,
            'lr': 3e-4, 'num_epochs': 5,
        },
        {
            'name': 'd=15 nopatch d128 8L',
            'rank': 15, 'd_model': 128, 'num_layers': 8, 'num_heads': 4,
            'lr': 3e-4, 'num_epochs': 3,
        },
        {
            'name': 'd=40 nopatch d64 4L',
            'rank': 40, 'd_model': 64, 'num_layers': 4, 'num_heads': 4,
            'lr': 3e-4, 'num_epochs': 2,
        },
    ]

    all_results = []
    global_step = 0
    prev_rank = None  # 缓存同 rank 的数据, 避免重复加载
    train_ds = None
    val_ds = None

    for i, cfg in enumerate(configs):
        rank = cfg['rank']

        # 按需加载数据 (只加载 train + val, 释放上一个 rank)
        if rank != prev_rank:
            del train_ds, val_ds
            gc.collect()
            print(f"\n=== 加载 d={rank} 数据 (train + val) ===")
            for split_name in ['train', 'val']:
                t0 = time.time()
                coeffs = load_and_project(file_indices, split_name, Vt_basis, rank)
                ds = SVDVILDataset(coeffs, in_len=12, out_len=12, stride=6)
                print(f"    -> {len(ds)} samples, {time.time()-t0:.1f}s")
                if split_name == 'train':
                    train_ds = ds
                else:
                    val_ds = ds
                del coeffs
                gc.collect()
            prev_rank = rank

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        gc.collect()

        model = NoPatchTransformer(
            in_len=12, out_len=12, spatial=384, rank=rank,
            d_model=cfg['d_model'], num_layers=cfg['num_layers'],
            num_heads=cfg['num_heads'],
        ).to(device)

        # 固定 batch size = 3 (已测试: 3.62 GB, 4 会超 7.3 GB)
        bs = 3

        train_loader = DataLoader(
            train_ds, batch_size=bs, shuffle=True,
            num_workers=0, pin_memory=True, drop_last=True)
        val_loader = DataLoader(
            val_ds, batch_size=bs, shuffle=False,
            num_workers=0, pin_memory=True)

        save_prefix = os.path.join(out_dir, f"cfg{i+1}_d{rank}_nopatch")
        result, global_step = train_one_config(
            cfg['name'], model, train_loader, val_loader,
            cfg['num_epochs'], cfg['lr'], save_prefix,
            V_matrices[rank], writer, global_step,
        )
        all_results.append(result)
        del model
        torch.cuda.empty_cache()
        gc.collect()

    # 5. 汇总
    print(f"\n{'=' * 90}")
    print("  最终结果汇总")
    print(f"{'=' * 90}")
    hdr = (f"  {'Config':<26} {'BS':>3} {'Params':>8} {'Fwd':>7} {'Bwd':>7} "
           f"{'Mem':>7} {'ValLoss':>8} {'CSI_74':>7}")
    print(hdr)
    print("  " + "-" * 86)
    for r in all_results:
        csi74 = r.get('best_val_csi', {}).get('csi_74px', 0)
        print(f"  {r['config']:<26} {r['batch_size']:>3} {r['n_params_M']:>7.2f}M "
              f"{r['avg_fwd_ms']:>6.0f}ms {r['avg_bwd_ms']:>6.0f}ms "
              f"{r['peak_mem_MB']:>6.0f}MB {r['best_val_loss']:>8.4f} {csi74:>7.4f}")

    with open(os.path.join(out_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    if writer is not None:
        writer.close()
        print(f"\n  TensorBoard: tensorboard --logdir {out_dir}/tb_logs")

    print(f"  结果: {out_dir}/results.json")
    print("\n  训练完成！")


if __name__ == '__main__':
    main()
