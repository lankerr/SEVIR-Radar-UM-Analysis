# -*- coding: utf-8 -*-
"""
续训脚本: 加载 config ① epoch 1 的 checkpoint, 继续跑 epoch 2-10
===================================================================
只跑 d=15 nopatch d128 4L, 加载 runs_lite/cfg1_d15_nopatch_last.pt
训练完 10 epoch 后在 test split 上计算 CSI
"""

import sys, os, time, gc, json
sys.stdout.reconfigure(line_buffering=True)
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import h5py
from datetime import datetime

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ============================================================
# 路径 & 常量
# ============================================================
SEVIR_DIR   = r"C:\Users\97290\Desktop\datasets\sevir"
CATALOG_CSV = os.path.join(SEVIR_DIR, "CATALOG.csv")
DATA_DIR    = os.path.join(SEVIR_DIR, "data")

TRAIN_START = datetime(2017, 6, 13)
TRAIN_END   = datetime(2017, 8, 15)
VAL_END     = datetime(2017, 9, 15)
TEST_END    = datetime(2017, 10, 15)

IN_LEN  = 12
OUT_LEN = 12

VIL_THRESHOLDS = {
    '16px':  16 * 47.0 / 255.0,
    '74px':  74 * 47.0 / 255.0,
    '133px': 133 * 47.0 / 255.0,
    '181px': 181 * 47.0 / 255.0,
    '219px': 219 * 47.0 / 255.0,
}

# ============================================================
# 续训参数
# ============================================================
RESUME_CKPT = r"runs_lite\cfg1_d15_nopatch_last.pt"
START_EPOCH = 4      # 已完成 epoch 1-3
TOTAL_EPOCHS = 10    # 目标跑到 epoch 10
RANK = 15
D_MODEL = 128
NUM_LAYERS = 4
NUM_HEADS = 4
LR = 3e-4
BS = 1
CONFIG_NAME = "d=15 nopatch d128 4L"


# ============================================================
# CATALOG 划分
# ============================================================
def load_catalog_splits():
    cat = pd.read_csv(CATALOG_CSV)
    vil = cat[cat['img_type'] == 'vil'].copy()
    vil['time_utc'] = pd.to_datetime(vil['time_utc'])
    result = {}
    for name, start, end in [
        ('train', TRAIN_START, TRAIN_END),
        ('val',   TRAIN_END,   VAL_END),
        ('test',  VAL_END,     TEST_END),
    ]:
        sub = vil[(vil['time_utc'] >= start) & (vil['time_utc'] < end)]
        events = [(os.path.join(DATA_DIR, row['file_name']), int(row['file_index']))
                  for _, row in sub.iterrows()]
        result[name] = events
        print(f"  {name}: {len(events)} events")
    return result


# ============================================================
# SVD 基底
# ============================================================
def compute_svd_basis(train_events, max_rank=50, max_frames=2000):
    evts = list(train_events)
    np.random.RandomState(42).shuffle(evts)
    frames = []
    for h5_path, fidx in evts:
        if not os.path.exists(h5_path):
            continue
        with h5py.File(h5_path, 'r') as f:
            for t_idx in [0, 24, 48]:
                raw = f['vil'][fidx, :, :, t_idx].astype(np.float32) * (47.0 / 255.0)
                frames.append(raw)
        if len(frames) >= max_frames:
            break
    frames = np.stack(frames[:max_frames])
    print(f"  采样 {frames.shape[0]} 帧")
    N, H, W = frames.shape
    mat = frames.reshape(N * H, W).astype(np.float32)
    n_samples = min(30000, mat.shape[0])
    idx = np.random.RandomState(42).choice(mat.shape[0], n_samples, replace=False)
    _, S, Vt = np.linalg.svd(mat[idx], full_matrices=False)
    return Vt[:max_rank], S[:max_rank]


# ============================================================
# Dataset
# ============================================================
class LazyEventSVDDataset(Dataset):
    def __init__(self, event_list, V, in_len=12, out_len=12):
        self.events = event_list
        self.V = V
        self.in_len = in_len
        self.out_len = out_len
        self.total_frames = in_len + out_len
        self._h5_cache = {}

    def _get_h5(self, path):
        if path not in self._h5_cache:
            self._h5_cache[path] = h5py.File(path, 'r')
        return self._h5_cache[path]

    def __len__(self):
        return len(self.events)

    def __getitem__(self, idx):
        h5_path, fidx = self.events[idx]
        f = self._get_h5(h5_path)
        raw = f['vil'][fidx, :, :, :self.total_frames]
        frames = raw.astype(np.float32) * (47.0 / 255.0)
        frames = frames.transpose(2, 0, 1)
        coeffs = np.einsum('nhw,wr->nhr', frames, self.V)
        x = torch.from_numpy(coeffs[:self.in_len].copy()).float()
        y = torch.from_numpy(coeffs[self.in_len:].copy()).float()
        return x, y

    def __del__(self):
        for f in self._h5_cache.values():
            try: f.close()
            except: pass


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
            nn.Linear(d_model, d_model * 4), nn.GELU(),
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
        self.blocks = nn.ModuleList([SimpleBlock(d_model, num_heads) for _ in range(num_layers)])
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
# CSI
# ============================================================
def compute_csi_metrics(pred_coeffs, target_coeffs, V_np, device):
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
# Main
# ============================================================
def main():
    device = torch.device('cuda')
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"PyTorch: {torch.__version__}")

    out_dir = "runs_lite"
    os.makedirs(out_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(out_dir, "tb_logs")) if SummaryWriter else None

    # 1. CATALOG
    print("\n=== CATALOG 日期划分 ===")
    splits = load_catalog_splits()

    # 2. SVD 基底
    print("\n=== 计算 SVD 基底 ===")
    t0 = time.time()
    Vt_basis, S_basis = compute_svd_basis(splits['train'], max_rank=50, max_frames=2000)
    energy = np.cumsum(S_basis**2) / np.sum(S_basis**2) * 100
    print(f"  d={RANK}: 累积能量 {energy[RANK-1]:.1f}%")
    print(f"  SVD 耗时 {time.time()-t0:.1f}s")
    V = Vt_basis[:RANK].T.copy()  # (384, rank)

    # 3. Dataset
    train_ds = LazyEventSVDDataset(splits['train'], V, IN_LEN, OUT_LEN)
    val_ds   = LazyEventSVDDataset(splits['val'],   V, IN_LEN, OUT_LEN)
    test_ds  = LazyEventSVDDataset(splits['test'],  V, IN_LEN, OUT_LEN)

    train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BS, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                             num_workers=0, pin_memory=True)

    # 4. 模型 + 加载 checkpoint
    model = NoPatchTransformer(
        in_len=IN_LEN, out_len=OUT_LEN, spatial=384, rank=RANK,
        d_model=D_MODEL, num_layers=NUM_LAYERS, num_heads=NUM_HEADS,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    save_prefix = os.path.join(out_dir, "cfg1_d15_nopatch")

    # 加载上一次的权重
    ckpt_path = RESUME_CKPT
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"\n  ✓ 已加载 checkpoint: {ckpt_path}")
    else:
        print(f"\n  ✗ 未找到 checkpoint: {ckpt_path}, 从头开始训练")

    remaining_epochs = TOTAL_EPOCHS - (START_EPOCH - 1)
    print(f"\n{'=' * 70}")
    print(f"  {CONFIG_NAME}  (续训 epoch {START_EPOCH}-{TOTAL_EPOCHS})")
    print(f"  {IN_LEN}in -> {OUT_LEN}out  |  384x{RANK} SVD  |  bs={BS}")
    print(f"  d_model={D_MODEL}  layers={NUM_LAYERS}  heads={NUM_HEADS}  params={n_params:.2f}M")
    print(f"  LR={LR}  remaining_epochs={remaining_epochs}  loss=MSE+L1")
    print(f"  train: {len(train_ds)} samples ({len(train_loader)} batches)")
    print(f"  val:   {len(val_ds)} samples ({len(val_loader)} batches)")
    print(f"{'=' * 70}")

    # 5. Optimizer + Scheduler (从头初始化, 但模型权重已加载)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = remaining_epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=LR * 0.01)
    scaler = torch.amp.GradScaler('cuda')

    best_val_loss = float('inf')
    global_step = (START_EPOCH - 1) * len(train_loader)  # 从 epoch 1 之后开始计

    # 6. 训练 epoch 2 ~ 10
    for epoch_idx in range(remaining_epochs):
        epoch_num = START_EPOCH + epoch_idx  # 显示为 2,3,...,10

        # ---- Train ----
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0
        # 诊断统计
        diag_losses = []
        diag_gnorms = []
        diag_clipped = 0  # gnorm > clip_value 的次数

        pbar = tqdm(train_loader, desc=f"Epoch {epoch_num}/{TOTAL_EPOCHS} [train]",
                    ncols=120, leave=True)
        for batch_idx, (x, y) in enumerate(pbar):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x)
                loss_mse = F.mse_loss(pred, y)
                loss_l1 = F.l1_loss(pred, y)
                loss = loss_mse + loss_l1

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            cur_loss = loss.item()
            epoch_loss += cur_loss
            epoch_steps += 1
            global_step += 1
            diag_losses.append(cur_loss)
            diag_gnorms.append(gnorm)
            if gnorm > 1.0:
                diag_clipped += 1

            mem = torch.cuda.max_memory_allocated() / 1024**2
            pbar.set_postfix_str(
                f"loss={loss.item():.4f} mse={loss_mse.item():.4f} "
                f"l1={loss_l1.item():.4f} gnorm={gnorm:.2f} "
                f"lr={scheduler.get_last_lr()[0]:.1e} mem={mem:.0f}MB"
            )

            if writer is not None:
                writer.add_scalar(f'{CONFIG_NAME}/train/loss', loss.item(), global_step)
                writer.add_scalar(f'{CONFIG_NAME}/train/mse', loss_mse.item(), global_step)
                writer.add_scalar(f'{CONFIG_NAME}/train/lr', scheduler.get_last_lr()[0], global_step)

        pbar.close()
        avg_train = epoch_loss / max(epoch_steps, 1)

        # ---- 每 epoch 梯度/损失诊断报告 ----
        dl = np.array(diag_losses)
        dg = np.array(diag_gnorms)
        clip_pct = diag_clipped / max(epoch_steps, 1) * 100
        print(f"\n  ┌─ Epoch {epoch_num} 诊断 ─────────────────────────────────")
        print(f"  │ loss: mean={dl.mean():.2f}  median={np.median(dl):.2f}  "
              f"std={dl.std():.2f}  min={dl.min():.2f}  max={dl.max():.2f}")
        print(f"  │ loss 分位: p25={np.percentile(dl,25):.2f}  "
              f"p75={np.percentile(dl,75):.2f}  p95={np.percentile(dl,95):.2f}  "
              f"p99={np.percentile(dl,99):.2f}")
        print(f"  │ gnorm: mean={dg.mean():.2f}  median={np.median(dg):.2f}  "
              f"std={dg.std():.2f}  min={dg.min():.2f}  max={dg.max():.2f}")
        print(f"  │ gnorm 分位: p25={np.percentile(dg,25):.2f}  "
              f"p75={np.percentile(dg,75):.2f}  p95={np.percentile(dg,95):.2f}  "
              f"p99={np.percentile(dg,99):.2f}")
        print(f"  │ 梯度截断率: {clip_pct:.1f}% ({diag_clipped}/{epoch_steps})")
        print(f"  │ loss>1000 比例: {(dl>1000).sum()}/{epoch_steps} "
              f"({(dl>1000).sum()/epoch_steps*100:.1f}%)")
        print(f"  │ loss<10 比例: {(dl<10).sum()}/{epoch_steps} "
              f"({(dl<10).sum()/epoch_steps*100:.1f}%)")
        print(f"  └──────────────────────────────────────────────")

        if writer is not None:
            writer.add_scalar(f'{CONFIG_NAME}/diag/loss_mean', dl.mean(), epoch_num)
            writer.add_scalar(f'{CONFIG_NAME}/diag/loss_median', np.median(dl), epoch_num)
            writer.add_scalar(f'{CONFIG_NAME}/diag/loss_std', dl.std(), epoch_num)
            writer.add_scalar(f'{CONFIG_NAME}/diag/gnorm_mean', dg.mean(), epoch_num)
            writer.add_scalar(f'{CONFIG_NAME}/diag/gnorm_median', np.median(dg), epoch_num)
            writer.add_scalar(f'{CONFIG_NAME}/diag/clip_pct', clip_pct, epoch_num)

        # ---- Validation (只算 loss) ----
        model.eval()
        val_loss_sum = 0.0
        val_n = 0

        pbar_val = tqdm(val_loader, desc=f"Epoch {epoch_num}/{TOTAL_EPOCHS} [val]  ",
                        ncols=120, leave=True)
        with torch.no_grad():
            for x, y in pbar_val:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    pred = model(x)
                    loss_mse = F.mse_loss(pred, y)
                    loss_l1 = F.l1_loss(pred, y)
                val_loss_sum += (loss_mse + loss_l1).item()
                val_n += 1
                pbar_val.set_postfix_str(f"val_loss={(val_loss_sum/val_n):.4f}")
        pbar_val.close()

        avg_val = val_loss_sum / max(val_n, 1)

        if writer is not None:
            writer.add_scalar(f'{CONFIG_NAME}/val/loss', avg_val, global_step)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), f"{save_prefix}_best.pt")

        # 每个 epoch 也保存 last
        torch.save(model.state_dict(), f"{save_prefix}_last.pt")

        print(f"  >>> Epoch {epoch_num}: train_loss={avg_train:.4f}  "
              f"val_loss={avg_val:.4f}  best_val={best_val_loss:.4f}")

    # 7. Test CSI
    print(f"\n{'=' * 70}")
    print(f"  推理评估 (test split, {len(test_ds)} events)")
    print(f"{'=' * 70}")

    # 加载 best checkpoint
    best_path = f"{save_prefix}_best.pt"
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        print(f"  加载 best: {best_path}")

    model.eval()
    csi_accum = {}
    n = 0
    pbar = tqdm(test_loader, desc="[test] CSI", ncols=120, leave=True)
    with torch.no_grad():
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x)
            csi = compute_csi_metrics(pred, y, V, device)
            for k, v in csi.items():
                csi_accum[k] = csi_accum.get(k, 0.0) + v
            n += 1
            cur_csi74 = csi_accum.get('csi_74px', 0) / n
            pbar.set_postfix_str(f"csi_74={cur_csi74:.4f}")
    pbar.close()

    avg_csi = {k: round(v / max(n, 1), 4) for k, v in csi_accum.items()}

    if writer is not None:
        for k, v in avg_csi.items():
            writer.add_scalar(f'{CONFIG_NAME}/test/{k}', v, global_step)

    csi_str = "  ".join(f"csi_{t}={avg_csi.get(f'csi_{t}', 0):.4f}"
                        for t in ['16px', '74px', '133px', '181px', '219px'])
    print(f"\n  Test Results:")
    print(f"    mse={avg_csi.get('mse',0):.4f}  mae={avg_csi.get('mae',0):.4f}")
    print(f"    {csi_str}")

    # 保存结果
    peak_mem = torch.cuda.max_memory_allocated() / 1024**2
    result = {
        'config': CONFIG_NAME,
        'total_epochs': TOTAL_EPOCHS,
        'batch_size': BS,
        'n_params_M': round(n_params, 2),
        'peak_mem_MB': round(peak_mem, 0),
        'best_val_loss': round(best_val_loss, 4),
        'test_csi': avg_csi,
    }
    with open(os.path.join(out_dir, 'results_resume.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if writer:
        writer.close()
        print(f"\n  TensorBoard: tensorboard --logdir {out_dir}/tb_logs")
    print(f"  结果: {out_dir}/results_resume.json")
    print(f"  peak={peak_mem:.0f}MB")
    print("\n  训练完成！")


if __name__ == '__main__':
    main()
