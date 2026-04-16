# -*- coding: utf-8 -*-
"""
SVD + 无Patch全注意力 训练 (LITE 划分, v2)
==========================================
改进:
  - tqdm 进度条 (模仿 PL/NowcastNet 风格, bar 上显示 loss/lr/mem)
  - 按需 HDF5 加载 (模仿 NowcastNet __getitem__), 不预加载到内存
  - CSI 仅在最终推理 (test split) 时计算, 训练/验证阶段只算 loss
  - CATALOG.csv 按日期划分 event (同 SEVIR LITE)
  - 每个 event = 1 sample (前12帧→后12帧)

日期划分:
  Train: 2017-06-13 ~ 2017-08-15
  Val:   2017-08-15 ~ 2017-09-15
  Test:  2017-09-15 ~ 2017-10-15

3 个配置:
  ① d=15 nopatch d128 4L
  ② d=15 nopatch d128 8L
  ③ d=40 nopatch d64  4L
"""

import sys, math, os, time, gc, json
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
# CATALOG 按日期划分 → event 索引表
# ============================================================
def load_catalog_splits():
    """返回 {split: list of (h5_path, file_index)}"""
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
        events = []
        for _, row in sub.iterrows():
            h5_path = os.path.join(DATA_DIR, row['file_name'])
            events.append((h5_path, int(row['file_index'])))
        result[name] = events
        print(f"  {name}: {len(events)} events")
    return result


# ============================================================
# SVD 基底 (从 train 采样)
# ============================================================
def compute_svd_basis(train_events, max_rank=50, max_frames=2000):
    np.random.RandomState(42).shuffle(train_events)
    frames = []
    for h5_path, fidx in train_events:
        if not os.path.exists(h5_path):
            continue
        with h5py.File(h5_path, 'r') as f:
            raw = f['vil'][fidx]  # (384, 384, 49)
        raw = raw.astype(np.float32) * (47.0 / 255.0)
        for t_idx in [0, 24, 48]:
            frames.append(raw[:, :, t_idx])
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
# Dataset: 按需 HDF5 读取 + SVD 投影 (模仿 NowcastNet __getitem__)
# ============================================================
class LazyEventSVDDataset(Dataset):
    """
    不预加载, 在 __getitem__ 时从 HDF5 读取单个 event 并做 SVD 投影.
    event_list: list of (h5_path, file_index)
    V: (384, rank) numpy array
    """
    def __init__(self, event_list, V, in_len=12, out_len=12):
        self.events = event_list
        self.V = V
        self.in_len = in_len
        self.out_len = out_len
        self.total_frames = in_len + out_len
        # 缓存打开的 h5 文件句柄 (per-worker)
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
        raw = f['vil'][fidx, :, :, :self.total_frames]  # (384, 384, 24)
        frames = raw.astype(np.float32) * (47.0 / 255.0)
        frames = frames.transpose(2, 0, 1)  # (24, 384, 384)
        coeffs = np.einsum('nhw,wr->nhr', frames, self.V)  # (24, 384, rank)

        x = torch.from_numpy(coeffs[:self.in_len].copy()).float()
        y = torch.from_numpy(coeffs[self.in_len:].copy()).float()
        return x, y

    def __del__(self):
        for f in self._h5_cache.values():
            try:
                f.close()
            except Exception:
                pass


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
# CSI (SVD → 像素空间), 仅推理时使用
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
# 训练 (tqdm 进度条, NowcastNet/PL 风格)
# ============================================================
def train_one_config(config_name, model, train_loader, val_loader,
                     num_epochs, lr, save_prefix, writer,
                     global_step_offset=0):
    device = torch.device('cuda')
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    bs = train_loader.batch_size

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
    global_step = global_step_offset

    for epoch in range(num_epochs):
        # ---- Train ----
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [train]",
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

            epoch_loss += loss.item()
            epoch_steps += 1
            global_step += 1

            # tqdm postfix (模仿 PL prog_bar)
            mem = torch.cuda.max_memory_allocated() / 1024**2
            pbar.set_postfix_str(
                f"loss={loss.item():.4f} mse={loss_mse.item():.4f} "
                f"l1={loss_l1.item():.4f} gnorm={gnorm:.2f} "
                f"lr={scheduler.get_last_lr()[0]:.1e} mem={mem:.0f}MB"
            )

            # TensorBoard
            if writer is not None:
                writer.add_scalar(f'{config_name}/train/loss', loss.item(), global_step)
                writer.add_scalar(f'{config_name}/train/mse', loss_mse.item(), global_step)
                writer.add_scalar(f'{config_name}/train/lr', scheduler.get_last_lr()[0], global_step)

        pbar.close()
        avg_train = epoch_loss / max(epoch_steps, 1)

        # ---- Validation (只算 loss, 不算 CSI) ----
        model.eval()
        val_loss_sum = 0.0
        val_n = 0

        pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [val]  ",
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
            writer.add_scalar(f'{config_name}/val/loss', avg_val, global_step)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), f"{save_prefix}_best.pt")

        print(f"  >>> Epoch {epoch+1}: train_loss={avg_train:.4f}  val_loss={avg_val:.4f}  "
              f"best_val={best_val_loss:.4f}")

    # Save last
    torch.save(model.state_dict(), f"{save_prefix}_last.pt")
    peak_mem = torch.cuda.max_memory_allocated() / 1024**2

    summary = {
        'config': config_name,
        'batch_size': bs,
        'n_params_M': round(n_params, 2),
        'peak_mem_MB': round(peak_mem, 0),
        'best_val_loss': round(best_val_loss, 4),
    }
    print(f"  Saved: {save_prefix}_best.pt / _last.pt  |  peak={peak_mem:.0f}MB")

    del optimizer, scheduler, scaler
    torch.cuda.empty_cache(); gc.collect()
    return summary, global_step


# ============================================================
# 推理 + CSI 评估 (仅在全部训练完成后运行)
# ============================================================
def evaluate_on_test(model, test_loader, V_matrix, device, config_name, writer=None, step=0):
    """加载 best checkpoint, 在 test split 上计算 CSI"""
    model.eval()
    csi_accum = {}
    n = 0

    pbar = tqdm(test_loader, desc=f"[test] {config_name}", ncols=120, leave=True)
    with torch.no_grad():
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x)
            csi = compute_csi_metrics(pred, y, V_matrix, device)
            for k, v in csi.items():
                csi_accum[k] = csi_accum.get(k, 0.0) + v
            n += 1
            # tqdm 上显示当前 CSI
            cur_csi74 = csi_accum.get('csi_74px', 0) / n
            cur_mse = csi_accum.get('mse', 0) / n
            pbar.set_postfix_str(f"csi_74={cur_csi74:.4f} mse={cur_mse:.4f}")
    pbar.close()

    avg_csi = {k: round(v / max(n, 1), 4) for k, v in csi_accum.items()}

    if writer is not None:
        for k, v in avg_csi.items():
            writer.add_scalar(f'{config_name}/test/{k}', v, step)

    csi_str = "  ".join(f"csi_{t}={avg_csi.get(f'csi_{t}', 0):.4f}"
                        for t in ['16px', '74px', '133px', '181px', '219px'])
    print(f"  Test Results: mse={avg_csi.get('mse',0):.4f}  mae={avg_csi.get('mae',0):.4f}")
    print(f"  {csi_str}")
    return avg_csi


# ============================================================
# Main
# ============================================================
def main():
    device = torch.device('cuda')
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM: {total_mem:.1f} GB")
    print(f"PyTorch: {torch.__version__}")

    out_dir = "runs_lite"
    os.makedirs(out_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(out_dir, "tb_logs")) if SummaryWriter else None

    # 1. CATALOG 划分
    print("\n=== CATALOG 日期划分 ===")
    splits = load_catalog_splits()

    # 2. SVD 基底
    print("\n=== 计算 SVD 基底 ===")
    t0 = time.time()
    train_events = list(splits['train'])  # copy for shuffling
    Vt_basis, S_basis = compute_svd_basis(train_events, max_rank=50, max_frames=2000)
    energy = np.cumsum(S_basis**2) / np.sum(S_basis**2) * 100
    for d in [15, 40]:
        print(f"  d={d}: 累积能量 {energy[d-1]:.1f}%")
    print(f"  SVD 耗时 {time.time()-t0:.1f}s")

    V_matrices = {}
    for rank in [15, 40]:
        V_matrices[rank] = Vt_basis[:rank].T.copy()  # (384, rank)

    # 3. 配置
    configs = [
        {'name': 'd=15 nopatch d128 4L', 'rank': 15, 'd_model': 128,
         'num_layers': 4, 'num_heads': 4, 'lr': 3e-4, 'num_epochs': 1},
        {'name': 'd=15 nopatch d128 8L', 'rank': 15, 'd_model': 128,
         'num_layers': 8, 'num_heads': 4, 'lr': 3e-4, 'num_epochs': 1},
        {'name': 'd=40 nopatch d64 4L', 'rank': 40, 'd_model': 64,
         'num_layers': 4, 'num_heads': 4, 'lr': 3e-4, 'num_epochs': 1},
    ]

    all_results = []
    global_step = 0

    for i, cfg in enumerate(configs):
        rank = cfg['rank']
        V = V_matrices[rank]  # (384, rank) numpy

        # 按需 Dataset (不预加载到内存)
        train_ds = LazyEventSVDDataset(splits['train'], V, IN_LEN, OUT_LEN)
        val_ds   = LazyEventSVDDataset(splits['val'],   V, IN_LEN, OUT_LEN)

        bs = 1  # 138240 tokens 全注意力, bs=1 已占 ~1.2GB
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                                  num_workers=0, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                                num_workers=0, pin_memory=True)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache(); gc.collect()

        model = NoPatchTransformer(
            in_len=IN_LEN, out_len=OUT_LEN, spatial=384, rank=rank,
            d_model=cfg['d_model'], num_layers=cfg['num_layers'],
            num_heads=cfg['num_heads'],
        ).to(device)

        save_prefix = os.path.join(out_dir, f"cfg{i+1}_d{rank}_nopatch")
        result, global_step = train_one_config(
            cfg['name'], model, train_loader, val_loader,
            cfg['num_epochs'], cfg['lr'], save_prefix, writer, global_step,
        )
        all_results.append(result)
        del model, train_ds, val_ds, train_loader, val_loader
        torch.cuda.empty_cache(); gc.collect()

    # ============================================================
    # 推理阶段: 加载 best 权重, 在 test split 计算 CSI
    # ============================================================
    print(f"\n{'=' * 70}")
    print("  推理评估 (test split + CSI)")
    print(f"{'=' * 70}")

    for i, cfg in enumerate(configs):
        rank = cfg['rank']
        V = V_matrices[rank]
        test_ds = LazyEventSVDDataset(splits['test'], V, IN_LEN, OUT_LEN)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                                 num_workers=0, pin_memory=True)

        model = NoPatchTransformer(
            in_len=IN_LEN, out_len=OUT_LEN, spatial=384, rank=rank,
            d_model=cfg['d_model'], num_layers=cfg['num_layers'],
            num_heads=cfg['num_heads'],
        ).to(device)

        ckpt_path = os.path.join(out_dir, f"cfg{i+1}_d{rank}_nopatch_best.pt")
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            print(f"\n  Config {i+1}: {cfg['name']}  (loaded {ckpt_path})")
            test_csi = evaluate_on_test(model, test_loader, V, device,
                                        cfg['name'], writer, global_step)
            all_results[i]['test_csi'] = test_csi
        else:
            print(f"\n  Config {i+1}: {cfg['name']}  (no checkpoint found, skip)")

        del model, test_ds, test_loader
        torch.cuda.empty_cache(); gc.collect()

    # 汇总
    print(f"\n{'=' * 90}")
    print("  最终结果汇总")
    print(f"{'=' * 90}")
    hdr = f"  {'Config':<26} {'BS':>3} {'Params':>8} {'Mem':>7} {'ValLoss':>8} {'CSI_74':>7}"
    print(hdr)
    print("  " + "-" * 70)
    for r in all_results:
        csi74 = r.get('test_csi', {}).get('csi_74px', 0)
        print(f"  {r['config']:<26} {r['batch_size']:>3} {r['n_params_M']:>7.2f}M "
              f"{r['peak_mem_MB']:>6.0f}MB {r['best_val_loss']:>8.4f} {csi74:>7.4f}")

    with open(os.path.join(out_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    if writer:
        writer.close()
        print(f"\n  TensorBoard: tensorboard --logdir {out_dir}/tb_logs")
    print(f"  结果: {out_dir}/results.json")
    print("\n  训练完成！")


if __name__ == '__main__':
    main()
# -*- coding: utf-8 -*-
"""
SVD + 无Patch全注意力 训练 (LITE 划分)
=======================================
- 使用 CATALOG.csv 按日期划分 event (同 SEVIR LITE)
- 每个 event = 1 sample (前12帧→后12帧), 不做滑窗
- 384×384 原始分辨率 + SVD 降维
- train ~1738, val ~691, test ~781 events
- 自适应 batch size, CSI, TensorBoard

日期划分:
  Train: 2017-06-13 ~ 2017-08-15
  Val:   2017-08-15 ~ 2017-09-15
  Test:  2017-09-15 ~ 2017-10-15

3 个配置:
  ① d=15 nopatch d128 4L  (5 epochs)
  ② d=15 nopatch d128 8L  (3 epochs)
  ③ d=40 nopatch d64  4L  (2 epochs)
"""

import sys, math, os, time, gc, json
sys.stdout.reconfigure(line_buffering=True)
import numpy as np
import pandas as pd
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

# ============================================================
# 路径 & 日期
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

# VIL 阈值 (kg/m²), 对应 NowcastNet 的像素阈值
VIL_THRESHOLDS = {
    '16px':  16 * 47.0 / 255.0,
    '74px':  74 * 47.0 / 255.0,
    '133px': 133 * 47.0 / 255.0,
    '181px': 181 * 47.0 / 255.0,
    '219px': 219 * 47.0 / 255.0,
}


# ============================================================
# 使用 CATALOG 枚举 events 并按日期划分
# ============================================================
def load_catalog_splits():
    """返回 {split: DataFrame} 每行含 file_name, file_index, id, time_utc"""
    cat = pd.read_csv(CATALOG_CSV)
    vil = cat[cat['img_type'] == 'vil'].copy()
    vil['time_utc'] = pd.to_datetime(vil['time_utc'])

    splits = {}
    splits['train'] = vil[(vil['time_utc'] >= TRAIN_START) & (vil['time_utc'] < TRAIN_END)]
    splits['val']   = vil[(vil['time_utc'] >= TRAIN_END)   & (vil['time_utc'] < VAL_END)]
    splits['test']  = vil[(vil['time_utc'] >= VAL_END)     & (vil['time_utc'] < TEST_END)]

    for k, v in splits.items():
        print(f"  {k}: {len(v)} events")
    return splits


# ============================================================
# SVD 基底 (从 train 采样)
# ============================================================
def compute_svd_basis(catalog_split, max_rank=50, max_frames=2000):
    """从 train split 采样帧, 计算 SVD 基底"""
    grouped = catalog_split.groupby('file_name')
    all_rows = []
    for _, grp in grouped:
        all_rows.extend(grp.to_dict('records'))

    np.random.RandomState(42).shuffle(all_rows)
    frames = []
    for row in all_rows:
        h5_path = os.path.join(DATA_DIR, row['file_name'])
        if not os.path.exists(h5_path):
            continue
        with h5py.File(h5_path, 'r') as f:
            raw = f['vil'][row['file_index']]  # (384, 384, 49)
        raw = raw.astype(np.float32) * (47.0 / 255.0)
        # 抽 3 帧 (开头/中间/末尾)
        for t_idx in [0, 24, 48]:
            frames.append(raw[:, :, t_idx])
        if len(frames) >= max_frames:
            break

    frames = np.stack(frames[:max_frames])  # (N, 384, 384)
    print(f"  采样 {frames.shape[0]} 帧")

    N, H, W = frames.shape
    mat = frames.reshape(N * H, W).astype(np.float32)
    n_samples = min(30000, mat.shape[0])
    idx = np.random.RandomState(42).choice(mat.shape[0], n_samples, replace=False)
    _, S, Vt = np.linalg.svd(mat[idx], full_matrices=False)
    return Vt[:max_rank], S[:max_rank]


# ============================================================
# 加载一个 split 的 SVD 系数 (每 event = 1 sample)
# ============================================================
def load_split_svd(catalog_split, Vt_basis, rank):
    """
    每个 event: (384, 384, 49) → 取前 24 帧 → SVD 投影 → (24, 384, rank)
    返回 list of (24, 384, rank) float32
    """
    V = Vt_basis[:rank].T  # (384, rank)
    grouped = catalog_split.groupby('file_name')

    samples = []
    for h5_fname, grp in grouped:
        h5_path = os.path.join(DATA_DIR, h5_fname)
        if not os.path.exists(h5_path):
            continue
        with h5py.File(h5_path, 'r') as f:
            vil = f['vil']
            for _, row in grp.iterrows():
                raw = vil[row['file_index']]  # (384, 384, 49)
                frames = raw[:, :, :IN_LEN + OUT_LEN].astype(np.float32) * (47.0 / 255.0)
                # frames: (384, 384, 24) → transpose → (24, 384, 384)
                frames = frames.transpose(2, 0, 1)
                # SVD project: (24, 384, 384) @ (384, rank) → (24, 384, rank)
                coeffs = np.einsum('nhw,wr->nhr', frames, V)
                samples.append(coeffs.astype(np.float32))
                del raw, frames

    print(f"    {len(samples)} events -> (24, 384, {rank})")
    return samples


# ============================================================
# Dataset
# ============================================================
class EventSVDDataset(Dataset):
    """每个 event = 1 sample: (in_len, 384, rank) → (out_len, 384, rank)"""
    def __init__(self, samples, in_len=12, out_len=12):
        self.samples = samples
        self.in_len = in_len
        self.out_len = out_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]  # (24, 384, rank)
        x = torch.from_numpy(s[:self.in_len])
        y = torch.from_numpy(s[self.in_len:self.in_len + self.out_len])
        return x, y


# ============================================================
# 模型 (同 v2)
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
# CSI (SVD → 像素空间)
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
# 自适应 Batch Size
# ============================================================
def find_max_batch_size(model, device, max_mem_gb=7.3):
    print(f"  自适应 batch size (目标 ≤ {max_mem_gb:.1f} GB)...")
    saved_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.train()
    in_shape = (model.in_len, model.spatial, model.rank)
    out_shape = (model.out_len, model.spatial, model.rank)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda')

    best_bs = 1
    for bs in [1, 2, 3, 4, 5, 6, 8, 10, 12]:
        try:
            torch.cuda.empty_cache(); gc.collect()
            torch.cuda.reset_peak_memory_stats()
            x = torch.randn(bs, *in_shape, device=device)
            y = torch.randn(bs, *out_shape, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x)
                loss = F.mse_loss(pred, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1024**3
            del x, y, pred, loss
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache(); gc.collect()
            if peak <= max_mem_gb:
                best_bs = bs
                print(f"    bs={bs:3d} -> {peak:.2f} GB  ok")
            else:
                print(f"    bs={bs:3d} -> {peak:.2f} GB  over")
                break
        except torch.cuda.OutOfMemoryError:
            print(f"    bs={bs:3d} -> OOM")
            torch.cuda.empty_cache(); gc.collect()
            break

    del opt, scaler
    model.load_state_dict(saved_state)
    del saved_state
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache(); gc.collect()
    print(f"  -> batch size = {best_bs}")
    return best_bs


# ============================================================
# 训练
# ============================================================
def train_one_config(config_name, model, train_loader, val_loader,
                     num_epochs, lr, save_prefix, V_matrix, writer,
                     global_step_offset=0):
    device = torch.device('cuda')
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    bs = train_loader.batch_size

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
    print_every = 10

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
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
            epoch_steps += 1
            total_fwd += t_fwd
            total_bwd += t_bwd
            total_batches += 1
            global_step += 1

            if writer is not None:
                writer.add_scalar(f'{config_name}/train/loss', loss.item(), global_step)
                writer.add_scalar(f'{config_name}/train/mse', loss_mse.item(), global_step)
                writer.add_scalar(f'{config_name}/train/lr', scheduler.get_last_lr()[0], global_step)

            mem = torch.cuda.max_memory_allocated() / 1024**2
            if batch_idx % print_every == 0 or batch_idx == len(train_loader) - 1:
                throughput = bs / (t_fwd + t_bwd)
                print(f"  [E{epoch+1} B{batch_idx:4d}/{len(train_loader)}] "
                      f"loss={loss.item():.4f} mse={loss_mse.item():.4f} l1={loss_l1.item():.4f} "
                      f"fwd={t_fwd*1000:.0f}ms bwd={t_bwd*1000:.0f}ms "
                      f"gnorm={gnorm:.3f} {throughput:.1f}s/s mem={mem:.0f}MB", flush=True)

        avg_train = epoch_loss / max(epoch_steps, 1)

        # ---- Validation ----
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

        if writer is not None:
            writer.add_scalar(f'{config_name}/val/loss', avg_val, global_step)
            for th_name in VIL_THRESHOLDS:
                writer.add_scalar(f'{config_name}/val/csi_{th_name}',
                                  avg_csi.get(f'csi_{th_name}', 0), global_step)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_val_csi = avg_csi.copy()
            torch.save(model.state_dict(), f"{save_prefix}_best.pt")

        t_ep = time.time() - t_epoch
        avg_fwd = total_fwd / max(total_batches, 1) * 1000
        avg_bwd = total_bwd / max(total_batches, 1) * 1000

        csi_str = "  ".join(f"csi_{n}={avg_csi.get(f'csi_{n}', 0):.4f}"
                            for n in ['16px', '74px', '133px', '181px', '219px'])
        print(f"\n  [Epoch {epoch+1}/{num_epochs}] train={avg_train:.4f}  val={avg_val:.4f}")
        print(f"    val/mse={avg_csi.get('mse',0):.4f}  val/mae={avg_csi.get('mae',0):.4f}")
        print(f"    {csi_str}")
        print(f"    fwd={avg_fwd:.0f}ms  bwd={avg_bwd:.0f}ms  "
              f"time={t_ep:.1f}s  lr={scheduler.get_last_lr()[0]:.2e}\n")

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
    print(f"  best_val={best_val_loss:.4f}  csi_74={best_val_csi.get('csi_74px',0):.4f}  "
          f"peak={peak_mem:.0f}MB")

    del optimizer, scheduler, scaler
    torch.cuda.empty_cache(); gc.collect()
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

    out_dir = "runs_lite"
    os.makedirs(out_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(out_dir, "tb_logs")) if SummaryWriter else None

    # 1. CATALOG 划分
    print("\n=== CATALOG 日期划分 ===")
    splits = load_catalog_splits()

    # 2. SVD 基底
    print("\n=== 计算 SVD 基底 ===")
    t0 = time.time()
    Vt_basis, S_basis = compute_svd_basis(splits['train'], max_rank=50, max_frames=2000)
    energy = np.cumsum(S_basis**2) / np.sum(S_basis**2) * 100
    for d in [15, 40]:
        print(f"  d={d}: 累积能量 {energy[d-1]:.1f}%")
    print(f"  SVD 耗时 {time.time()-t0:.1f}s")

    V_matrices = {}
    for rank in [15, 40]:
        V_matrices[rank] = Vt_basis[:rank].T.copy()

    # 3. 配置 (各跑 1 epoch, 算力有限)
    configs = [
        {'name': 'd=15 nopatch d128 4L', 'rank': 15, 'd_model': 128,
         'num_layers': 4, 'num_heads': 4, 'lr': 3e-4, 'num_epochs': 1},
        {'name': 'd=15 nopatch d128 8L', 'rank': 15, 'd_model': 128,
         'num_layers': 8, 'num_heads': 4, 'lr': 3e-4, 'num_epochs': 1},
        {'name': 'd=40 nopatch d64 4L', 'rank': 40, 'd_model': 64,
         'num_layers': 4, 'num_heads': 4, 'lr': 3e-4, 'num_epochs': 1},
    ]

    all_results = []
    global_step = 0
    prev_rank = None
    train_ds = None
    val_ds = None

    for i, cfg in enumerate(configs):
        rank = cfg['rank']

        if rank != prev_rank:
            del train_ds, val_ds
            gc.collect()
            print(f"\n=== 加载 d={rank} SVD 数据 (train + val) ===")
            for split_name in ['train', 'val']:
                t0 = time.time()
                samples = load_split_svd(splits[split_name], Vt_basis, rank)
                ds = EventSVDDataset(samples, in_len=IN_LEN, out_len=OUT_LEN)
                print(f"    -> {len(ds)} samples, {time.time()-t0:.1f}s")
                if split_name == 'train':
                    train_ds = ds
                else:
                    val_ds = ds
                del samples
                gc.collect()
            prev_rank = rank

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache(); gc.collect()

        model = NoPatchTransformer(
            in_len=IN_LEN, out_len=OUT_LEN, spatial=384, rank=rank,
            d_model=cfg['d_model'], num_layers=cfg['num_layers'],
            num_heads=cfg['num_heads'],
        ).to(device)

        # 固定 bs=1 (138240 tokens 全注意力, bs=3 每步~45s 太慢)
        bs = 1

        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                                  num_workers=0, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                                num_workers=0, pin_memory=True)

        save_prefix = os.path.join(out_dir, f"cfg{i+1}_d{rank}_nopatch")
        result, global_step = train_one_config(
            cfg['name'], model, train_loader, val_loader,
            cfg['num_epochs'], cfg['lr'], save_prefix,
            V_matrices[rank], writer, global_step,
        )
        all_results.append(result)
        del model
        torch.cuda.empty_cache(); gc.collect()

    # 汇总
    print(f"\n{'=' * 90}")
    print("  最终结果汇总")
    print(f"{'=' * 90}")
    hdr = f"  {'Config':<26} {'BS':>3} {'Params':>8} {'Fwd':>7} {'Bwd':>7} {'Mem':>7} {'ValLoss':>8} {'CSI_74':>7}"
    print(hdr)
    print("  " + "-" * 86)
    for r in all_results:
        csi74 = r.get('best_val_csi', {}).get('csi_74px', 0)
        print(f"  {r['config']:<26} {r['batch_size']:>3} {r['n_params_M']:>7.2f}M "
              f"{r['avg_fwd_ms']:>6.0f}ms {r['avg_bwd_ms']:>6.0f}ms "
              f"{r['peak_mem_MB']:>6.0f}MB {r['best_val_loss']:>8.4f} {csi74:>7.4f}")

    with open(os.path.join(out_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    if writer:
        writer.close()
        print(f"\n  TensorBoard: tensorboard --logdir {out_dir}/tb_logs")
    print(f"  结果: {out_dir}/results.json")
    print("\n  训练完成！")


if __name__ == '__main__':
    main()
