import torch, torch.nn as nn, torch.nn.functional as F, gc, time
from torch.utils.checkpoint import checkpoint

torch.manual_seed(42)
device = torch.device('cuda')

configs = [
    # label, T, H, W, d_model, n_layers, n_heads
    ('d=15 nopatch d64 4L',   12, 384, 15, 64,  4, 4),
    ('d=15 nopatch d128 4L',  12, 384, 15, 128, 4, 4),
    ('d=15 nopatch d128 8L',  12, 384, 15, 128, 8, 4),
    ('d=40 nopatch d64 4L',   12, 384, 40, 64,  4, 4),
    ('d=40 nopatch d128 4L',  12, 384, 40, 128, 4, 4),
]

class SimpleBlock(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d*4), nn.GELU(), nn.Linear(d*4, d))
        self.nh = nh; self.hd = d // nh
    def forward(self, x):
        B, N, D = x.shape
        xn = self.norm1(x)
        qkv = self.qkv(xn).reshape(B, N, 3, self.nh, self.hd).permute(2,0,3,1,4)
        q,k,v = qkv.unbind(0)
        o = F.scaled_dot_product_attention(q,k,v, is_causal=False)
        o = o.transpose(1,2).reshape(B,N,D)
        x = x + self.proj(o)
        x = x + self.mlp(self.norm2(x))
        return x

header = "{:<30} {:>8} {:>8} {:>8} {:>8} {:>8}".format(
    'Config', 'Tokens', 'Params', 'Fwd', 'Bwd', 'Mem')
print(header)
print('-' * len(header))

for label, T, H, W, d_model, n_layers, n_heads in configs:
    torch.cuda.empty_cache(); gc.collect()
    N_in = T*H*W; N_out = N_in; N_total = N_in + N_out

    embed = nn.Linear(1, d_model).to(device)
    blocks = nn.ModuleList([SimpleBlock(d_model, n_heads) for _ in range(n_layers)]).to(device)
    head = nn.Linear(d_model, 1).to(device)
    out_q = nn.Parameter(torch.randn(1, N_out, d_model, device=device)*0.02)
    all_params = [*embed.parameters(), *blocks.parameters(), *head.parameters(), out_q]
    params = sum(p.numel() for p in all_params) / 1e6

    optimizer = torch.optim.AdamW(all_params, lr=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    x = torch.randn(1, T, H, W, 1, device=device)
    target = torch.randn(1, N_out, 1, device=device)

    try:
        # warmup
        for _ in range(2):
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                xt = embed(x.reshape(1, N_in, 1))
                tokens = torch.cat([xt, out_q.expand(1,-1,-1)], dim=1)
                for blk in blocks:
                    tokens = checkpoint(blk, tokens, use_reentrant=False)
                out = head(tokens[:, N_in:, :])
                loss = F.mse_loss(out, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # timed run (3 iterations)
        fwd_times, bwd_times = [], []
        for _ in range(3):
            optimizer.zero_grad()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                xt = embed(x.reshape(1, N_in, 1))
                tokens = torch.cat([xt, out_q.expand(1,-1,-1)], dim=1)
                for blk in blocks:
                    tokens = checkpoint(blk, tokens, use_reentrant=False)
                out = head(tokens[:, N_in:, :])
                loss = F.mse_loss(out, target)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            scaler.scale(loss).backward()
            torch.cuda.synchronize(); t2 = time.perf_counter()
            scaler.step(optimizer); scaler.update()
            fwd_times.append(t1-t0); bwd_times.append(t2-t1)

        peak = torch.cuda.max_memory_allocated() / 1024**2
        avg_fwd = sum(fwd_times)/len(fwd_times)*1000
        avg_bwd = sum(bwd_times)/len(bwd_times)*1000
        print("{:<30} {:>8,} {:>7.2f}M {:>6.0f}ms {:>6.0f}ms {:>6.0f}MB".format(
            label, N_total, params, avg_fwd, avg_bwd, peak))
    except torch.cuda.OutOfMemoryError:
        print("{:<30} {:>8,} {:>7.2f}M     OOM".format(label, N_total, params))

    del x, target, embed, blocks, head, out_q, optimizer, scaler
    torch.cuda.empty_cache(); gc.collect()

# === 与 patch 版对比 ===
print("\n--- 对比: 有patch版 (之前的结果) ---")
print("d=15 patch(1,8,5) -> 3456 tokens:  fwd~26ms  bwd~92ms  310MB")
print("d=40 patch(1,8,8) -> 5760 tokens:  fwd~55ms  bwd~215ms 488MB")
