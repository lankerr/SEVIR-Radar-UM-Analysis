import torch, torch.nn as nn, torch.nn.functional as F, gc, time
from torch.utils.checkpoint import checkpoint

device = torch.device('cuda')
print(f"GPU: {torch.cuda.get_device_name(0)}")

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
        o = F.scaled_dot_product_attention(q,k,v,is_causal=False)
        o = o.transpose(1,2).reshape(B,N,D)
        x = x + self.proj(o)
        x = x + self.mlp(self.norm2(x))
        return x

rank, d_model, n_layers, n_heads = 15, 128, 4, 4
N_in = 12 * 384 * rank
N_out = N_in

print(f"tokens/sample: {N_in}+{N_out}={N_in+N_out}")
print(f"  BS    Fwd      Bwd    Total      Mem   samp/s  Status")
print(f"  --  ------   ------   ------   ------  ------  ------")

for bs in [1, 2, 3, 4]:
    torch.cuda.empty_cache(); gc.collect()

    embed = nn.Linear(1, d_model).to(device)
    embed_norm = nn.LayerNorm(d_model).to(device)
    blocks = nn.ModuleList([SimpleBlock(d_model, n_heads) for _ in range(n_layers)]).to(device)
    norm_out = nn.LayerNorm(d_model).to(device)
    head = nn.Linear(d_model, 1).to(device)
    pos_in = nn.Parameter(torch.randn(1, N_in, d_model, device=device)*0.02)
    pos_out = nn.Parameter(torch.randn(1, N_out, d_model, device=device)*0.02)
    out_q = nn.Parameter(torch.randn(1, N_out, d_model, device=device)*0.02)

    all_params = [*embed.parameters(), *embed_norm.parameters(), *blocks.parameters(),
                  *norm_out.parameters(), *head.parameters(), pos_in, pos_out, out_q]
    optimizer = torch.optim.AdamW(all_params, lr=3e-4)
    scaler = torch.amp.GradScaler('cuda')

    x = torch.randn(bs, 12, 384, rank, device=device)
    y = torch.randn(bs, 12, 384, rank, device=device)

    try:
        # warmup
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            xt = embed_norm(embed(x.reshape(bs, N_in, 1)))
            xt = xt + pos_in
            oq = out_q.expand(bs,-1,-1) + pos_out
            tokens = torch.cat([xt, oq], dim=1)
            for blk in blocks:
                tokens = checkpoint(blk, tokens, use_reentrant=False)
            out = head(norm_out(tokens[:, N_in:, :]))
            loss = F.mse_loss(out.reshape(bs,-1), y.reshape(bs,-1)) + F.l1_loss(out.reshape(bs,-1), y.reshape(bs,-1))
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update()

        # timed (average 2 runs)
        fwd_t, bwd_t = [], []
        for _ in range(2):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                xt = embed_norm(embed(x.reshape(bs, N_in, 1)))
                xt = xt + pos_in
                oq = out_q.expand(bs,-1,-1) + pos_out
                tokens = torch.cat([xt, oq], dim=1)
                for blk in blocks:
                    tokens = checkpoint(blk, tokens, use_reentrant=False)
                out = head(norm_out(tokens[:, N_in:, :]))
                loss = F.mse_loss(out.reshape(bs,-1), y.reshape(bs,-1)) + F.l1_loss(out.reshape(bs,-1), y.reshape(bs,-1))
            torch.cuda.synchronize(); t1 = time.perf_counter()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            scaler.step(optimizer); scaler.update()
            torch.cuda.synchronize(); t2 = time.perf_counter()
            fwd_t.append(t1-t0); bwd_t.append(t2-t1)

        fwd = sum(fwd_t)/len(fwd_t)*1000
        bwd = sum(bwd_t)/len(bwd_t)*1000
        mem = torch.cuda.max_memory_allocated()/1024**2
        sps = bs / ((fwd+bwd)/1000)
        print(f"  {bs:2d}  {fwd:6.0f}ms  {bwd:6.0f}ms  {fwd+bwd:6.0f}ms  {mem:6.0f}MB  {sps:5.2f}   OK")
    except torch.cuda.OutOfMemoryError:
        mem = torch.cuda.max_memory_allocated()/1024**2
        print(f"  {bs:2d}       -        -        -   {mem:6.0f}MB      -   OOM")

    del x, y, embed, embed_norm, blocks, norm_out, head, pos_in, pos_out, out_q, optimizer, scaler
    torch.cuda.empty_cache(); gc.collect()
