"""Compact Temporal Fusion Transformer ("TFT-lite") for the probabilistic baseline.
Keeps the TFT's defining pieces: GRNs, variable selection networks, LSTM encoder-decoder,
gated skip connections, self-attention over the full window, quantile outputs.
Simplifications: no static covariates; attention is nn.MultiheadAttention (not the
'interpretable' shared-value variant). For the final paper you may swap in
pytorch-forecasting's TemporalFusionTransformer and compare."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GLU(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__(); self.fc = nn.Linear(d_in, 2 * d_out)
    def forward(self, x): return F.glu(self.fc(x), -1)


class GRN(nn.Module):
    def __init__(self, d_in, d_hid, d_out, dropout=0.1):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d_in, d_hid), nn.Linear(d_hid, d_hid)
        self.drop, self.glu, self.norm = nn.Dropout(dropout), GLU(d_hid, d_out), nn.LayerNorm(d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
    def forward(self, x):
        h = self.fc2(F.elu(self.fc1(x)))
        return self.norm(self.skip(x) + self.glu(self.drop(h)))


class VSN(nn.Module):
    """Variable selection over V scalar inputs."""
    def __init__(self, n_vars, d, dropout):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_vars, d) * 0.1); self.b = nn.Parameter(torch.zeros(n_vars, d))
        self.var_grns = nn.ModuleList([GRN(d, d, d, dropout) for _ in range(n_vars)])
        self.sel = GRN(n_vars * d, d, n_vars, dropout)
    def forward(self, x):                                    # x [B,T,V]
        e = x.unsqueeze(-1) * self.w + self.b                # [B,T,V,d]
        w = torch.softmax(self.sel(e.flatten(-2)), -1)       # [B,T,V]
        proc = torch.stack([g(e[..., i, :]) for i, g in enumerate(self.var_grns)], -2)
        return (proc * w.unsqueeze(-1)).sum(-2)


class TFTLite(nn.Module):
    def __init__(self, in_len, horizon, n_cov, n_cal, d_model=64, n_heads=4, dropout=0.1,
                 quantiles=(0.1, 0.5, 0.9), use_mask=False, **_):
        super().__init__()
        self.L, self.H = in_len, horizon
        self.register_buffer("q", torch.tensor(quantiles).view(1, 1, -1))
        self.mid = list(quantiles).index(0.5)
        self.vsn_enc = VSN(1 + n_cov + n_cal, d_model, dropout)
        self.vsn_dec = VSN(n_cov + n_cal, d_model, dropout)
        self.lstm_enc = nn.LSTM(d_model, d_model, batch_first=True)
        self.lstm_dec = nn.LSTM(d_model, d_model, batch_first=True)
        self.gate1, self.norm1 = GLU(d_model, d_model), nn.LayerNorm(d_model)
        self.enrich = GRN(d_model, d_model, d_model, dropout)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.gate2, self.norm2 = GLU(d_model, d_model), nn.LayerNorm(d_model)
        self.ff = GRN(d_model, d_model, d_model, dropout)
        self.gate3, self.norm3 = GLU(d_model, d_model), nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, len(quantiles))
        mask = torch.triu(torch.ones(in_len + horizon, in_len + horizon), 1).bool()
        self.register_buffer("causal", mask)

    def forward(self, b):
        L = self.L
        enc_in = torch.cat([b["y_past"].unsqueeze(-1), b["cov"][:, :L], b["cal"][:, :L]], -1)
        dec_in = torch.cat([b["cov"][:, L:], b["cal"][:, L:]], -1)
        e, d = self.vsn_enc(enc_in), self.vsn_dec(dec_in)
        he, st = self.lstm_enc(e)
        hd, _ = self.lstm_dec(d, st)
        lstm_out, lstm_in = torch.cat([he, hd], 1), torch.cat([e, d], 1)
        x = self.norm1(lstm_in + self.gate1(lstm_out))
        x = self.enrich(x)
        a, _ = self.attn(x, x, x, attn_mask=self.causal, need_weights=False)
        x = self.norm2(x + self.gate2(a))
        x = self.norm3(x + self.gate3(self.ff(x)))
        return self.out(x[:, L:])                            # [B,H,Q]

    def loss(self, out, target):
        e = target.unsqueeze(-1) - out
        return torch.maximum(self.q * e, (self.q - 1) * e).mean()

    def point(self, out): return out[..., self.mid]
