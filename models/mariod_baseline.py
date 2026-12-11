"""MARIOD-style forecasting module (independent reconstruction, NOT the full MARIOD system).

    sales history ──► embedding ─► multi-head self-attention ─► Add&LayerNorm ─► FFN ─► Add&LayerNorm ─┐
                                                                                                      ├─► standard cross-modal
    covariates (+calendar) ─► embedding ─────────────────────────────────────────────────────────────┘    attention (Eq. 12)
                                                                                                          ─► output head ─► 14-day demand
    Loss: MSE (Eq. 16).   No RA-CMA, no hybrid loss, no ACP (those are Phases 4-6).

`exog_dropout > 0` gives the "Transformer + Exogenous Dropout" robustness baseline: during
training each covariate value is zeroed with prob p (zero == imputed mean, the same fill used
for missing data at test time). Everything else is identical.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MariodBaseline(nn.Module):
    def __init__(self, in_len, horizon, n_cov, n_cal, d_model=64, n_heads=4, n_layers=2,
                 d_ff=128, dropout=0.1, exog_dropout=0.0, use_mask=False,
                 horizon_aware_head=False, norm_first=False):
        super().__init__()
        self.L, self.H, self.p_drop, self.use_mask = in_len, horizon, exog_dropout, use_mask
        self.sales_in = nn.Linear(1 + n_cal, d_model)
        self.cov_in = nn.Linear(n_cov * (2 if use_mask else 1) + n_cal, d_model)
        self.pos_s = nn.Parameter(torch.zeros(1, in_len, d_model))
        self.pos_c = nn.Parameter(torch.zeros(1, in_len + horizon, d_model))
        nn.init.normal_(self.pos_s, std=0.02); nn.init.normal_(self.pos_c, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout,
                                           batch_first=True, activation="gelu", norm_first=norm_first)
        self.encoder = nn.TransformerEncoder(layer, n_layers)   # self-attn + residual/LN + FFN
        # Standard cross-modal attention: Q from sales stream, K/V from covariate stream
        self.cross = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d_model)
        self.haware = horizon_aware_head
        if horizon_aware_head:   # DIAGNOSTIC VARIANT: each forecast day sees its own calendar/known covariates
            self.fut_in = nn.Linear(n_cov + n_cal, d_model)
            self.head = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(d_model, 1))
        else:                    # Phase 3 baseline: one pooled vector -> 14 outputs
            self.head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(d_model, horizon))
        self.last_attn = None

    def forward(self, b):
        L = self.L
        cov = b["cov"]
        if self.training and self.p_drop > 0:
            cov = cov * (torch.rand_like(cov) > self.p_drop).float()
        cal = b["cal"]
        sales = torch.cat([b["y_past"].unsqueeze(-1), cal[:, :L]], -1)
        cov_in = [cov] + ([b["cov_mask"]] if self.use_mask else []) + [cal]
        hs = self.encoder(self.sales_in(sales) + self.pos_s)
        hc = self.cov_in(torch.cat(cov_in, -1)) + self.pos_c
        att, w = self.cross(hs, hc, hc, need_weights=True, average_attn_weights=True)
        self.last_attn = w.detach()
        fused = self.cross_norm(hs + att)                      # Eq. 12 + residual
        rep = torch.cat([fused[:, -1], fused.mean(1)], -1)
        if self.haware:
            fut = self.fut_in(torch.cat([cov[:, L:], cal[:, L:]], -1))          # [B,H,d]
            return self.head(torch.cat([rep.unsqueeze(1).expand(-1, self.H, -1), fut], -1)).squeeze(-1)
        return self.head(rep)                                  # [B,H] standardised log-sales

    @staticmethod
    def loss(out, target): return F.mse_loss(out, target)      # Eq. 16
    @staticmethod
    def point(out): return out
