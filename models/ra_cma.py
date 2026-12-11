"""Reliability-Aware Cross-Modal Attention (RA-CMA) on top of MARIOD v2 (Gap 1).

Standard cross-modal attention:  softmax(QK^T/sqrt(d))V
RA-CMA:                          softmax(QK^T/sqrt(d) + log(R + eps))V     R = token reliability in [0,1]

ra_mode:
  "scaled_inputs" : CONTROL - covariates multiplied by heuristic reliability, standard attention
  "heuristic"     : R_c = availability*freshness*consistency (no learned parameters);
                    token R = structural-weighted mean over channels; modality gate g_c = mean_t R_c
  "learnable"     : token R = sigmoid(MLP(indicators)); modality gate = sigmoid(MLP(window-mean indicators))
Both RA modes add a learned NULL key/value (reliability 1) -> history-only fallback: when every covariate
token is unreliable the attention mass moves to the null token and the model reduces to history-only.
Missing tokens get log(eps) bias (explicit masking). Loss stays MSE (Eq. 16)."""
import torch
import torch.nn as nn
from .mariod_baseline import MariodBaseline


class RAMariod(MariodBaseline):
    needs_rel = True

    def __init__(self, in_len, horizon, n_cov, n_cal, known_future, ra_mode="heuristic",
                 eps=1e-3, rel_hidden=32, **kw):
        super().__init__(in_len, horizon, n_cov, n_cal, horizon_aware_head=True, norm_first=True, **kw)
        assert ra_mode in ("scaled_inputs", "heuristic", "learnable")
        d = self.pos_s.shape[-1]
        self.ra_mode, self.eps, self.n_heads_ = ra_mode, eps, kw.get("n_heads", 4)
        w = torch.ones(1, in_len + horizon, n_cov)
        w[:, in_len:, ~torch.tensor(list(known_future), dtype=torch.bool)] = 0.0   # structural presence
        self.register_buffer("struct", w)
        self.null_mass = None
        if ra_mode in ("heuristic", "learnable"):
            self.null_kv = nn.Parameter(torch.zeros(1, 1, d))
        if ra_mode == "learnable":
            self.tok_mlp = nn.Sequential(nn.Linear(3 * n_cov, rel_hidden), nn.GELU(), nn.Linear(rel_hidden, 1))
            self.gate_mlp = nn.Sequential(nn.Linear(3, rel_hidden), nn.GELU(), nn.Linear(rel_hidden, 1))
            nn.init.constant_(self.tok_mlp[-1].bias, 2.0); nn.init.constant_(self.gate_mlp[-1].bias, 3.0)  # start ~trusting

    def forward(self, b):
        L, H = self.L, self.H
        cov, rel, cal = b["cov"], b["rel"], b["cal"]
        B, T, C = cov.shape
        w = self.struct
        Rc = rel[..., 0] * rel[..., 1] * rel[..., 2]                         # [B,T,C]
        wsum = w.sum(1).clamp_min(1e-6)                                      # [1,C]
        if self.ra_mode == "scaled_inputs":
            cov = cov * Rc
        elif self.ra_mode == "heuristic":
            cov = cov * ((Rc * w).sum(1) / wsum).unsqueeze(1)                # modality-level gate
        else:
            rm = (rel * w.unsqueeze(-1)).sum(1) / wsum.unsqueeze(-1)         # [B,C,3]
            cov = cov * torch.sigmoid(self.gate_mlp(rm)).squeeze(-1).unsqueeze(1)
        if self.training and self.p_drop > 0:
            cov = cov * (torch.rand_like(cov) > self.p_drop).float()

        sales = torch.cat([b["y_past"].unsqueeze(-1), cal[:, :L]], -1)
        cov_in = [cov] + ([b["cov_mask"]] if self.use_mask else []) + [cal]
        hs = self.encoder(self.sales_in(sales) + self.pos_s)
        hc = self.cov_in(torch.cat(cov_in, -1)) + self.pos_c

        if self.ra_mode == "scaled_inputs":
            att, wts = self.cross(hs, hc, hc, need_weights=True, average_attn_weights=True)
        else:
            if self.ra_mode == "heuristic":
                Rtok = (Rc * w).sum(-1) / w.sum(-1).clamp_min(1e-6)          # [B,T]
            else:
                Rtok = torch.sigmoid(self.tok_mlp((rel * w.unsqueeze(-1)).flatten(-2))).squeeze(-1)
            keys = torch.cat([hc, self.null_kv.expand(B, -1, -1)], 1)
            bias = torch.cat([torch.log(Rtok + self.eps), torch.zeros(B, 1, device=cov.device)], 1)
            mask = bias[:, None, None, :].expand(B, self.n_heads_, L, T + 1).reshape(B * self.n_heads_, L, T + 1)
            att, wts = self.cross(hs, keys, keys, attn_mask=mask, need_weights=True, average_attn_weights=True)
            self.null_mass = wts[..., -1].mean().detach()
        self.last_attn = wts.detach()
        fused = self.cross_norm(hs + att)
        rep = torch.cat([fused[:, -1], fused.mean(1)], -1)
        fut = self.fut_in(torch.cat([cov[:, L:], cal[:, L:]], -1))
        return self.head(torch.cat([rep.unsqueeze(1).expand(-1, H, -1), fut], -1)).squeeze(-1)
