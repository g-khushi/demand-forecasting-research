
"""Probabilistic MARIOD v2 for Phase 5.

Modes:
- mse: Mean forecast trained with MSE.
- quantile: Q10, Q50 and Q90 trained with pinball loss.
- hybrid: Mean + quantiles trained with normalized hybrid loss.

Output shapes:
- mse:      [B, H]
- quantile: [B, H, 3]
- hybrid:   [B, H, 4] -> Mean, Q10, Q50, Q90
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mariod_baseline import MariodBaseline


class ProbabilisticMariod(nn.Module):

    def __init__(
        self,
        in_len,
        horizon,
        n_cov,
        n_cal,
        mode="hybrid",
        quantiles=(0.1, 0.5, 0.9),
        lambda_mse=0.5,
        mse_scale=1.0,
        quantile_scale=1.0,
        **kwargs
    ):
        super().__init__()

        if mode not in ("mse", "quantile", "hybrid"):
            raise ValueError(
                "mode must be 'mse', 'quantile', or 'hybrid'"
            )

        if len(quantiles) != 3:
            raise ValueError("Exactly three quantiles are required.")

        if not (0.0 <= lambda_mse <= 1.0):
            raise ValueError("lambda_mse must be between 0 and 1.")

        if mse_scale <= 0 or quantile_scale <= 0:
            raise ValueError("Loss scales must be positive.")

        self.mode = mode
        self.quantiles = tuple(float(q) for q in quantiles)
        self.lambda_mse = float(lambda_mse)
        self.mse_scale = float(mse_scale)
        self.quantile_scale = float(quantile_scale)

        if not (
            0 < self.quantiles[0]
            < self.quantiles[1]
            < self.quantiles[2] < 1
        ):
            raise ValueError("Quantiles must be strictly increasing.")

        # Reuse the exact MARIOD v2 feature extractor.
        self.backbone = MariodBaseline(
            in_len=in_len,
            horizon=horizon,
            n_cov=n_cov,
            n_cal=n_cal,
            horizon_aware_head=True,
            norm_first=True,
            **kwargs
        )

        # Replace the original forecasting head.
        # The backbone's existing forward method is not used directly,
        # because we need its shared representation before its old head.
        self.output_head = nn.Sequential(
            nn.Linear(3 * kwargs.get("d_model", 64),
                      kwargs.get("d_model", 64)),
            nn.GELU(),
            nn.Dropout(kwargs.get("dropout", 0.1)),
            nn.Linear(
                kwargs.get("d_model", 64),
                1 if mode == "mse" else (
                    3 if mode == "quantile" else 4
                )
            )
        )

    def _features(self, b):
        """Extract the same horizon-aware representation as MARIOD v2."""

        net = self.backbone
        L = net.L
        cov = b["cov"]

        if net.training and net.p_drop > 0:
            cov = cov * (
                torch.rand_like(cov) > net.p_drop
            ).float()

        cal = b["cal"]

        sales = torch.cat(
            [b["y_past"].unsqueeze(-1), cal[:, :L]], dim=-1
        )

        cov_in = [cov]

        if net.use_mask:
            cov_in.append(b["cov_mask"])

        cov_in.append(cal)

        hs = net.encoder(
            net.sales_in(sales) + net.pos_s
        )

        hc = net.cov_in(
            torch.cat(cov_in, dim=-1)
        ) + net.pos_c

        att, w = net.cross(
            hs, hc, hc,
            need_weights=True,
            average_attn_weights=True
        )

        net.last_attn = w.detach()

        fused = net.cross_norm(hs + att)

        rep = torch.cat(
            [fused[:, -1], fused.mean(dim=1)], dim=-1
        )

        fut = net.fut_in(
            torch.cat([cov[:, L:], cal[:, L:]], dim=-1)
        )

        rep = rep.unsqueeze(1).expand(
            -1, net.H, -1
        )

        return torch.cat([rep, fut], dim=-1)

    def forward(self, b):
        raw = self.output_head(self._features(b))

        if self.mode == "mse":
            return raw.squeeze(-1)

        if self.mode == "quantile":
            return self._ordered_quantiles(raw)

        mean = raw[..., 0]
        quantiles = self._ordered_quantiles(raw[..., 1:])

        return torch.cat(
            [mean.unsqueeze(-1), quantiles], dim=-1
        )

    @staticmethod
    def _ordered_quantiles(raw):
        """Guarantee Q10 <= Q50 <= Q90."""

        q10 = raw[..., 0]
        q50 = q10 + F.softplus(raw[..., 1])
        q90 = q50 + F.softplus(raw[..., 2])

        return torch.stack(
            [q10, q50, q90], dim=-1
        )

    def loss(self, out, target):
        """Calculate the selected training objective."""

        if self.mode == "mse":
            return F.mse_loss(out, target)

        if self.mode == "quantile":
            return self._quantile_loss(out, target)

        mean = out[..., 0]
        quantiles = out[..., 1:]

        mse = F.mse_loss(mean, target)
        qloss = self._quantile_loss(quantiles, target)

        normalized_mse = mse / self.mse_scale
        normalized_quantile = qloss / self.quantile_scale

        return (
            self.lambda_mse * normalized_mse
            + (1.0 - self.lambda_mse) * normalized_quantile
        )

    def _quantile_loss(self, predictions, target):
        q = torch.tensor(
            self.quantiles,
            device=predictions.device,
            dtype=predictions.dtype
        ).view(1, 1, -1)

        error = target.unsqueeze(-1) - predictions

        pinball = torch.maximum(
            q * error,
            (q - 1.0) * error
        )

        return pinball.mean()

    def point(self, out):
        """Return the point prediction used by existing evaluation."""

        if self.mode == "mse":
            return out

        if self.mode == "quantile":
            return out[..., 1]

        return out[..., 0]
