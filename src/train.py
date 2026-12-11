"""Generic trainer / predictor shared by all PyTorch models.
Phase 4B additions: reliability features (`rel`) for models with needs_rel, and optional
degradation augmentation (aug=True): fresh random degradation every epoch; model selection
then uses validation windows under {clean, missing_30, combined} (VALIDATION data only)."""
from __future__ import annotations
import copy, json, os, time
import numpy as np
import torch
from .dataset import make_batch, iter_batches
from .degradation import apply_scenario, sample_train_ops, scenario_lag
from .reliability import reliability_features


def _to(b, dev): return {k: v.to(dev) for k, v in b.items()}


class TorchForecaster:
    def __init__(self, name, net, cfg, seed=0, device=None, aug=False):
        self.name, self.net, self.cfg, self.seed, self.aug = name, net, cfg, seed, aug
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net.to(self.dev)
        self.L, self.H = cfg["data"]["in_len"], cfg["data"]["horizon"]
        self.needs_rel = bool(getattr(net, "needs_rel", False))
        self.history, self.last_null_mass = [], None

    def _rel(self, cov, lag=0):
        return reliability_features(cov, lag, **self.cfg.get("reliability", {})) if self.needs_rel else None

    def _batch(self, panel, w, cov, idx, rel=None):
        return _to(make_batch(panel, w[idx], cov, self.L, self.H, rel), self.dev)

    def _val_sets(self, panel, clean):
        if not self.aug:
            return [(clean, self._rel(clean))]
        sc, seed = self.cfg["degradation"]["scenarios"], self.cfg["degradation"]["seed"] + 777
        out = []
        for n in ("clean", "missing_30", "combined"):
            if n in sc:
                cv = apply_scenario(clean, sc[n], seed, n); out.append((cv, self._rel(cv, scenario_lag(sc[n]))))
        return out

    @torch.no_grad()
    def _val_loss(self, panel, w, sets):
        self.net.eval(); tot, n = 0.0, 0
        for cov, rel in sets:
            for idx in iter_batches(len(w), 1024, False):
                b = self._batch(panel, w, cov, idx, rel)
                tot += self.net.loss(self.net(b), b["target"]).item() * len(idx); n += len(idx)
        return tot / n

    def fit(self, panel, train_w, val_w, cov=None, save_ckpt=True, artifact_tag=None):
        clean = panel.cov_scaled if cov is None else cov    # `cov` override is for ablations only
        self.history = []
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        t = self.cfg["train"]
        opt = torch.optim.AdamW(self.net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
        rel_clean, vsets = self._rel(clean), self._val_sets(panel, clean)
        best, best_state, bad = float("inf"), None, 0
        for ep in range(t["epochs"]):
            cov_ep, rel_ep = clean, rel_clean
            if self.aug:
                ops, lag = sample_train_ops(rng)
                if ops:
                    cov_ep = apply_scenario(clean, ops, int(rng.integers(1_000_000_000)), "train")
                    rel_ep = self._rel(cov_ep, lag)
            self.net.train(); t0, tot, n = time.time(), 0.0, 0
            for idx in iter_batches(len(train_w), t["batch_size"], True, rng):
                b = self._batch(panel, train_w, cov_ep, idx, rel_ep)
                loss = self.net.loss(self.net(b), b["target"])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), t["grad_clip"]); opt.step()
                tot += loss.item() * len(idx); n += len(idx)
            vl = self._val_loss(panel, val_w, vsets); sched.step(vl)
            self.history.append({"epoch": ep + 1, "train_loss": tot / n, "val_loss": vl})
            print(f"  [{self.name}] epoch {ep+1:02d} train {tot/n:.4f} val {vl:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if vl < best - 1e-5: best, best_state, bad = vl, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= t["patience"]: break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        suffix = artifact_tag if artifact_tag else f"seed{self.seed}"
        if save_ckpt:
            os.makedirs(self.cfg["paths"]["ckpt_dir"], exist_ok=True)
            torch.save(best_state, os.path.join(self.cfg["paths"]["ckpt_dir"], f"{self.name}_{suffix}.pt"))
        os.makedirs(self.cfg["paths"]["results_dir"], exist_ok=True)      # loss curves
        with open(os.path.join(self.cfg["paths"]["results_dir"], f"history_{self.name}_{suffix}.json"), "w") as f:
            json.dump(self.history, f)
        return self

    @torch.no_grad()
    def predict(self, panel, windows, cov, with_quantiles=False, rel=None):
        if self.needs_rel and rel is None: rel = self._rel(cov)
        self.net.eval(); pts, qs, nm = [], [], []
        for idx in iter_batches(len(windows), 1024, False):
            out = self.net(self._batch(panel, windows, cov, idx, rel))
            pts.append(self.net.point(out).cpu().numpy())
            if out.ndim == 3: qs.append(out.cpu().numpy())
            if getattr(self.net, "null_mass", None) is not None: nm.append(float(self.net.null_mass))
        self.last_null_mass = float(np.mean(nm)) if nm else None
        point = panel.inverse_y(np.concatenate(pts), windows[:, 0])
        if with_quantiles and qs:
            return point, panel.inverse_y(np.concatenate(qs), windows[:, 0])
        return point
