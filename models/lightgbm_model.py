import numpy as np
import lightgbm as lgb
from src.feature_engineering import lgbm_features


class LightGBMForecaster:
    """Global direct multi-horizon LightGBM (horizon is a feature). Trained once on CLEAN
    covariates; at test time it receives whatever (possibly degraded) covariates are given."""
    name = "lightgbm"

    def __init__(self, cfg, seed=0):
        self.cfg, self.H, self.seed = cfg, cfg["data"]["horizon"], seed
        self.model = None

    def fit(self, panel, train_w, val_w):
        p = self.cfg["lightgbm"]
        tw = train_w[:: max(1, p["train_stride"] // self.cfg["data"]["train_stride"])]
        Xtr, ytr = lgbm_features(panel, tw, panel.cov_scaled, self.H)
        Xva, yva = lgbm_features(panel, val_w, panel.cov_scaled, self.H)
        self.model = lgb.LGBMRegressor(
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
            num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"],
            subsample=p["subsample"], subsample_freq=1, colsample_bytree=p["colsample_bytree"],
            random_state=self.seed, verbose=-1)
        self.model.fit(Xtr, ytr, eval_set=[(Xva, yva)],
                       callbacks=[lgb.early_stopping(p["early_stopping_rounds"], verbose=False)])
        return self

    def predict(self, panel, windows, cov):
        X, _ = lgbm_features(panel, windows, cov, self.H)
        pred = self.model.predict(X).reshape(self.H, len(windows)).T
        return panel.inverse_y(pred, windows[:, 0])
