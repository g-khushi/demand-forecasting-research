import numpy as np


class SeasonalNaive:
    """y_hat[t+h] = y[t + h - 7*ceil((h+1)/7)]  (same weekday, last observed week).
    Uses sales history only, so it is by construction immune to covariate degradation."""
    name = "seasonal_naive"

    def __init__(self, cfg, period=7):
        self.H, self.period = cfg["data"]["horizon"], period

    def fit(self, panel, train_w, val_w): return self

    def predict(self, panel, windows, cov=None):
        s, t = windows[:, 0], windows[:, 1]
        h = np.arange(self.H)
        back = self.period * np.ceil((h + 1) / self.period).astype(int)
        return panel.sales[s[:, None], t[:, None] + h[None, :] - back[None, :]]
