from .seasonal_naive import SeasonalNaive
from .lightgbm_model import LightGBMForecaster
from .mariod_baseline import MariodBaseline
from .tft import TFTLite
from .ra_cma import RAMariod

DEFAULT_MODELS = ["seasonal_naive", "lightgbm", "tft", "mariod", "mariod_exodrop"]
ABLATION_MODELS = ["mariod_haware", "mariod_prenorm"]
_V2 = ["mariod_v2", "mariod_v2_exodrop", "mariod_v2_mask", "mariod_v2_scaled", "mariod_v2_ra_heur", "mariod_v2_ra_learn"]
ALL_MODELS = DEFAULT_MODELS + ABLATION_MODELS + _V2 + [n + "_aug" for n in ["tft"] + _V2]
# Suffix "_aug" = same model trained with random degradation augmentation (fair control for RA-CMA).


def build_forecaster(name, cfg, n_cov, n_cal, seed=0):
    from src.train import TorchForecaster
    from src.feature_engineering import COV_NAMES
    aug = name.endswith("_aug"); base = name[:-4] if aug else name
    m, d = cfg["models"], cfg["data"]
    kw = dict(in_len=d["in_len"], horizon=d["horizon"], n_cov=n_cov, n_cal=n_cal, d_model=m["d_model"],
              n_heads=m["n_heads"], dropout=m["dropout"], use_mask=m["use_mask"])
    big = dict(n_layers=m["n_layers"], d_ff=m["d_ff"])
    v2 = dict(horizon_aware_head=True, norm_first=True)
    kf = [bool(d["known_future"][n]) for n in COV_NAMES]
    tf = lambda net: TorchForecaster(name, net, cfg, seed, aug=aug)
    if base == "seasonal_naive": return SeasonalNaive(cfg)
    if base == "lightgbm": return LightGBMForecaster(cfg, seed)
    if base == "tft": return tf(TFTLite(quantiles=m["quantiles"], **kw))
    if base == "mariod": return tf(MariodBaseline(exog_dropout=0.0, **big, **kw))
    if base == "mariod_exodrop": return tf(MariodBaseline(exog_dropout=m["exog_dropout"], **big, **kw))
    if base == "mariod_haware": return tf(MariodBaseline(exog_dropout=0.0, horizon_aware_head=True, norm_first=False, **big, **kw))
    if base == "mariod_prenorm": return tf(MariodBaseline(exog_dropout=0.0, horizon_aware_head=False, norm_first=True, **big, **kw))
    if base == "mariod_v2": return tf(MariodBaseline(exog_dropout=0.0, **big, **v2, **kw))
    if base == "mariod_v2_exodrop": return tf(MariodBaseline(exog_dropout=m["exog_dropout"], **big, **v2, **kw))
    if base == "mariod_v2_mask": return tf(MariodBaseline(exog_dropout=0.0, **big, **v2, **{**kw, "use_mask": True}))
    ra = {"mariod_v2_scaled": "scaled_inputs", "mariod_v2_ra_heur": "heuristic", "mariod_v2_ra_learn": "learnable"}
    if base in ra: return tf(RAMariod(known_future=kf, ra_mode=ra[base], exog_dropout=0.0, **big, **kw))
    raise ValueError(name)
