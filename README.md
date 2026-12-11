# Demand Forecasting Research - Phase 3 (data + baselines)

## Run on Google Colab (GPU) 
```
!git clone <your repo> && cd Demand_Forecasting_Research && pip install -r requirements.txt
# Kaggle: upload kaggle.json, then
!kaggle competitions download -c store-sales-time-series-forecasting -p data/raw && cd data/raw && unzip -o *.zip
!python src/../run_baselines.py --models seasonal_naive lightgbm tft mariod mariod_exodrop --seed 0
```
Smoke test without Kaggle: `python tools/make_synthetic_favorita.py && python run_baselines.py --raw_dir data/raw_synthetic --n_series 40 --epochs 2`

## Layout
src/ preprocessing, feature_engineering, degradation, dataset, train, metrics, eda
models/ seasonal_naive, lightgbm_model, tft (TFT-lite), mariod_baseline (+ exogenous dropout flag)
run_baselines.py -> results/baseline_results_<tag>.csv and degradation_sensitivity_<tag>.csv

## Design decisions (state these in the paper)
* Models train on CLEAN covariates and are tested on identical degraded copies (deterministic per scenario).
* Scaling statistics use the training period only. Windows' targets lie entirely inside their split.
* onpromotion is known-future; oil and transactions are past-only (no leakage). Edit `known_future` in config.
* Missing values are imputed with the training mean (0 in standardised space) for ALL models; no mask unless `use_mask: true`.
* Degradation is applied to covariates only, never to sales history.
* Not yet implemented: SARIMA, DeepAR, PatchTST (optional in plan).
