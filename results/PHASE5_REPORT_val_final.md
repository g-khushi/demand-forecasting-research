# Phase 5: Joint Point and Multi-Quantile Forecasting

- Evaluation split: `val`
- Seeds: `[0, 1, 2]`
- Number of series: `100`
- Input history: `56` days
- Forecast horizon: `14` days
- Quantiles: `[0.1, 0.5, 0.9]`

## Training loss scales

### Seed 0

- MSE scale: `1.30326366`
- Quantile scale: `0.34651852`
- Reference method: `last_observation`
- Training windows: `20300`

### Seed 1

- MSE scale: `1.30326366`
- Quantile scale: `0.34651852`
- Reference method: `last_observation`
- Training windows: `20300`

### Seed 2

- MSE scale: `1.30326366`
- Quantile scale: `0.34651852`
- Reference method: `last_observation`
- Training windows: `20300`

## Lambda selection

| Seed | Selected lambda |
|---:|---:|
| 0 | 0.200 |
| 1 | 0.400 |
| 2 | 0.500 |

## Evaluation summary

Metrics are calculated on original unit-sales scale. MSE-only does not produce quantile intervals.

|                                      |   WAPE |     MAE |    RMSE |   pinball |   coverage80 |   width80 |   interval_score80 |
|:-------------------------------------|-------:|--------:|--------:|----------:|-------------:|----------:|-------------------:|
| ('mariod_v2_hybrid', 'block_14')     | 0.2822 | 145.347 | 454.444 |   47.0337 |       0.7682 |   483.922 |            759.54  |
| ('mariod_v2_hybrid', 'block_7')      | 0.2815 | 145.028 | 449.043 |   47.2696 |       0.7675 |   484.098 |            762.915 |
| ('mariod_v2_hybrid', 'clean')        | 0.2696 | 138.879 | 427.05  |   46.2496 |       0.7713 |   486.142 |            748.216 |
| ('mariod_v2_hybrid', 'combined')     | 0.3162 | 162.854 | 518.695 |   50.9213 |       0.7515 |   483.895 |            823.148 |
| ('mariod_v2_hybrid', 'delay_1')      | 0.3135 | 161.508 | 527.624 |   51.526  |       0.7563 |   488.766 |            837.051 |
| ('mariod_v2_hybrid', 'delay_3')      | 0.3019 | 155.532 | 498.314 |   50.1758 |       0.7578 |   495.817 |            811.118 |
| ('mariod_v2_hybrid', 'delay_7')      | 0.2893 | 149.02  | 478.581 |   48.6813 |       0.7673 |   497.675 |            791.545 |
| ('mariod_v2_hybrid', 'missing_10')   | 0.2759 | 142.143 | 435.099 |   46.8619 |       0.7692 |   482.56  |            756.718 |
| ('mariod_v2_hybrid', 'missing_30')   | 0.2931 | 150.985 | 468.325 |   48.2827 |       0.7653 |   480.475 |            774.684 |
| ('mariod_v2_hybrid', 'missing_50')   | 0.3022 | 155.654 | 488.265 |   49.0213 |       0.7617 |   477.998 |            788.716 |
| ('mariod_v2_hybrid', 'noise_high')   | 0.2781 | 143.263 | 441.338 |   46.618  |       0.7606 |   485.831 |            751.541 |
| ('mariod_v2_hybrid', 'noise_low')    | 0.2708 | 139.508 | 429.861 |   46.4824 |       0.7697 |   486.379 |            752.181 |
| ('mariod_v2_hybrid', 'outliers')     | 0.2852 | 146.931 | 452.852 |   48.414  |       0.7551 |   490.146 |            782.029 |
| ('mariod_v2_mse', 'block_14')        | 0.2953 | 152.108 | 457.811 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'block_7')         | 0.2987 | 153.839 | 460.249 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'clean')           | 0.2857 | 147.164 | 439.841 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'combined')        | 0.3354 | 172.756 | 526.899 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'delay_1')         | 0.324  | 166.907 | 520.374 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'delay_3')         | 0.3192 | 164.435 | 503.431 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'delay_7')         | 0.2998 | 154.454 | 476.481 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'missing_10')      | 0.2931 | 150.989 | 448.999 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'missing_30')      | 0.31   | 159.709 | 481.678 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'missing_50')      | 0.3191 | 164.387 | 496.368 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'noise_high')      | 0.2955 | 152.203 | 455.632 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'noise_low')       | 0.2877 | 148.179 | 442.473 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_mse', 'outliers')        | 0.2947 | 151.819 | 453.223 |  nan      |     nan      |   nan     |            nan     |
| ('mariod_v2_quantile', 'block_14')   | 0.254  | 130.844 | 424.438 |   45.0057 |       0.7707 |   404.674 |            695.95  |
| ('mariod_v2_quantile', 'block_7')    | 0.2597 | 133.763 | 437.384 |   46.1286 |       0.7674 |   401.986 |            715.043 |
| ('mariod_v2_quantile', 'clean')      | 0.2592 | 133.525 | 433.975 |   45.5104 |       0.77   |   408.126 |            697.688 |
| ('mariod_v2_quantile', 'combined')   | 0.2776 | 143.012 | 471.467 |   49.8359 |       0.7568 |   418.809 |            780.017 |
| ('mariod_v2_quantile', 'delay_1')    | 0.2872 | 147.93  | 500.513 |   51.5583 |       0.7569 |   418.243 |            807.097 |
| ('mariod_v2_quantile', 'delay_3')    | 0.2783 | 143.346 | 475.194 |   49.6746 |       0.7624 |   430.666 |            773.509 |
| ('mariod_v2_quantile', 'delay_7')    | 0.2737 | 140.979 | 480.728 |   48.3682 |       0.7634 |   422.669 |            746.152 |
| ('mariod_v2_quantile', 'missing_10') | 0.2594 | 133.627 | 431.31  |   45.6947 |       0.7676 |   403.105 |            702.708 |
| ('mariod_v2_quantile', 'missing_30') | 0.2646 | 136.286 | 442.705 |   46.9042 |       0.7662 |   400.189 |            725.696 |
| ('mariod_v2_quantile', 'missing_50') | 0.2634 | 135.662 | 442.049 |   47.1737 |       0.7677 |   401.838 |            736.901 |
| ('mariod_v2_quantile', 'noise_high') | 0.2609 | 134.399 | 430.155 |   45.9702 |       0.7561 |   411.308 |            707.112 |
| ('mariod_v2_quantile', 'noise_low')  | 0.2605 | 134.195 | 436.734 |   45.7073 |       0.7687 |   409.155 |            700.241 |
| ('mariod_v2_quantile', 'outliers')   | 0.2719 | 140.064 | 444.815 |   48.2328 |       0.7318 |   422.37  |            746.662 |

## Methodological notes

- Loss scales are calculated from training windows only.
- Lambda selection uses validation losses only.
- The calibration split is reserved for Phase 6.
- The test split is not used for model selection.
- Quantile-only point forecasts use Q50.
- Hybrid point forecasts use the Mean output.
- MSE-only has no trained quantile heads.
- Results are empirical and do not establish distribution-free coverage guarantees.
