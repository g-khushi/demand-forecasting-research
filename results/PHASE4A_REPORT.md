# Phase 4A Report: MARiOD Diagnosis, `mariod_v2`, and 2×2 Controlled Ablation

## 1. Phase 3 Preservation & Experimental Parity
- All Phase 3 outputs (`results/baseline_results_phase3_multiseed_seed*.csv`, `results/summary_mean_std.csv`, `checkpoints/mariod_seed*.pt`, `checkpoints/mariod_exodrop_seed*.pt`, `checkpoints/tft_seed*.pt`) remain unmodified.
- Modified Phase 3 source files were backed up to `backups/phase3_pre_phase4a/`.
- `DEFAULT_MODELS` in `models/__init__.py` remains `['seasonal_naive', 'lightgbm', 'tft', 'mariod', 'mariod_exodrop']`.
- All Phase 4A experiments use identical dataset (`100` series × `958` days), chronological splits (`val_start=678`, `cal_start=762`, `test_start=846`), windowing (`in_len=56`, `horizon=14`), `epochs=30` (`patience=6`), 13 degradation scenarios, and seeds `0, 1, 2`.

---

## 2. Objective 1: Validation-Only Diagnosis of Original `mariod` vs `mariod_v2` (Seed 0)
From `results/mariod_diagnosis_seed0.csv` and `results/mariod_diag_per_horizon_seed0.csv`:

| Model | Covariate Setting | Val WAPE | Val RMSLE | Bias Ratio | Best Val Loss | Epochs Run | Future Attn Mass |
|---|---|---:|---:|---:|---:|---:|---:|
| `seasonal_naive` | — | 0.3069 | 1.1836 | 1.0096 | — | — | — |
| `mariod` | `clean` | 0.3477 | 1.0017 | 0.8554 | 2.1272 | 7 | 0.1802 |
| `mariod` | `cov_zeroed` | 0.3498 | 1.0014 | 0.8254 | 2.1272 | 7 | — |
| `mariod` | `cov_shuffled_across_series` | 0.3497 | 1.0031 | 0.8423 | 2.1272 | 7 | — |
| `mariod\|history-only-trained` | `clean` | 0.3406 | 1.0069 | 0.8903 | 2.0991 | 7 | — |
| `mariod_v2` | `clean` | **0.3229** | **0.9072** | **0.9891** | **1.8135** | 9 | 0.1926 |
| `mariod_v2` | `cov_zeroed` | 0.3618 | 0.9908 | 0.9950 | 1.8135 | 9 | — |
| `mariod_v2` | `cov_shuffled_across_series` | 0.3383 | 0.9384 | 0.9549 | 1.8135 | 9 | — |
| `mariod_v2\|history-only-trained` | `clean` | 0.3479 | 0.9784 | 0.7657 | 2.0339 | 7 | — |

**Diagnostic Findings:**
1. **Original `mariod` ignores covariates:** Clean, zeroed, and shuffled covariates yield nearly identical validation WAPE (`0.3477`, `0.3498`, `0.3497`), and training with zeroed covariates scores slightly better (`0.3406`, `best_val_loss = 2.0991`).
2. **Epoch-1 collapse & under-prediction bias:** Original `mariod` reaches its minimum validation loss at epoch 1 and worsens monotonically thereafter, with `bias_ratio = 0.8554`.
3. **`mariod_v2` activates covariate usage and removes validation bias:** Validation WAPE drops `0.3477 → 0.3229`, `best_val_loss` drops `2.1272 → 1.8135` (epoch 3), `bias_ratio` improves to `0.9891`, and zeroing covariates at inference hurts WAPE (`0.3229 → 0.3618`).

---

## 3. Controlled 2×2 Ablation (Seeds 0, 1, 2)
Configurations:
- **A (`mariod`)**: `horizon_aware_head=False`, `norm_first=False`
- **B (`mariod_haware`)**: `horizon_aware_head=True`, `norm_first=False`
- **C (`mariod_prenorm`)**: `horizon_aware_head=False`, `norm_first=True`
- **D (`mariod_v2`)**: `horizon_aware_head=True`, `norm_first=True`

### 3.1 Validation Accuracy & Training Stability (Mean ± Std over 3 Seeds)
From `results/ablation_val_per_seed_phase4a.csv`:

| Config | Horizon-Aware | Pre-LN | Val WAPE | Val RMSLE | Best Val Loss | Best Epoch | Epochs Run |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: `mariod` | OFF | OFF | `0.3368 ± 0.0204` | `0.9821 ± 0.0047` | `2.0546 ± 0.0136` | `1.00 ± 0.00` | `7.00 ± 0.00` |
| B: `mariod_haware` | ON | OFF | `0.3066 ± 0.0379` | **`0.8993 ± 0.0102`** | **`1.8073 ± 0.0246`** | `2.67 ± 0.58` | `8.67 ± 0.58` |
| C: `mariod_prenorm` | OFF | ON | `0.3263 ± 0.0119` | `0.9840 ± 0.0101` | `2.0663 ± 0.0134` | `1.00 ± 0.00` | `7.00 ± 0.00` |
| D: `mariod_v2` | ON | ON | **`0.2905 ± 0.0056`** | `0.9016 ± 0.0123` | `1.8225 ± 0.0515` | `2.33 ± 0.58` | `8.33 ± 0.58` |

### 3.2 Test Clean & Degradation WAPE (Mean ± Std over 3 Seeds)
From `results/summary_mean_std_phase4a_ablation.csv`:

| Scenario | A: `mariod` | B: `mariod_haware` | C: `mariod_prenorm` | D: `mariod_v2` |
|---|---:|---:|---:|---:|
| `clean` | `0.2544 ± 0.0074` | `0.2266 ± 0.0162` | `0.2474 ± 0.0179` | **`0.2241 ± 0.0235`** |
| `missing_10` | `0.2540 ± 0.0084` | `0.2305 ± 0.0163` (+1.7%) | `0.2470 ± 0.0178` | **`0.2271 ± 0.0235`** (+1.4%) |
| `missing_30` | `0.2530 ± 0.0105` | `0.2355 ± 0.0159` (+3.9%) | `0.2463 ± 0.0176` | **`0.2323 ± 0.0222`** (+3.7%) |
| `missing_50` | `0.2525 ± 0.0126` | `0.2392 ± 0.0154` (+5.5%) | `0.2459 ± 0.0172` | **`0.2374 ± 0.0222`** (+6.0%) |
| `delay_1` | `0.2540 ± 0.0077` | `0.2388 ± 0.0128` (+5.4%) | `0.2472 ± 0.0178` | **`0.2327 ± 0.0164`** (+3.8%) |
| `delay_3` | `0.2533 ± 0.0071` | `0.2472 ± 0.0177` (+9.1%) | `0.2472 ± 0.0174` | **`0.2396 ± 0.0207`** (+6.9%) |
| `delay_7` | `0.2542 ± 0.0074` | `0.2276 ± 0.0166` (+0.4%) | `0.2473 ± 0.0180` | **`0.2244 ± 0.0229`** (+0.1%) |
| `noise_low` | `0.2544 ± 0.0074` | `0.2282 ± 0.0158` (+0.7%) | `0.2474 ± 0.0178` | **`0.2250 ± 0.0230`** (+0.4%) |
| `noise_high` | `0.2534 ± 0.0076` | `0.2487 ± 0.0187` (+9.8%) | `0.2479 ± 0.0170` | **`0.2308 ± 0.0200`** (+3.0%) |
| `block_7` | `0.2541 ± 0.0091` | `0.2351 ± 0.0161` (+3.7%) | `0.2469 ± 0.0178` | **`0.2305 ± 0.0215`** (+2.9%) |
| `block_14` | `0.2539 ± 0.0091` | `0.2351 ± 0.0160` (+3.7%) | `0.2467 ± 0.0177` | **`0.2314 ± 0.0230`** (+3.3%) |
| `outliers` | `0.2541 ± 0.0079` | `0.2745 ± 0.0422` (+21.1%) | `0.2498 ± 0.0154` | **`0.2364 ± 0.0240`** (+5.5%) |
| `combined` | `0.2523 ± 0.0111` | `0.2632 ± 0.0182` (+16.2%) | **`0.2465 ± 0.0169`** | `0.2483 ± 0.0210` (+10.8%) |

*(Note: Under the original Phase 3 multi-model run order where `tft` ran earlier in the same PyTorch RNG sequence, Phase 3 `mariod` achieved `0.2420 ± 0.0186` on clean test; in standalone ablation runs, `mariod` achieved `0.2544 ± 0.0074`.)*

---

## 4. Attribution & Decision for Phase 4B
1. **The `horizon_aware_head` is the primary driver of accuracy and convergence:** Adding it alone (`mariod_haware`) drops validation loss (`2.0546 → 1.8073`), shifts best epoch from `1.0` to `2.67`, improves validation WAPE (`0.3368 → 0.3066`), and cuts clean test WAPE (`0.2544 → 0.2266`). Pre-LayerNorm alone (`mariod_prenorm`) still collapses at epoch 1 (`best_val_loss = 2.0663`) and remains weak (`0.2474`).
2. **Pre-LayerNorm (`norm_first=True`) stabilizes validation and cushions extreme noise/outliers:** Combining both in `mariod_v2` lowers validation WAPE further (`0.2905`) with **6.8× smaller validation seed std** (`0.0056` vs `0.0379` for `mariod_haware`) and dramatically reduces sensitivity to `outliers` (`+21.1% → +5.5%`) and `noise_high` (`+9.8% → +3.0%`).
3. **Comparison against Phase 3 baselines:** Despite improving over original `mariod`, `mariod_v2` (`0.2241 ± 0.0235`) still trails `seasonal_naive` (`0.1972`), `lightgbm` (`0.1518 ± 0.0015`), and `tft` (`0.1486 ± 0.0018`), and degrades `+10.8%` under `combined` corruption because covariate fusion has no reliability weighting yet.
4. **Architecture carried forward to Phase 4B:** `mariod_v2` (`horizon_aware_head=True, norm_first=True`) is the clear, defensible base architecture on which to integrate **Phase 4B (availability/freshness/consistency indicators, reliability estimation, RA-CMA, and modality gating)**.
