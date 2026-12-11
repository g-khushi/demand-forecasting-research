# Phase 4B Report: Reliability Indicators & RA-CMA (Research Gap 1)

## 1. Implementation & Verification
- **New / updated modules:**
  - `src/reliability.py`: causal `(availability, freshness, consistency)` indicators in `[0, 1]` using only past observations (`<= t`), with known feed publication lag (`scenario_lag`) as metadata for freshness.
  - `models/ra_cma.py`: `RAMariod` on top of `mariod_v2` (`horizon_aware_head=True, norm_first=True`), implementing `scaled_inputs` (simpler reliability control), `heuristic` RA-CMA, and `learnable` RA-CMA (`log(R + eps)` attention bias + modality-level gating + learned null-token fallback).
  - `src/degradation.py`, `src/dataset.py`, `src/train.py`, `models/__init__.py`, `run_phase4b.py`, `tools/audit_4b.py`: full `_aug` training-time random degradation support and validation-first protocol (`--final` required for test split).
- **Audits passed:**
  - `tools/audit_pipeline.py`: 12/12 checks passed.
  - `tools/audit_4b.py`: 9/9 checks passed (causality, availability/freshness/consistency properties, no horizon leakage for unknown-future channels, history-only fallback when all covariates are missing, null-token attention rising from `0.014` clean to `0.931` all-missing).
- **Experimental parity:** `100` series × `958` days (`val_start=678`, `cal_start=762`, `test_start=846`), `in_len=56`, `horizon=14`, `epochs=30` (`patience=6`), 13 degradation scenarios, seeds `0, 1, 2`. All Phase 3 and Phase 4A artifacts remain unmodified.

---

## 2. Three-Seed Validation Sweep (`results/phase4b_val_full.csv`)
Mean WAPE across seeds `0, 1, 2` (`1,100` validation windows):

| Model | Clean (mean ± std) | `missing_50` | `delay_3` | `noise_high` | `outliers` | `combined` | `combined` vs Clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm` | `0.2275 ± 0.0020` | `0.2390` | `0.2601` | `0.2390` | `0.2356` | `0.2575` | `+13.2%` |
| `tft` | `0.2279 ± 0.0055` | `0.2377` | `0.2433` | `0.2371` | `0.2297` | `0.2456` | `+7.8%` |
| `seasonal_naive` | `0.3069 ± 0.0000` | `0.3069` | `0.3069` | `0.3069` | `0.3069` | `0.3069` | `0.0%` |
| `mariod_v2_exodrop` | `0.3035 ± 0.0230` | `0.3231` | `0.3336` | `0.3143` | `0.3112` | `0.3395` | `+11.9%` |
| `mariod_v2_scaled` (control) | `0.3039 ± 0.0153` | `0.3301` | `0.3252` | `0.3179` | **`0.3061`** | **`0.3333`** | `+9.7%` |
| `mariod_v2_mask` (control) | `0.3055 ± 0.0244` | `0.3516` | `0.3339` | `0.3122` | `0.3155` | `0.3583` | `+17.3%` |
| `mariod_v2_ra_heur` | `0.3062 ± 0.0076` | `0.3330` | `0.3327` | `0.3160` | `0.3153` | `0.3369` | `+10.0%` |
| `mariod_v2` | `0.3072 ± 0.0089` | `0.3281` | `0.3316` | `0.3182` | `0.3238` | `0.3403` | `+10.8%` |
| `mariod_v2_aug` | `0.3347 ± 0.0534` | `0.3475` | `0.3625` | `0.3408` | `0.3414` | `0.3659` | `+9.3%` |
| `mariod_v2_scaled_aug` | `0.3392 ± 0.0087` | `0.3477` | `0.3530` | `0.3477` | `0.3425` | `0.3555` | `+4.8%` |
| `mariod_v2_ra_learn_aug` | `0.3861 ± 0.1004` | `0.3812` | `0.4115` | `0.3910` | `0.3932` | `0.4009` | `+3.8%` |
| `mariod_v2_ra_heur_aug` | `0.3931 ± 0.0688` | `0.3505` | `0.3857` | `0.4110` | `0.4060` | `0.3598` | `-8.5%` |

---

## 3. Three-Seed Final Test Evaluation (`results/phase4b_test_final.csv`, `--split test --final`)
Mean WAPE across seeds `0, 1, 2` (`1,500` test windows; summary in `results/summary_mean_std_phase4b_test.csv` and `results/phase4b_test_sensitivity_final.csv`):

| Model | Clean (mean ± std) | `missing_50` | `delay_3` | `noise_high` | `outliers` | `combined` | `combined` vs Clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm` | `0.1518 ± 0.0015` | `0.1599` | `0.1660` | `0.1647` | `0.1622` | `0.1696` | `+11.7%` |
| `tft` | `0.1558 ± 0.0134` | `0.1609` | `0.1683` | `0.1652` | `0.1596` | `0.1704` | `+9.3%` |
| `seasonal_naive` | `0.1972 ± 0.0000` | `0.1972` | `0.1972` | `0.1972` | `0.1972` | `0.1972` | `0.0%` |
| `mariod_v2_scaled` (control) | **`0.2091 ± 0.0181`** | **`0.2208`** | **`0.2242`** | **`0.2201`** | **`0.2128`** | **`0.2276`** | `+8.8%` |
| `mariod_v2` | `0.2183 ± 0.0043` | `0.2316` | `0.2388` | `0.2344` | `0.2430` | `0.2495` | `+14.3%` |
| `mariod_v2_mask` (control) | `0.2212 ± 0.0254` | `0.2348` | `0.2351` | `0.2343` | `0.2378` | `0.2471` | `+11.7%` |
| `mariod_v2_ra_heur` | `0.2248 ± 0.0266` | `0.2330` | `0.2386` | `0.2330` | `0.2370` | `0.2386` | **`+6.2%`** |
| `mariod_v2_exodrop` | `0.2285 ± 0.0153` | `0.2349` | `0.2449` | `0.2359` | `0.2408` | `0.2495` | `+9.2%` |
| `mariod_v2_aug` | `0.2626 ± 0.0438` | `0.2603` | `0.2738` | `0.2652` | `0.2677` | `0.2712` | `+3.2%` |
| `mariod_v2_scaled_aug` | `0.2704 ± 0.0107` | `0.2741` | `0.2796` | `0.2774` | `0.2731` | `0.2796` | `+3.4%` |
| `mariod_v2_ra_learn_aug` | `0.2714 ± 0.0176` | `0.2745` | `0.2911` | `0.2829` | `0.2898` | `0.2939` | `+8.3%` |
| `mariod_v2_ra_heur_aug` | `0.3058 ± 0.0771` | `0.2723` | `0.2985` | `0.3245` | `0.3330` | `0.2803` | `-8.3%` |

**Mean null-token attention mass (`test`):**
- `mariod_v2_ra_heur`: `0.013` (clean) → `0.025` (`missing_50`) → `0.031` (`combined`).
- `mariod_v2_ra_learn_aug`: `0.015` (clean) → `0.014` (`missing_50`) → `0.014` (`combined`).

---

## 4. Honest Research Assessment (Gap 1)
1. **Heuristic RA-CMA (`mariod_v2_ra_heur`) halves relative degradation vs `mariod_v2` and beats ExoDrop & `_aug`:**
   - Relative WAPE increase under `combined` degradation drops from **`+14.3%`** (`mariod_v2`) and **`+9.2%`** (`mariod_v2_exodrop`) to **`+6.2%`** (`mariod_v2_ra_heur`), and absolute `combined` WAPE improves (`0.2386` vs `0.2495` for both `mariod_v2` and `mariod_v2_exodrop`, and `0.2712` for `mariod_v2_aug`).
2. **However, Research Gap 1 is NOT conclusively solved:**
   - **A simpler reliability control (`mariod_v2_scaled`) outperformed full RA-CMA (`mariod_v2_ra_heur`) across both validation and test:** `mariod_v2_scaled` achieved **`0.2091`** clean and **`0.2276`** combined test WAPE (plus `0.2128` on `outliers`), beating `mariod_v2_ra_heur` (`0.2248` clean / `0.2386` combined) with lower seed std (`0.0181` vs `0.0266`). Simply scaling covariate values by `(availability * freshness * consistency)` outperformed adding `log(R + eps)` attention bias + null fallback.
   - **Training-time augmentation (`_aug`) and `mariod_v2_ra_learn_aug` failed to converge cleanly:** Random degradation every epoch caused early-stopping collapse (`best_val_loss` at epoch 1–2), raising clean WAPE to `0.2626–0.3058`. In `mariod_v2_ra_learn_aug` (`0.2714` clean, `0.2939` combined), `null_attn_mass` stayed flat at `0.014–0.015`, losing to both `mariod_v2_aug` and `mariod_v2_exodrop`.
   - **Baseline gap remains open:** Even the best MARiOD variant (`mariod_v2_scaled` at `0.2091`) still trails `seasonal_naive` (`0.1972`), `tft` (`0.1558`), and `lightgbm` (`0.1518`).

## 5. Handover Notes for Phase 5
- **Clean state on `main`:** Phase 3, Phase 4A, and Phase 4B are all complete and saved under separate result tags (`phase3_multiseed`, `phase4a`, `phase4a_ablation`, `phase4b_val_full`, `phase4b_test_final`).
- **Recommended next steps before/during Phase 5:**
  1. Investigate why `MariodBaseline` overfits at epochs 1–3 (e.g., lack of per-series static embeddings or higher learning rate/capacity vs `TFTLite`), since fixing the base forecaster will carry over directly to reliability modules.
  2. Carry `mariod_v2_scaled` alongside `mariod_v2_ra_heur` as the reliability baseline, and note that learnable RA-CMA needs a warmup/curriculum or reliability-specific supervision rather than raw epoch-1 random corruption.
