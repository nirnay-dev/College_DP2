# Implementation Results Summary — Sleep-Based Stress Prediction (SaYoPillow)

## 1. Dataset Provenance & Structural Audit (`table1`–`table3`, `fig1`)
- **Dataset:** `SaYoPillow.csv` (630 instances, 9 columns).
- **Class Balance:** Exact uniform balance across 5 stress levels (`0–4`): `{0: 126, 1: 126, 2: 126, 3: 126, 4: 126}`.
- **Data Quality Issues Resolved:** Duplicate raw header (`sr` repeated at column 0 and column 6) disambiguated to `snoring_rate` and `sleep_hours`; 0 missing values; 0 duplicate rows.
- **Structural Finding:** All 8 features exhibit very strong correlation with `stress_level` (`|r| > 0.95`) and piecewise-disjoint class intervals (see `results/tables/table3_class_feature_ranges.csv`). Consequently, clean population accuracy approaches 100%, motivating nested CV, calibration, sensor noise/missingness stress-testing, attribution stability, and ablation.
- **Personalization Limitation:** No human subject IDs or timestamps exist in `SaYoPillow.csv`; real-world LOSO or human personalization cannot be validated on this file alone.

## 2. Leakage-Controlled 5×3 Nested Stratified CV Benchmark (`table4`, `fig2`, `fig3`)
| Model               |   Accuracy | Accuracy_95CI    |   Balanced_Acc |   Macro_Precision |   Macro_Recall |   Macro_F1 | Macro_F1_95CI    |   Weighted_F1 |   ROC_AUC_OvR |   Log_Loss |   Brier_Score |   ECE_10bin |
|:--------------------|-----------:|:-----------------|---------------:|------------------:|---------------:|-----------:|:-----------------|--------------:|--------------:|-----------:|--------------:|------------:|
| LDA                 |     1      | [1.0000, 1.0000] |         1      |            1      |         1      |     1      | [1.0000, 1.0000] |        1      |        1      |     0      |        0      |      0      |
| Extra Trees         |     1      | [1.0000, 1.0000] |         1      |            1      |         1      |     1      | [1.0000, 1.0000] |        1      |        1      |     0.001  |        0.0001 |      0.0009 |
| MLP                 |     1      | [1.0000, 1.0000] |         1      |            1      |         1      |     1      | [1.0000, 1.0000] |        1      |        1      |     0.0052 |        0.0001 |      0.0052 |
| SVM (RBF)           |     1      | [1.0000, 1.0000] |         1      |            1      |         1      |     1      | [1.0000, 1.0000] |        1      |        1      |     0.0263 |        0.0009 |      0.0259 |
| Logistic Regression |     1      | [1.0000, 1.0000] |         1      |            1      |         1      |     1      | [1.0000, 1.0000] |        1      |        1      |     0.3038 |        0.1194 |      0.2541 |
| LightGBM            |     0.9937 | [0.9873, 0.9984] |         0.9937 |            0.9937 |         0.9937 |     0.9937 | [0.9871, 0.9985] |        0.9937 |        0.9947 |     0.0536 |        0.012  |      0.015  |
| XGBoost             |     0.9921 | [0.9841, 0.9984] |         0.9921 |            0.9922 |         0.9921 |     0.9921 | [0.9844, 0.9984] |        0.9921 |        0.9959 |     0.1013 |        0.0212 |      0.0638 |
| Random Forest       |     0.9905 | [0.9825, 0.9968] |         0.9905 |            0.9905 |         0.9905 |     0.9905 | [0.9820, 0.9969] |        0.9905 |        0.9999 |     0.0202 |        0.0119 |      0.0044 |

## 3. Sensor Noise & Missingness Robustness (`table6`, `table7`, `fig4`)
### Gaussian Sensor Noise (α = 0.5σ)
| Model               |   Accuracy_Mean |   Macro_F1_Mean |   Macro_F1_Std |
|:--------------------|----------------:|----------------:|---------------:|
| Logistic Regression |          0.9013 |          0.9012 |         0.0239 |
| LDA                 |          0.799  |          0.7983 |         0.0335 |
| SVM (RBF)           |          0.9546 |          0.9541 |         0.0195 |
| Random Forest       |          0.8168 |          0.8146 |         0.0475 |
| Extra Trees         |          0.9149 |          0.9143 |         0.024  |
| XGBoost             |          0.5717 |          0.5704 |         0.045  |
| LightGBM            |          0.5581 |          0.5609 |         0.0467 |
| MLP                 |          0.8648 |          0.864  |         0.0378 |

### MCAR Missingness (25% Missing Sensor Readings) by Imputer
| Imputer          | Model               |   Accuracy_Mean |   Macro_F1_Mean |
|:-----------------|:--------------------|----------------:|----------------:|
| Median           | Logistic Regression |          0.7884 |          0.7843 |
| Median           | SVM (RBF)           |          0.8074 |          0.8012 |
| Median           | Random Forest       |          0.9302 |          0.9322 |
| Median           | XGBoost             |          0.7905 |          0.8039 |
| Median           | LightGBM            |          0.7878 |          0.7994 |
| Median           | MLP                 |          0.8312 |          0.8277 |
| KNN (k=5)        | Logistic Regression |          1      |          1      |
| KNN (k=5)        | SVM (RBF)           |          1      |          1      |
| KNN (k=5)        | Random Forest       |          0.9942 |          0.9942 |
| KNN (k=5)        | XGBoost             |          0.9942 |          0.9942 |
| KNN (k=5)        | LightGBM            |          0.9947 |          0.9947 |
| KNN (k=5)        | MLP                 |          1      |          1      |
| Iterative (MICE) | Logistic Regression |          0.946  |          0.9458 |
| Iterative (MICE) | SVM (RBF)           |          0.9661 |          0.9661 |
| Iterative (MICE) | Random Forest       |          0.9762 |          0.9764 |
| Iterative (MICE) | XGBoost             |          0.8868 |          0.8874 |
| Iterative (MICE) | LightGBM            |          0.8947 |          0.8947 |
| Iterative (MICE) | MLP                 |          0.936  |          0.9357 |

## 4. Multi-Method XAI, Stability & Feature Ablation (`table8`–`table10`, `fig5`–`fig8`)
- **Cross-Model SHAP Rank Agreement (Spearman ρ):** XGBoost vs. RF = `-0.3000`, XGBoost vs. LightGBM = `0.8750`, XGBoost SHAP vs. Permutation Importance = `0.8750`.
- **5-Fold XGBoost SHAP Rank Stability:** Mean pairwise Spearman ρ = `0.9459` (min = `0.9009`).

### Feature Attribution Comparison
| Readable_Label   |   XGB_Mean_Abs_SHAP |   RF_Mean_Abs_SHAP |   LGBM_Mean_Abs_SHAP |   XGB_Perm_Importance |
|:-----------------|--------------------:|-------------------:|---------------------:|----------------------:|
| Snoring (sr)     |             2.31905 |            0.04234 |              2.70469 |               0.60621 |
| Body Temp (t)    |             0.8942  |            0.04452 |              1.95181 |               0.28159 |
| Sleep Hrs (sr.1) |             0.01638 |            0.02412 |              0       |               0       |
| Respiration (rr) |             0       |            0.04542 |              0       |               0       |
| Limb Mov (lm)    |             0       |            0.03572 |              0       |               0       |
| SpO2 (bo)        |             0       |            0.03241 |              0       |               0       |
| REM (rem)        |             0       |            0.04614 |              0       |               0       |
| Heart Rate (hr)  |             0       |            0.04628 |              0       |               0       |

### Top-k Feature Ablation (Clean vs. Noisy α = 0.5σ)
| Feature_Set         |   Num_Features |   Clean_Accuracy |   Clean_Macro_F1 |   Noisy_a0.5_Accuracy |   Noisy_a0.5_Macro_F1 |
|:--------------------|---------------:|-----------------:|-----------------:|----------------------:|----------------------:|
| Top-1 SHAP features |              1 |           0.9889 |           0.9889 |                0.5508 |                0.5502 |
| Top-2 SHAP features |              2 |           0.9921 |           0.9921 |                0.5825 |                0.5779 |
| Top-3 SHAP features |              3 |           0.9921 |           0.9921 |                0.5857 |                0.5841 |
| Top-4 SHAP features |              4 |           0.9921 |           0.9921 |                0.5556 |                0.5551 |
| Top-6 SHAP features |              6 |           0.9921 |           0.9921 |                0.5413 |                0.5394 |
| Top-8 SHAP features |              8 |           0.9921 |           0.9921 |                0.5603 |                0.5581 |

## 5. Personalization Feasibility & PAN Baseline-Shift Simulation (`table11`, `fig9`)
> **Caveat:** Synthetic inter-individual offset simulation on `SaYoPillow.csv` (because real subject IDs are absent). Evaluates the PAN formula `F_personalized = (F_obs - Mean_user) / (Std_user + eps)` under controlled baseline shifts.

### Results at Moderate Inter-Individual Shift (δ = 0.5σ)
|   Shift_Severity_Delta_Std | Model               |   Global_NonPersonalized_Acc |   Global_NonPersonalized_F1 |   PAN_Normalized_Acc |   PAN_Normalized_F1 |   Delta_F1_Gain_PctPoints |
|---------------------------:|:--------------------|-----------------------------:|----------------------------:|---------------------:|--------------------:|--------------------------:|
|                        0.5 | Logistic Regression |                       0.9095 |                      0.9054 |               1      |              1      |                      9.46 |
|                        0.5 | SVM (RBF)           |                       0.9603 |                      0.9604 |               1      |              1      |                      3.96 |
|                        0.5 | Random Forest       |                       0.8524 |                      0.8497 |               0.9889 |              0.9888 |                     13.91 |
|                        0.5 | XGBoost             |                       0.6063 |                      0.5896 |               0.9921 |              0.9921 |                     40.25 |

## 6. Edge Deployment Profiling vs. Phase 1 Table 5.1 Targets (`table12`, `fig10`)
| Model               |   Nested_CV_Macro_F1_Pct |   Train_Time_s |   Inference_Latency_ms |   Model_Size_KB |   Model_Size_MB |   Peak_Inference_RAM_MB |   SHAP_Latency_ms |   LIME_Latency_ms | Meets_F1_Optimal_gt96.5   | Meets_SHAP_Optimal_lt150ms   | Meets_RAM_Optimal_lt15MB   |
|:--------------------|-------------------------:|---------------:|-----------------------:|----------------:|----------------:|------------------------:|------------------:|------------------:|:--------------------------|:-----------------------------|:---------------------------|
| Logistic Regression |                   100    |         0.0138 |                 0.1692 |            1.62 |          0.0016 |                  0.0241 |           nan     |              7.06 | True                      |                              | True                       |
| LDA                 |                   100    |         0.0018 |                 0.1826 |            2.4  |          0.0023 |                  0.0264 |           nan     |              6.39 | True                      |                              | True                       |
| SVM (RBF)           |                   100    |         0.0062 |                 0.1979 |            4.66 |          0.0046 |                  0.0175 |           nan     |              8.02 | True                      |                              | True                       |
| Random Forest       |                    99.05 |         0.1217 |                 3.5532 |          125.56 |          0.1226 |                  0.0272 |             0.243 |             11.27 | True                      | True                         | True                       |
| Extra Trees         |                   100    |         0.0782 |                 3.5193 |          269.6  |          0.2633 |                  0.0272 |             0.338 |             11.71 | True                      | True                         | True                       |
| XGBoost             |                    99.21 |         0.048  |                 0.4335 |          370.23 |          0.3616 |                  0.009  |             0.9   |              8.02 | True                      | True                         | True                       |
| LightGBM            |                    99.37 |         0.0981 |                 0.7194 |          895.64 |          0.8747 |                  0.0118 |             0.884 |             16.63 | True                      | True                         | True                       |
| MLP                 |                   100    |         0.233  |                 0.2029 |           98.97 |          0.0967 |                  0.1326 |           nan     |              6.91 | True                      |                              | True                       |

## 7. Generated Artifacts
- **CSV Tables:** `results/tables/table1_*.csv` through `table12_*.csv`
- **300 DPI Figures:** `results/figures/fig1_*.png` through `fig10_*.png`