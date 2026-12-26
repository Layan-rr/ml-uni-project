# ml-uni-project

###Step 1: 
[view Step 1 Notebook](./step1_189460_lujain.ipynb)

###Step 2:
[view Step 2 Notebook](./step2_188852_layan.ipynb)

###Step 3 part 1:
[view Step 3 part 1 Notebook](./step3_part1_190055_Maria.ipynb)

###Step 3 part 2:
[view Step 3 part 2 Notebook](./Step3_188852_layan.ipynb)

###Step 3 part 3:
[view Step 3 part 3 Notebook](./Step3_187465_yara.ipynb)

###Step 4:
[view Step 4 Notebook](./step4_190055_Maria.ipynb)

###Step 5:
[view Step 5 Notebook](./step5_187465_yara.ipynb)

###Step 6:
[view Step 6 Notebook](./step6_190055_Maria.ipynb)

###Step 7:
[view Step 7 Notebook](./step7_188852_layan.ipynb)

###Step 8 and 9:
[view Step 8 and 9 Notebook](./Step8_188852_layan.ipynb)

###Step 10 and 11:
[view Step 10 and 11 Notebook](./step10&11_190055_Maria.ipynb)

# phase 2 :-

###Step1 ,2, 3:
[view Step 1,2,3 Notebook](./phase2_step1_190055_maria.ipynb)

###Step4:
[view Step 4 Notebook](./phase2_step4_layan.ipynb)

###step5:
[view Step 5 Notebook](./phase2_step5_layan.ipynb)

###step6:
[view Step 6 Notebook](./phase2_188852_layan_step6KNN.ipynb)

###step7:
[view Step 7 Notebook](./phase2_step5_190055_maria.ipynb)

###step8:
[view Step 8 Notebook](./phase2_step8_187465_YARA.ipynb)

###step9:
[view Step 9 Notebook](./phase2_layan_9dtree.ipynb)

###step10:
[view Step 10 Notebook](./Phase2_Step10_1874645_Yara.ipynb)

###step11:
[view Step 11 Notebook](./phase2_layan_knnreg_11.ipynb)

###step 12:
[view Step 12 Notebook](./phase2_step6_linearmodels_190055_maria.ipynb)

###step 13:
[view Step 13 Notebook](./phase2_step13_187465_Yara.ipynb)

###step 14:
[view Step 14 Notebook](./phase2_tree11_layan.ipynb)

###step 15:
[view Step 15 Notebook](./phase2_step15_187465_YARA.ipynb)

###step 16:
[view Step 16 Notebook](./PHASE2_STEP16_187465_YARA.ipynb)

###step 17:
[view Step 17 Notebook](./phase2_17_layan.ipynb)

###F23:
[view F23 Notebook](./Phase2_F23_layan.ipynb)

###F24:
[view F24 Notebook](./phase2_F24_maria.ipynb)

###step 18:
[view Step 18 Notebook](./phase2_step18_maria.ipynb)

###step 19:
[view Step 19 Notebook](./phase2_step19_layan.ipynb)

###step 20:
[view Step 20 Notebook](./phase2_step20_maria.ipynb)

###step 21:
[view Step 21 Notebook](./PHASE2_STEP21_187465_YARA.ipynb)

###step 22:
[view Step 22 Notebook](./phase2_step22_maria.ipynb)

###step 23:
[view Step 23 Notebook](./PHASE2_STEP_23_187465_YARA.ipynb)

###step 24:
[view Step 24 Notebook](./phase2_step24_maria.ipynb)

## Phase 2 contribution matrix

| Member | Steps |
|---|---|
| Layan | 4, 5, 6, 9, 11, 14, 17, 19, 25 |
| Maria | 1, 2, 3, 7, 12, 18, 20, 22, 24 |
| Yara | 8, 10, 13, 15, 16, 21, 23, 26 |



# Final Findings Summary — Phase 2
**Course:** DS230 Machine Learning (Fall 2026/2027) — Intelligent Hospitality Analytics  
**Datasets:** H1 (Resort) & H2 (City) — 119,390 total records (95,512 dev / 23,878 test; seed 2049)

---

## 1. Overview & Experimental Protocol
This phase evaluated supervised models for two separate tasks on the original H1 and H2 hotel booking datasets:
- **Classification (`IsCanceled`):** Selected by **Macro F1** on fixed 5-fold development splits.
- **Regression (`ADR`):** Selected by **MAE** (positive error) on fixed 5-fold development splits.

The Phase 1 split was frozen, development decisions preceded test access, and the sealed test set was evaluated once at the end.

---

## 2. Classification Findings (`IsCanceled`)
- **Scaling Impact (Kernel SVM, 10,000-row sample):** Scaling substantially improved distance/kernel performance:
  - **StandardScaler:** CV Macro F1 = **0.7984** ± 0.0110 (Train = 0.8343, 4,673 support vectors, 22.67s)
  - **MinMaxScaler:** CV Macro F1 = **0.7873** ± 0.0084 (Train = 0.8230, 4,785 support vectors, 21.38s)
  - **Unscaled:** CV Macro F1 = **0.5507** ± 0.0146 (Train = 0.5533, 7,180 support vectors, 34.45s)
- **Kernel SVM Grid Comparison (`F08_kernel_svm.png`, 10,000-row sample):** Comparing RBF (`gamma='scale'`, `0.01`, `0.1`) against Polynomial (`deg=2`, `3`) across 5-fold `PredefinedSplit`, performance improved consistently as `C` increased from `0.1` to `10`. At `C=10`, **RBF (`gamma='scale'` and `0.01`)** achieved the strongest Macro F1, whereas `gamma=0.1` dropped slightly at `C=10`, indicating sensitivity to overly narrow kernels.
- **Logistic Regression (`lr_grid_results.csv`):** The top configuration was `C=10.0`, `penalty='l1'`, `solver='liblinear'` with **CV Macro F1 = 0.7800** ± 0.0085 (Train = 0.7863, fit time 2.88s), closely tied with `C=0.1`, `penalty='l2'`, `solver='lbfgs'` (**0.7799**, within the 0.0085 CV standard deviation).
- **Locked Final Classification Pipelines & Sealed Test Results (`final_test_predictions_clf.csv`, n = 24,117: H2 = 16,083, H1 = 8,034):** All pipelines used `build_preprocessor(scaler=None, min_freq=0.01)`:

| Model | Test Macro F1 | Accuracy | Macro Precision | Macro Recall | F1 (Class 1) | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Runner-Up (RandomForest)** (`n_estimators=100, max_features=0.3, min_samples_leaf=5`) | **0.8387** | **0.8514** | **0.8472** | **0.8326** | **0.7932** | — |
| **Winner (HistGradientBoosting)** (`learning_rate=0.05, max_leaf_nodes=31`) | **0.8281** | **0.8394** | **0.8302** | **0.8262** | **0.7838** | **0.9221** |
| **Dummy** (`strategy='most_frequent'`) | **0.3839** | **0.6232** | **0.3116** | **0.5000** | **0.0000** | — |

  - **Hotel Breakdown (Test Macro F1 / Accuracy):** H1 (`n = 8,034`): RandomForest **0.8410** (0.8757), HistGradientBoosting **0.8363** (0.8679), Dummy **0.4199** (0.7238). H2 (`n = 16,083`): RandomForest **0.8334** (0.8393), HistGradientBoosting **0.8203** (0.8252), Dummy **0.3643** (0.5730).
  - **Model Selection Context:** `HistGradientBoosting` was retained as the locked winner pipeline (with ROC-AUC = **0.9221**), while `RandomForest` achieved a slightly higher sealed-test Macro F1 (**0.8387** vs. **0.8281**), reflecting close competition between tree ensembles on held-out bookings.

---

## 3. Regression Findings (`ADR`)

### A. Development Grid Search (5-Fold CV, negative MAE)
| Model | Best Parameters | Best CV Score (`neg MAE`) | Positive CV MAE | CV Std | Train Score |
|---|---|---:|---:|---:|---:|
| **LinearSVR** | `C=10.0, epsilon=0.0` | -21.375 | **21.375** | 0.384 | -21.086 |
| **Lasso** | `alpha=0.01` | -22.142 | **22.142** | 0.293 | -21.905 |
| **Ridge** | `alpha=10.0` | -22.143 | **22.143** | 0.298 | -21.911 |
| **ElasticNet** | `alpha=0.1, l1_ratio=0.9` | -22.523 | **22.523** | 0.290 | -22.353 |

### B. Development Regression Leaderboard (`reg_board.csv`, 78 features)
| Rank | Model | Version | Train MAE | CV MAE | CV Std | Gap | RMSE | R² | MedAE |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | KNN | tuned | 0.077 | **19.026** | 0.360 | 18.948 | 27.872 | 0.6667 | 13.200 |
| 2 | Tree | tuned | 5.725 | **19.516** | 0.766 | 13.791 | 31.193 | 0.5818 | 11.607 |
| 3 | KNN | untuned | 14.699 | **19.840** | 0.426 | 5.140 | 28.869 | 0.6422 | 13.781 |
| 4 | Tree | untuned | 0.077 | **19.878** | 0.829 | 19.801 | 32.045 | 0.5585 | 11.593 |
| 5 | LinearSVR | tuned | 21.086 | **21.375** | 0.384 | 0.288 | 31.291 | 0.5797 | 14.940 |

*Note:* For distance-weighted `KNN (tuned)`, a near-zero training MAE (0.077) is expected because each training record matches itself as its nearest neighbor; its CV MAE (19.026) still outperforms `LinearSVR` (21.375). By contrast, `Tree (untuned)` exhibits a substantial train–CV gap (19.801 MAE).

### C. Final Sealed Test Evaluation (`F33`, n = 23,507 bookings)
Out of the 23,878 records in the Phase 1 sealed test split, **23,507** bookings were evaluated for ADR regression after excluding **371** records that did not meet valid ADR filtering criteria (e.g., non-positive, missing, or invalid rates). Test composition: **H2 = 15,593** bookings (~66.3%) and **H1 = 7,914** bookings (~33.7%).

| Model | MAE | RMSE | MedAE | R² | Bias (Mean Residual) |
|---|---:|---:|---:|---:|---:|
| **winner_hgb** | **10.979** | **16.726** | **7.487** | **0.8733** | -0.219 |
| **svr_rbf** | 15.943 | 26.067 | 9.348 | 0.6922 | 4.129 |
| **runner_up_ridge** | 20.493 | 28.168 | 15.687 | 0.6405 | -0.135 |
| **dummy_median** | 34.839 | 47.768 | 27.170 | -0.0337 | 8.628 |

`winner_hgb` reduced MAE by **68.5%** relative to `dummy_median` (34.839 → 10.979) and by **46.4%** relative to `runner_up_ridge` (20.493 → 10.979). As seen in `F33_adr_actual_vs_resid.png`, predictions cluster tightly around the diagonal for typical rates, with wider variance and occasional large negative/positive residuals at high ADR values.

- **Locked Final Regression Pipelines (`ADR`):** All final pipelines used `build_preprocessor(..., min_freq=0.01)`: `DummyRegressor(strategy='median')` (`scaler=None`), `Ridge(alpha=10.0, random_state=SEED)` (`scaler=StandardScaler()`, retained as the locked regularized linear runner-up), and `HistGradientBoostingRegressor(learning_rate=0.05, max_leaf_nodes=31, random_state=SEED)` (`scaler=None`).

---

## 4. Phase 3 Readiness (Step 24 / Step 15 Artifacts)
The unsupervised representation for Phase 3 was preserved completely separate from supervised targets:
- **Clustering performed in Phase 2:** `False`
- **Targets used for feature selection:** `False`
- **Excluded columns:** `ADR`, `AssignedRoomType`, `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`
- **Saved pipeline:** 26 pre-outcome features retained from the feature set → 86 transformed features (`median` + `StandardScaler` for numerics; constant `'Missing'` + `OneHotEncoder(min_frequency=0.01, handle_unknown='ignore')` for categoricals), subject to final schema verification for post-booking mutable fields such as `BookingChanges` and `DaysInWaitingList`.
- **Artifacts saved:** `phase3_record_ids.csv`, `phase3_unsupervised_preprocessor.joblib`, `phase3_config.json`.

---

## 5. Limitations & Recommendations for Hotel Management
- **Target Interpretation:** Recorded ADR reflects final recorded average daily rate rather than a verified initial quoted price.
- **Data Balance & Outliers:** H2 accounts for roughly two-thirds of the test records (15,593 vs. 7,914), so aggregate metrics lean heavily toward city-hotel behavior; extreme high-ADR bookings exhibit higher residual variance.
- **No Causal Claims:** These models evaluate predictive performance from a single locked test split and do not establish causal pricing or cancellation effects.
- **Actionable Guidance:** Pair `winner_hgb` ADR forecasts with uncertainty intervals (such as the Step 23 quantile regression band) rather than relying solely on point estimates, and monitor H1 and H2 separately during operational deployment.
