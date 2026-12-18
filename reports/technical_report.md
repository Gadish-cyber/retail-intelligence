# Integrated Machine Learning-Based Smart Retail Intelligence and Decision Support System

## 1. Title page

**Project title:** Integrated Machine Learning-Based Smart Retail Intelligence and Decision Support System  
**Subtitle:** A Multi-Algorithm Approach to Sales Prediction, Customer Segmentation, Market Basket Analysis, and Anomaly Detection  
**Institution:** Debre Berhan University, Computing College  
**Department:** Software Engineering / Information Technology  
**Course:** Machine Learning Engineering  
**Group number/name:** [Not provided]  
**Group members:**  
1. Getahun Mengistie — DBU1601204
2. Beamlak Kassahun — DBU1601425
3. Bereket Ashenafi — DBU1601438
4. Gadisa Shiferaw — DBU1601190
5. Gelila Lemma — DBU1601198  
**Submission date:** 17 December 2026 (year inferred from the current date)  
**Dataset:** UCI Online Retail

## 2. Abstract / executive summary

Retail planners and merchandising analysts need evidence about expected daily sales, customer purchasing patterns, product co-occurrence, and unusual transactions. This project implements a local Streamlit decision-support system using the UCI Online Retail transaction history and a shared, reproducible preprocessing pipeline. Four model modules compare chronological sales forecasting against a previous-day baseline, RFM clustering, Apriori association rules, and Isolation Forest versus LOF anomaly screening. The supplied workbook contained 541,909 rows; exact duplicate removal left 536,641 rows. Signed revenue was 9,726,006.954 dataset currency units. On the chronological test holdout, the validation-selected Keras ANN achieved RMSE 15,133.03, compared with 29,659.68 for the naïve baseline. K-Means with two clusters had a silhouette score of 0.431. At 2% contamination, the two anomaly detectors flagged disjoint transaction sets, so their outputs require human review rather than being treated as confirmed fraud. Results are specific to one historical retailer dataset and do not establish deployment performance. The source workbook is loaded from the user-supplied local path; summary metrics, experiment settings, predictions, and fitted forecasting artifacts are saved for inspection and reproduction.

## 3. Introduction and engineering problem definition

Retail transaction histories can support inventory planning, customer relationship management, merchandising, and review of unusual activity. The engineering problem is to make several different analyses accessible through one reproducible system while documenting the data each module uses, evaluating predictions on unseen time periods, and communicating uncertainty to non-technical stakeholders. Intended users are retail analysts and decision-makers exploring aggregate patterns; this implementation is an academic prototype, not a production decision system. Forecast errors matter to planning, association rules are descriptive rather than causal, customer clusters are not ground-truth labels, and anomaly scores are not evidence of fraud.

## 4. Study objectives, scope, and constraints

Objectives are to (1) forecast daily net sales, (2) compare two RFM clustering methods, (3) find invoice-level product associations, (4) compare two transaction anomaly detectors, (5) record measured experiments, and (6) integrate these analyses in a seven-page Streamlit interface. Success is assessed with MAE/MSE/RMSE/R² and a naïve forecast baseline; silhouette/Davies–Bouldin/inertia and resampling stability; support/confidence/lift and threshold sensitivity; and anomaly flagged rates and agreement. The dataset contains only 13 months from one retailer, no verified fraud labels or external segment targets, no promotion/inventory covariates, and one selected forecast holdout. Runtime and memory are constrained to a local Windows workstation with about 7.7 GB visible RAM; no TensorFlow-compatible GPU is available. The project does not automate customer eligibility, pricing, fraud, or other consequential determinations.

## 5. Dataset description and preprocessing

The source is the UCI Online Retail dataset (Chen, 2015), an openly available transaction-line workbook selected because it contains real invoice, product, quantity, time, price, customer, and country fields suitable for all four project modules. The group used the complete supplied workbook, not a newly drawn training sample, for general preprocessing; the file has 541,909 source rows, covers 2010-12-01 through 2011-12-09, and contains the standard eight fields. The anomaly experiment uses a separate deterministic sample of at most 50,000 rows for computational practicality. Source: https://archive.ics.uci.edu/dataset/352/online+retail.

The source contained 5,268 exact duplicate rows, 135,080 missing customer identifiers, and 1,454 missing descriptions; invalid invoice dates were not observed. Exact duplicates were removed. Customer identifiers were not imputed, and missing descriptions are retained as unknown/unavailable product text where baskets are built. Cleaning parses dates/numeric fields, labels cancellation invoices and negative-quantity return lines, and computes signed revenue as `Quantity * UnitPrice`. It does not indiscriminately remove negative quantities, cancellations, zero/negative prices, or other unusual transaction values. The cleaned data contain 25,900 distinct invoice numbers, 4,372 customer identifiers with any retained line, 9,251 cancellation lines, and 10,587 negative-quantity return lines. Signed revenue totals 9,726,006.954 dataset currency units.

Sales are aggregated to calendar days; days without a line item are represented as zero. Customer RFM features use identified customers and positive-quantity purchases. Basket transactions likewise use positive-quantity sales, grouped by invoice. Anomaly features preserve signed transaction magnitude and cancellation status. No synthetic examples or data augmentation were used.

## 6. Model selection, architecture, and hyperparameters

### Sales forecasting

Linear Regression provides an interpretable trend-based comparator, Polynomial Regression tests nonlinear combinations of temporal/lag features, and a Keras feed-forward neural network tests a flexible nonlinear model; all are compared with a previous-day naïve benchmark. Polynomial degrees 2, 3, and 4 are separately compared using the validation split. Calendar features, lags at 1, 7, and 14 days, and the preceding seven-day mean are constructed without future observations. A chronological 70% / 15% / 15% train, validation, and test division is used. ANN training uses Adam and validation-loss early stopping (patience 8); reported metrics are MAE, MSE, RMSE, and R².

### Customer segmentation

Recency, distinct invoice frequency, and monetary spend are calculated per customer with positive-quantity purchases; 4,338 customers qualified for RFM. Nonnegative RFM values are transformed with `log1p`, then scaled with `RobustScaler`. K-Means offers efficient centroid-based segments, while Ward-linkage Agglomerative Clustering provides a hierarchical comparison without assuming centroids; both are evaluated for 2–6 clusters. Silhouette and Davies–Bouldin scores are reported, as is K-Means inertia. Subsample stability is the adjusted Rand agreement between two 80%-customer subsamples, evaluated on customers shared by both.

### Market basket analysis

Positive-quantity products are grouped into distinct-item invoice baskets. Apriori is selected for its interpretable frequent-itemset and association-rule output. Itemsets are capped at length three and evaluated at minimum supports 0.02, 0.03, and 0.05; association rules use a minimum confidence of 0.30. Rules are ranked by lift, confidence, and support. Support, confidence, and lift describe co-occurrence and do not establish causal cross-selling effects.

### Anomaly detection

Isolation Forest is used as a tree-based isolation method; LOF offers a local-density comparison. Both are applied to robust-scaled, signed-log quantity, unit price, and revenue, plus hour, weekday, and cancellation features. The reproducible comparison uses contamination 0.02 and a seeded sample capped at 50,000 transactions. A sensitivity experiment repeats both detectors at contamination 0.01, 0.02, and 0.05 on the same seeded sample and compares each setting with the 0.02 reference. Reported flagged rates and Jaccard overlap compare model outputs; there are no verified anomaly labels in the dataset.

## 7. Experimental setup, training procedure, and computational environment

The experiment runner is `run_experiments.py`. It loads and cleans the configured workbook, fits and evaluates all four analytical modules, persists fitted ANN artifacts, and writes measured result tables and JSON sidecars under `results/`. Forecasting also saves polynomial-degree experiments, three expanding-window 30-day evaluations for Linear Regression versus the naïve benchmark, and weekday residual summaries for the validation-selected model. Anomaly sensitivity repeats both detectors at three contamination settings on a reproducible sample. Random seed 42 is used where supported. A fresh run is required after changing the workbook or model configuration.

The primary sales split is chronological (70% training, 15% validation, 15% test); lag and rolling features use only preceding observations. The ANN has hidden layers of 32 and 16 ReLU units and one linear output. It uses Adam (learning rate 0.001), batch size 32, at most 60 epochs, and early stopping on validation loss with patience 8 and best-weight restoration during tuning. In the recorded run, tuning stopped after 10 epochs, the lowest validation loss occurred at epoch 2, and the final refit used 10 epochs; these counts are saved in experiment metadata. Linear and polynomial pipelines standardize inputs; RFM values receive `log1p` then robust scaling; transaction features are signed-log transformed where appropriate and robust scaled. K-Means uses `n_init=10`; hierarchical clustering uses Ward linkage. Apriori uses maximum itemset length 3. Isolation Forest uses 200 trees; LOF uses up to 20 neighbors. There are no confidence intervals or formal significance tests; the report instead shows one seeded holdout, rolling temporal windows, and parameter/resampling sensitivity.

**Computational environment recorded for the run:** Microsoft Windows 11 Pro (build 10.0.26300); Python 3.12.10; Intel Core i7-14700 (28 logical processors); 7.7 GB visible RAM; Intel UHD Graphics 770 hardware, but TensorFlow 2.22 reported no available GPU and training ran on CPU. Major versions: Streamlit 1.68.0, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.10.0, TensorFlow 2.22.0, mlxtend 0.25.0, Plotly 7.2.0, openpyxl 3.1.5, joblib 1.6.0, and pytest 9.2.0. The machine and installed software versions are also recorded in `results/experiment_metadata.json`.

**Traceability/version control:** result metadata records the run timestamp, random seed, dataset filename and SHA-256, software environment, and experiment settings. The workspace was not a Git repository at the time of this run, so there is no commit history or remote repository link; the source tree and result files are locally organized, but commit-level provenance remains to be established before submission. The raw workbook and generated model/result artifacts are excluded from Git by `.gitignore`.

## 8. Results and performance evaluation

The following tables are populated from the latest run recorded in `results/experiment_metadata.json` (44.8 seconds total) on the supplied workbook. Small differences may occur with different hardware/software. If this report is distributed without the `results/` outputs, run `python run_experiments.py` before citing numerical findings.

Metrics are interpreted according to their tasks: MAE/RMSE express forecast error in revenue units and penalize different error magnitudes, MSE emphasizes large forecast misses, and R² describes variance explained on the test period. Silhouette and Davies–Bouldin are internal cluster separation criteria; inertia is available only for K-Means. Support, confidence, and lift measure rule prevalence and association. Anomaly flagged rates and agreement are reported because no ground-truth anomaly labels exist; they are not accuracy measures.

### Forecast holdout comparison

| Algorithm | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Artificial Neural Network | 10,777.93 | 229,008,466.59 | 15,133.03 | 0.596 |
| Polynomial Regression (degree 2) | 11,745.86 | 270,638,626.52 | 16,451.10 | 0.522 |
| Linear Regression | 12,933.55 | 285,113,144.77 | 16,885.29 | 0.497 |
| Naive (previous day) | 23,004.83 | 879,696,695.77 | 29,659.68 | -0.553 |

The final forecast comparison used 251 training, 55 validation, and 54 test observations; the test period is 2011-10-17 through 2011-12-09. Validation RMSE selected the ANN (16,413.35). Its holdout RMSE was about 49% lower than the naïve benchmark. A recursively generated 14-day forecast is saved in `results/sales_future_forecast.csv`; it is a point forecast and has no prediction interval.

Polynomial degree was selected by validation error; the extreme higher-degree errors illustrate overfitting on this small daily series:

| Degree | Validation RMSE | Test RMSE | Test R² |
|---:|---:|---:|---:|
| 2 | 29,128.92 | 16,451.10 | 0.522 |
| 3 | 288,863.46 | 89,190.98 | -13.042 |
| 4 | 957,813.48 | 426,188.01 | -319.621 |

### Expanding-window robustness and weekday residuals

The walk-forward evaluation uses 30-day test windows with expanding training history and one-step predictions that use the previous observed day's sales. Linear Regression outperformed the naïve benchmark in all three windows:

| Fold | Test period | Linear RMSE | Naïve RMSE |
|---:|---|---:|---:|
| 1 | 2011-09-11–2011-10-10 | 21,808.06 | 31,058.47 |
| 2 | 2011-10-11–2011-11-09 | 13,864.76 | 24,793.76 |
| 3 | 2011-11-10–2011-12-09 | 17,123.69 | 32,123.63 |

On the main ANN holdout, weekday MAE ranged from 2,971.12 (Saturday, 7 points) to 16,828.18 (Monday, 8 points). These small per-weekday counts are descriptive only; see `results/sales_forecast_error_by_weekday.csv`.

### Clustering comparison

| Selected algorithm | k | Silhouette | Davies–Bouldin | Stability ARI |
|---|---:|---:|---:|---:|
| K-Means | 2 | 0.431 | 0.889 | 1.000 |
| Agglomerative | 2 | 0.358 | 0.985 | 0.244 |

Selection used maximum silhouette among k=2–6. K-Means k=2 inertia was 2,929.83. Agglomerative subsample stability was markedly lower, so its selected partition is more sensitive to the evaluated resampling. See `results/customer_segmentation.csv` for all counts and `results/customer_segment_profiles.csv` for profiles.

### Basket threshold comparison

| Minimum support | Frequent itemsets | Rules at confidence ≥ 0.30 | Maximum lift |
|---:|---:|---:|---:|
| 0.02 | 373 | 149 | 18.404 |
| 0.03 | 140 | 16 | 16.279 |
| 0.05 | 33 | 0 | — |

The default 0.03 threshold yielded 16 rules across 19,960 positive-purchase invoice baskets. Rule lift is descriptive association, not a causal sales effect. Full rules are in `results/market_basket_rules.csv`.

### Anomaly comparison

On a seeded 50,000-row sample at contamination 0.02, each detector flagged 1,000 records. Their intersection was empty (Jaccard overlap 0.000). LOF also emitted a scikit-learn warning that duplicate feature vectors can affect its results. This combination indicates material detector disagreement and a feature-tie limitation; it is not evidence that either detector is correct. Flagged records are in `results/anomaly_flagged_records.csv`; review and improved feature selection are required before operational use.

Contamination sensitivity, measured against the 0.02 flags for each algorithm:

| Contamination | Algorithm | Flagged | Jaccard vs 0.02 |
|---:|---|---:|---:|
| 0.01 | Isolation Forest | 500 | 0.500 |
| 0.01 | LOF | 500 | 0.500 |
| 0.02 | Isolation Forest | 1,000 | 1.000 |
| 0.02 | LOF | 1,000 | 1.000 |
| 0.05 | Isolation Forest | 2,500 | 0.400 |
| 0.05 | LOF | 2,496 | 0.401 |

Cross-model Jaccard remained 0 at all three contamination settings. These are threshold-driven screening proportions and agreement measures, not detection accuracy.

## 9. Baseline or benchmark comparison

The sales baseline is the previous observed day's sales, evaluated on exactly the same chronological test observations as the regressors. ANN holdout RMSE (15,133.03) and linear holdout RMSE (16,885.29) were lower than the baseline RMSE (29,659.68). Clustering compares two algorithms over matching candidate cluster counts and subsample stability. Basket evaluation reports changes in itemset and rule counts as support changes. Anomaly evaluation compares model flagged rates and overlap; because there is no ground-truth label, precision, recall, and fraud-detection accuracy are not claimed.

## 10. Error analysis, robustness, and generalizability

Forecast holdout predictions are saved in `results/sales_forecast_holdout_predictions.csv`; weekday residual analysis and three rolling-origin folds are in `results/sales_forecast_error_by_weekday.csv` and `results/sales_rolling_origin.csv`. The expanding-window results show the linear model beating the naïve comparator in these three windows, while polynomial degree 3 and 4 validation/test errors sharply degrade, indicating overfitting. The temporal holdout and rolling folds reduce dependence on a single cutoff but remain within one retailer's history; the 14-day point forecast is extrapolative and has no uncertainty bounds. Polynomial degrees and basket supports are sensitivity experiments. Cluster silhouette and Davies–Bouldin scores are internal criteria, while subsample ARI is a stability check; none validate business usefulness. Anomaly contamination sensitivity and cross-detector Jaccard measure how outputs change under settings/model choice, not correctness. LOF's duplicate-feature warning adds a known limitation. Generalization to another retailer, later period, or changed product catalog requires independent validation.

## 11. Ethical, privacy, regulatory, and safety considerations

Customer IDs are pseudonymous identifiers rather than personal names, but transaction histories can still be sensitive and potentially re-identifiable when combined with other data. The local prototype has no authentication or role-based access control; it must not be exposed publicly with real customer data. Restrict access, retain only necessary records, and do not publish row-level records or flagged transactions. Customer segments should guide aggregate service analysis rather than discriminatory eligibility or pricing decisions. Anomaly flags require human review and must not be presented as confirmed fraud. Forecast uncertainty and source coverage should accompany operational use.

The project has not undergone a legal, privacy, security, fairness, accessibility, or regulatory compliance assessment. Applicable privacy regulations and institutional rules must be determined by the deploying organization; no compliance certification is claimed. A production deployment would require access controls, secure storage and transfer, accessibility testing, documented retention limits, and a human-review/appeal process for consequential use.

## 12. Limitations and recommendations for future work

The project has one retailer's historical data, no verified fraud or customer-segment labels, and no exogenous drivers such as promotions, inventory, or holidays. A single time-based test period is insufficient to establish broad model reliability. Recommended extensions include rolling-origin backtesting, prediction intervals, domain-approved business cost evaluation, more scalable basket pruning for lower supports, external cluster validation, and a labeled review process for anomaly alerts.

## 13. Conclusion

The implementation provides one tested, modular pipeline and an integrated interface for four complementary retail analyses. Its primary engineering safeguards are explicit data handling, chronological forecast evaluation, actual saved experiments, and clear separation between unusualness and confirmed misconduct. Numerical conclusions should be drawn from the generated result files for the exact dataset and configuration used.

## 14. References

1. Chen, D. (2015). *Online Retail [Dataset]*. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33
2. Agrawal, R., Imieliński, T., & Swami, A. (1993). Mining association rules between sets of items in large databases. *Proceedings of the 1993 ACM SIGMOD International Conference on Management of Data*, 207–216. https://doi.org/10.1145/170035.170072
3. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7
4. Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association, 58*(301), 236–244. https://doi.org/10.1080/01621459.1963.10500845
5. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *2008 Eighth IEEE International Conference on Data Mining*, 413–422. https://doi.org/10.1109/ICDM.2008.17
6. Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). LOF: Identifying density-based local outliers. *Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data*, 93–104. https://doi.org/10.1145/342009.335388
7. Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory, 28*(2), 129–137. https://doi.org/10.1109/TIT.1982.1056489
8. Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature, 323*, 533–536. https://doi.org/10.1038/323533a0
9. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
10. Abadi, M., et al. (2016). TensorFlow: A system for large-scale machine learning. *Proceedings of the 12th USENIX Symposium on Operating Systems Design and Implementation*, 265–283.
11. Raschka, S. (2018). MLxtend: Providing machine learning and data science utilities and extensions to Python’s scientific computing stack. *Journal of Open Source Software, 3*(24), 638. https://doi.org/10.21105/joss.00638
12. McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61.
13. Streamlit, Inc. (n.d.). *Streamlit documentation*. https://docs.streamlit.io/
14. Plotly Technologies Inc. (n.d.). *Plotly Python documentation*. https://plotly.com/python/
15. Python Software Foundation. (n.d.). *Python 3 documentation*. https://docs.python.org/3/
16. Debre Berhan University, Computing College, Software Engineering/IT Department. (n.d.). *Reporting and Documentation of Machine Learning: Student Group Project* [Course guideline].

## 15. Appendices

- **A. Reproduction and traceability:** use the project environment and run `python run_experiments.py`. The experiment metadata stores the dataset SHA-256, software versions, seed, and run configuration. Recorded workbook SHA-256: `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d`. The supplied source workbook is not committed; `.gitignore` excludes raw data and generated artifacts.
- **B. Tests and supporting materials:** run `python -m pytest -q`; source notebooks, model outputs, and report figures/tables are included or referenced in the project tree.
- **C. Team contribution:** see `reports/team_contributions.md`. Replace generic labels with names and record only verified work; the assigned roles are not evidence that each contribution has already been completed by a named person.
- **D. Academic integrity and work provenance:** the UCI dataset and published algorithm methods are external sources and are cited above. The current source code and documentation were developed with substantial generative-AI assistance; the measured result files were generated by executing project code on the supplied workbook, not copied from UCI or another study. No individual contribution is assigned to a named student until the group verifies it. The group should follow the instructor's AI-use policy, disclose the assistance as required, and verify all claims and references.
- **E. Required title-page details:** member names and student IDs were supplied. The group number/name was not specified and remains marked as not provided. The submission year was inferred as 2026 from the supplied “17 December” date and the current date; confirm it before submission if it should be different.
