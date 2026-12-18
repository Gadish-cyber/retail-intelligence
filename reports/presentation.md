# Presentation: Smart Retail Intelligence

## Slide 1 — Title
Integrated Machine Learning-Based Smart Retail Intelligence and Decision Support System  
Debre Birhan University · Computing College · Machine Learning Engineering  
Group number/name [not provided] · Submission date 17 December 2026*

Members: Getahun Mengistie (DBU1601204); Beamlak Kassahun (DBU1601425); Bereket Ashenafi (DBU1601438); Gadisa Shiferaw (DBU1601190); Gelila Lemma (DBU1601198).

*Year inferred from the current date; confirm before submission.

## Slide 2 — Problem and objective
- Retail transaction records can support forecasting and operational exploration.
- Deliver one reproducible application rather than disconnected notebooks.
- Modules: sales forecasting, RFM segmentation, market basket analysis, anomaly screening.

## Slide 3 — Dataset and data quality
- UCI Online Retail workbook; 541,909 source rows.
- Required fields validated; duplicate rows and missing identifiers reported.
- Revenue is signed quantity × unit price; cancellations and negative-quantity returns are retained.
- Customer and basket modules intentionally use positive-purchase subsets.

## Slide 4 — Shared engineering architecture
- Loader and validation → cleaning and features → model/evaluation modules → Streamlit pages.
- Actual experiment tables are saved as CSV and JSON.
- Re-run `python run_experiments.py` to reproduce result artifacts.

## Slide 5 — Sales forecasting
- Linear Regression, Polynomial Regression, and Keras ANN against previous-day baseline.
- Calendar, lag, and rolling features; chronological train/validation/test.
- ANN holdout: MAE 10,777.93; RMSE 15,133.03; R² 0.596.
- Previous-day baseline holdout RMSE: 29,659.68; ANN was selected using validation RMSE 16,413.35.
- Degree-4 validation RMSE rose to 957,813; rolling linear RMSE beat naïve RMSE in all three windows.
- Weekday residual analysis is saved in `results/sales_forecast_error_by_weekday.csv`.
- The 14-day point forecast is in `results/sales_future_forecast.csv`; it has no prediction interval.

## Slide 6 — Customer segmentation
- RFM features; log transform and robust scaling.
- Compare K-Means and Ward hierarchical clustering over 2–6 clusters.
- Best silhouette was K-Means k=2: 0.431 (Davies–Bouldin 0.889; stability ARI 1.000).
- Agglomerative k=2 silhouette was 0.358 and subsample stability ARI 0.244.

## Slide 7 — Market basket
- Positive-quantity items grouped by invoice.
- Apriori support thresholds 0.02, 0.03, 0.05; minimum confidence 0.30.
- At supports 0.02 / 0.03 / 0.05: 373 / 140 / 33 frequent itemsets and 149 / 16 / 0 rules.
- Maximum lift at 0.03 was 16.279; rules are co-occurrence, not causation.

## Slide 8 — Anomaly screening
- Isolation Forest versus LOF on transformed/scaled transaction features.
- Contamination 0.01 / 0.02 / 0.05 sensitivity; seeded sample up to 50,000 rows.
- At 0.02 each flagged 1,000 / 50,000 rows; cross-model Jaccard was 0.000.
- Per-model Jaccard vs 0.02 was 0.50 at 0.01 and about 0.40 at 0.05.
- LOF warned about duplicate feature vectors; flags are review signals, never confirmed fraud.

## Slide 9 — Application and evaluation
- Seven pages: dashboard, four analytics modules, model evaluation, dataset management.
- Interactive charts/tables; uploaded data is validated before saving.
- Automated tests: 17 passing; run with `python -m pytest -q`.

## Slide 10 — Limitations and future work
- One retailer and historical period; no verified fraud labels or external segment labels.
- Expand rolling-origin backtesting, add uncertainty estimates and external validation, and retain approved human review.
- Check current generated results and configuration before presenting numerical claims.

## Slide 11 — Data and references
- UCI Online Retail, Chen (2015), DOI: 10.24432/C5BW33.
- Apriori: Agrawal, Imieliński & Swami (1993), DOI: 10.1145/170035.170072.
- Isolation Forest: Liu, Ting & Zhou (2008), DOI: 10.1109/ICDM.2008.17.
- LOF: Breunig et al. (2000), DOI: 10.1145/342009.335388.
- Debre Berhan University, *Reporting and Documentation of Machine Learning: Student Group Project* (course guideline).

## Slide 12 — Team and provenance
- Group number/name was not supplied; confirm the inferred submission year and attach evidence of each member's work.
- UCI Online Retail is the external dataset; algorithm publications and software are cited in the report.
- Generative AI assistance was used; disclose it under instructor policy and verify all claims.
