# Chicago Hit-and-Run Crash Prediction

  Can spatial proximity to nightlife areas predict whether a driver will flee a crash scene?

  This project integrates four City of Chicago datasets to classify hit-and-run incidents using machine learning, treating the model as a **feature importance engine** rather than a deployable predictor.

  ## Method

  - **Multi-model comparison** (Logistic Regression, Random Forest, XGBoost, LightGBM) with 5-fold stratified cross-validation and randomized hyperparameter search
  - **SHAP** for explainability — quantifying each feature's contribution to individual predictions
  - **Novel spatial feature**: nightlife density derived from active liquor licences, evaluated against behavioural, temporal, and environmental predictors
  - **Local Moran's I (LISA)** applied to per-beat recall scores to identify spatial clusters of model underperformance across Chicago's 271 police beats

  ## Key Finding

  Nightlife proximity adds negligible independent predictive value. The dominant predictors — witness absence, unidentifiable vehicle information, late-night timing and crash geometry — reflect the structural opportunity to flee undetected, not proximity to alcohol-serving venues. Local Moran's I on per-beat recall shows that detection failures are feature-driven, not geography-driven.

  The tuned LightGBM reaches a test ROC-AUC of 0.938 (recall 0.935 at an F2-optimised threshold). Part of this reflects how crashes are recorded: fields such as missing driver details are close to direct markers of a fled scene.

  The full analysis is in `multi_ds/chicago_hitnrun_writeup_v3.ipynb`.

  ## Data Sources

  - City of Chicago Open Data Portal: Traffic Crashes, Vehicles, People, Business Licences (2024–2025)
