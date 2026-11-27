# BOD / COD Estimator

Estimates biochemical oxygen demand (BOD) and chemical oxygen demand (COD) at three points of a municipal activated sludge plant in Islamabad (inlet, aeration tank, effluent) from seven field readings: pH, temperature, dissolved oxygen, turbidity, total dissolved solids, electrical conductivity and total suspended solids.

Final Year Design Project (FYDP), Department of Civil Engineering, International Islamic University Islamabad, Session 2022-2026.

## What it returns
- A BOD and a COD estimate (mg/L) with a 90% prediction interval.
- The typical value for the chosen sample point, for comparison.
- NEQS 2000 limits for discharge to inland waters, shown as reference marks only. The tool gives no pass or fail verdict.
- Heatmaps of recorded values by stage, month, shift and weekday.

## How to use
1. Choose the sample point (Inlet, Aeration tank or Effluent).
2. Enter the seven readings. Tick N/A for any reading you do not have; the typical value for that point is used instead.
3. Press Predict.

## Model
Histogram-based gradient boosting regression (scikit-learn), one model each for BOD and COD, with the seven readings and a monitoring-point code as inputs.

| | BOD | COD |
|---|---|---|
| R2 on weeks not used for training | 0.83 | 0.75 |
| Typical error (MAPE) | 16.5% | 19.0% |
| R2 on an independent laboratory campaign | 0.88 | 0.84 |

Estimates are not laboratory results. Confirm with laboratory analysis before any reporting.

## Files
`app.py`, `bod_model.joblib`, `cod_model.joblib`, `model_card.json`, `heatmap_data.json`, `bg.jpg`, `requirements.txt`.

## Run locally
pip install -r requirements.txt
streamlit run app.py
The saved models need scikit-learn 1.7.2 (see `requirements.txt`).

## Limitations
Single site; partial seasonal coverage; accuracy inside one monitoring point is lower than across the treatment train, which is why intervals are shown.
