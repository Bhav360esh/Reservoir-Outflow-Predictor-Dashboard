# Reservoir-Outflow-Predictor-Dashboard

B.Tech major project: assessment of monthly outflow of the Bhakra reservoir using Random Forest,
ANN, Group Method of Data Handling (GMDH) and Monte Carlo analysis, with a Streamlit dashboard.

## Correction
Earlier versions of the ANN, GMDH, Monte Carlo and scenario Random Forest code included the
outflow (the target) among the model inputs. The accuracies from that code were invalid and
have been replaced by the results here.

## Results (Scenario 3, mean of 100 random 70/30 splits)
| Model | R² | RMSE (MCM) | MAE (MCM) |
|---|---|---|---|
| Random Forest | 0.686 | 793 | 432 |
| ANN | 0.623 | 855 | 494 |
| GMDH | 0.492 | 970 | 547 |

## Run
    pip install -r requirements.txt
    python paper1_experiments.py dataset.xlsx results.json   # all results
    python make_figures.py && python make_map.py             # paper figures
    python train_model.py                                    # dashboard model
    streamlit run dashboard.py

Data: 252 monthly records, 1989-2009.
