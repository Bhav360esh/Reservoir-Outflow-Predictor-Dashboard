"""Train the dashboard's Random Forest. Release (outflow) is the target only, never an input."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

FEATURES = ['INFLOW', 'EVAPORATION', 'RESERVOIR LEVEL', 'RESERVOIR STORAGE']
data = pd.read_csv('Dataset.csv')
model = RandomForestRegressor(n_estimators=100, max_depth=10, max_features='sqrt', random_state=42)
model.fit(data[FEATURES], data['RELEASE (OUTFLOW)'])
joblib.dump(model, 'random_forest_model.pkl')
print('Saved random_forest_model.pkl. For accuracy, see results.json (not training error).')
