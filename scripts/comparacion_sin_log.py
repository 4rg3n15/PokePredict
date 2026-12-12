"""
Comparación para el informe (numeral 4.3.2): el modelo elegido entrenado sobre la tasa directa
frente a ln(tasa), con los mismos hiperparámetros, la misma partición y la misma prueba.

Uso (desde la carpeta del proyecto, después de modelamiento.py): python scripts/comparacion_sin_log.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import FunctionTransformer

OUT = Path("out")
df = pd.read_csv(OUT / "dataset_preparado.csv")
conjunto = pd.read_csv(OUT / "particion.csv")["conjunto"].values
M = json.load(open(OUT / "modelamiento.json", encoding="utf8"))
h = M["ajuste"]["Random Forest (bagging)"]["mejores"]
X = df.drop(columns=["National Dex #", "Name", "Catch Rate"])
y = df["Catch Rate"].values.astype(float)
tr, te = conjunto == "entrenamiento", conjunto == "prueba"

bosque = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1, max_depth=None if h["max_depth"] == "None" else int(h["max_depth"]),
                               max_features=float(h["max_features"]) if h["max_features"] not in ("sqrt",) else "sqrt",
                               min_samples_leaf=int(h["min_samples_leaf"]))
modelos = {"sin_log": bosque,
           "con_log": TransformedTargetRegressor(regressor=bosque, transformer=FunctionTransformer(np.log, np.exp), check_inverse=False)}


def bolas(C):  # generación VII, Ultra Ball, media vida, sin estado
    return 1 / (np.minimum(255, (2 / 3) * C * 2) / 255) ** 0.75


leg, t3 = X.loc[te, "legendario"].values == 1, y[te] == 3
res = {}
for k, m in modelos.items():
    p = np.clip(m.fit(X[tr], y[tr]).predict(X[te]), 3, 255)
    er, ep = bolas(y[te]), bolas(p)
    res[k] = {"MAE": round(float(np.mean(np.abs(p - y[te]))), 2),
              "MAE_log": round(float(np.mean(np.abs(np.log(p) - np.log(y[te])))), 3),
              "mediana_pred_tasa3": round(float(np.median(p[t3])), 1),
              "bolas_mediana_real_tasa3": round(float(np.median(er[t3])), 1),
              "bolas_mediana_pred_tasa3": round(float(np.median(ep[t3])), 1),
              "pct_leg_bolas_menos_mitad": round(float(np.mean(ep[leg] < 0.5 * er[leg]) * 100), 1)}
res["n_legendarios_prueba"], res["n_tasa3_prueba"] = int(leg.sum()), int(t3.sum())
json.dump(res, open(OUT / "comparacion_sin_log.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
