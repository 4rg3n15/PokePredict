"""
Numeral 4 - Modelamiento y evaluación (CRISP-DM).
Proyecto: Predicción de la tasa de captura Pokémon (generaciones I a VII).

Entrada : out/dataset_preparado.csv (salida de preparacion_datos.py)
Salida  : out/modelamiento.json, out/fig4_*.png, out/modelo_final.joblib

Uso: python modelamiento.py

Decisión clave: los legendarios (tasa 3) son los más difíciles de capturar y un error pequeño en
su tasa multiplica las Poké Balls (de tasa 3 a 15 el jugador pasa de ~22 a ~7 Ultra Balls
esperadas). Por eso todos los modelos aprenden el logaritmo de la tasa y se ajustan y seleccionan
con el error relativo (MAE-log), que mide el error en la misma escala en que crecen las Poké Balls.
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
OUT = Path("out")
SEMILLA = 42
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
ROJO, AZUL, GRIS, AMARILLO, VERDE = "#C8361F", "#16213A", "#8A93A3", "#F2C14E", "#2E7D6B"
R = {}

# ------------------------------------------------------------------ datos
df = pd.read_csv(OUT / "dataset_preparado.csv")
y = df["Catch Rate"].values.astype(float)
grupos = df["National Dex #"].values
X = df.drop(columns=["National Dex #", "Name", "Catch Rate"])
tramo = pd.cut(y, [0, 3, 45, 120, 255], labels=False)          # estratos de la tasa (3.8)

# Partición 70/30 fijada en preparacion_datos.py (agrupada por especie y estratificada por tramo)
conjunto = pd.read_csv(OUT / "particion.csv")["conjunto"].values
idx_te = np.where(conjunto == "prueba")[0]
idx_tr = np.where(conjunto == "entrenamiento")[0]
Xtr, Xte, ytr, yte = X.iloc[idx_tr], X.iloc[idx_te], y[idx_tr], y[idx_te]
gtr, ttr = grupos[idx_tr], tramo[idx_tr]
assert not set(grupos[idx_tr]) & set(grupos[idx_te]), "Una especie quedó en ambos conjuntos"
R["particion"] = {"entrenamiento": int(len(idx_tr)), "prueba": int(len(idx_te)),
                  "pct_prueba": round(len(idx_te) / len(df) * 100, 1),
                  "especies_entrenamiento": int(len(set(gtr))), "especies_prueba": int(len(set(grupos[idx_te]))),
                  "tramos_entrenamiento": {str(k): int(v) for k, v in pd.Series(ttr).value_counts().sort_index().items()},
                  "tramos_prueba": {str(k): int(v) for k, v in pd.Series(tramo[idx_te]).value_counts().sort_index().items()}}

# Validación cruzada interna (solo con el 70 %): 5 pliegues agrupados y estratificados
cv_interna = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA).split(Xtr, ttr, gtr))

# ------------------------------------------------------------------ métrica principal: error relativo
def mae_log(yv, pv):
    """Media de |ln(ŷ) − ln(y)|: error relativo; e^(0,75·MAE-log) ≈ factor de error en Poké Balls."""
    return float(np.mean(np.abs(np.log(yv) - np.log(np.clip(pv, 3, 255)))))

ESCORER = make_scorer(mae_log, greater_is_better=False)
LOG = lambda: FunctionTransformer(np.log, np.exp, check_inverse=False)


def en_log(modelo, rejilla, escalar_y=False):
    """El modelo aprende ln(tasa); la predicción vuelve a la escala original con exp."""
    tr = Pipeline([("log", LOG()), ("escala", StandardScaler())]) if escalar_y else LOG()
    return (TransformedTargetRegressor(regressor=modelo, transformer=tr, check_inverse=False),
            {f"regressor__{k}": v for k, v in rejilla.items()})


# ------------------------------------------------------------------ 4.1 modelos y 4.2 rejillas
escalado = lambda m: Pipeline([("escala", StandardScaler()), ("modelo", m)])
CLASICOS = {
    "Ridge": en_log(escalado(Ridge()), {"modelo__alpha": [0.01, 0.1, 1, 10, 100, 1000]}),
    "KNN": en_log(escalado(KNeighborsRegressor()), {"modelo__n_neighbors": [3, 5, 7, 10, 15, 20, 30],
                                                    "modelo__weights": ["uniform", "distance"], "modelo__p": [1, 2]}),
    "Árbol de decisión": en_log(DecisionTreeRegressor(random_state=SEMILLA),
                                {"max_depth": [3, 4, 5, 6, 8, 10, None], "min_samples_leaf": [1, 3, 5, 10, 20],
                                 "criterion": ["squared_error", "absolute_error"]}),
    "SVR": en_log(escalado(SVR(kernel="rbf")), {"modelo__C": [0.3, 1, 3, 10, 30], "modelo__epsilon": [0.01, 0.05, 0.1, 0.2],
                                                "modelo__gamma": ["scale", 0.003, 0.01, 0.03]}),
    "MLP": en_log(escalado(MLPRegressor(max_iter=3000, early_stopping=True, random_state=SEMILLA)),
                  {"modelo__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
                   "modelo__alpha": [1e-4, 1e-3, 1e-2, 1e-1], "modelo__learning_rate_init": [1e-3, 1e-2]}, escalar_y=True),
}
ENSAMBLES = {
    "Random Forest (bagging)": en_log(RandomForestRegressor(n_estimators=300, random_state=SEMILLA, n_jobs=1),
                                      {"max_features": [0.3, 0.5, "sqrt", 1.0], "min_samples_leaf": [1, 2, 4, 8],
                                       "max_depth": [None, 12]}),
    "Gradient Boosting (boosting)": en_log(GradientBoostingRegressor(random_state=SEMILLA),
                                           {"n_estimators": [300, 600], "learning_rate": [0.03, 0.1], "max_depth": [2, 3, 4],
                                            "subsample": [0.8, 1.0], "loss": ["squared_error", "absolute_error", "huber"]}),
}


def ajustar(nombre, modelo, rejilla):
    t = time.time()
    gs = GridSearchCV(modelo, rejilla, scoring=ESCORER, cv=cv_interna, n_jobs=2, refit=True)
    gs.fit(Xtr, ytr)
    limpio = {k.split("__")[-1]: (v if not isinstance(v, (np.floating, np.integer)) else v.item())
              for k, v in gs.best_params_.items()}
    mae_t = -np.mean([mean_absolute_error(ytr[va], np.clip(clone(gs.best_estimator_).fit(Xtr.iloc[tr], ytr[tr]).predict(Xtr.iloc[va]), 3, 255))
                      for tr, va in cv_interna])
    print(f"{nombre:30s} MAE-log CV {-gs.best_score_:6.3f}  MAE {-mae_t:6.2f}  {limpio}  ({time.time() - t:.0f} s)", flush=True)
    return gs.best_estimator_, {"maelog_cv": round(-gs.best_score_, 3), "mae_cv": round(-mae_t, 2), "mejores": {k: str(v) for k, v in limpio.items()},
                                "combinaciones": int(len(gs.cv_results_["params"])), "segundos": round(time.time() - t)}


finales, ajuste = {}, {}
for nombre, (m, rej) in {**CLASICOS, **ENSAMBLES}.items():
    finales[nombre], ajuste[nombre] = ajustar(nombre, m, rej)

# Votación: promedio de los 3 clásicos con menor MAE en validación cruzada
top3 = sorted(CLASICOS, key=lambda k: ajuste[k]["maelog_cv"])[:3]
finales["Votación"] = VotingRegressor([(k, clone(finales[k])) for k in top3]).fit(Xtr, ytr)
ajuste["Votación"] = {"maelog_cv": None, "mae_cv": None, "mejores": {"miembros": ", ".join(top3), "pesos": "iguales"},
                      "combinaciones": 1, "segundos": 0}
R["ajuste"] = ajuste
R["votacion_miembros"] = top3

# ------------------------------------------------------------------ 4.3.1 comparación con CV repetida + ANOVA + Tukey
ORDEN = list(CLASICOS) + ["Votación", "Random Forest (bagging)", "Gradient Boosting (boosting)"]
REPETICIONES, K = 3, 5
puntajes = {k: [] for k in ORDEN}
puntajes_mae = {k: [] for k in ORDEN}
for rep in range(REPETICIONES):
    for tr, va in StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=100 + rep).split(Xtr, ttr, gtr):
        for k in ORDEN:
            m = clone(finales[k]).fit(Xtr.iloc[tr], ytr[tr])
            pv = np.clip(m.predict(Xtr.iloc[va]), 3, 255)
            puntajes[k].append(mae_log(ytr[va], pv))
            puntajes_mae[k].append(mean_absolute_error(ytr[va], pv))
    print("repetición", rep + 1, "lista", flush=True)
tabla_cv = {k: {"media": round(np.mean(v), 3), "desv": round(np.std(v, ddof=1), 3), "min": round(min(v), 3),
                "max": round(max(v), 3), "mae_media": round(np.mean(puntajes_mae[k]), 2)} for k, v in puntajes.items()}
R["cv_repetida"] = {"repeticiones": REPETICIONES, "pliegues": K, "n_por_modelo": REPETICIONES * K, "resumen": tabla_cv}

F, p_anova = stats.f_oneway(*[puntajes[k] for k in ORDEN])
lev = stats.levene(*[puntajes[k] for k in ORDEN])
R["anova"] = {"F": round(F, 2), "p": float(f"{p_anova:.3e}"), "levene_p": float(f"{lev.pvalue:.3e}")}
tk = stats.tukey_hsd(*[puntajes[k] for k in ORDEN])
mejor = min(ORDEN, key=lambda k: tabla_cv[k]["media"])
ib = ORDEN.index(mejor)
R["mejor_cv"] = mejor
R["tukey_vs_mejor"] = {k: {"dif": round(np.mean(puntajes[k]) - np.mean(puntajes[mejor]), 3),
                           "p": round(float(tk.pvalue[ORDEN.index(k), ib]), 4)} for k in ORDEN if k != mejor}
iguales = [k for k in ORDEN if k == mejor or tk.pvalue[ORDEN.index(k), ib] >= 0.05]
R["grupo_sin_diferencia"] = iguales
R["tukey_matriz_p"] = {a: {b: round(float(tk.pvalue[i, j]), 4) for j, b in enumerate(ORDEN)} for i, a in enumerate(ORDEN)}

# ------------------------------------------------------------------ 4.3.2 evaluación en prueba
def metricas(yv, pv):
    return {"MAE_log": round(mae_log(yv, pv), 3), "MAE": round(mean_absolute_error(yv, pv), 2), "MAPE": round(mean_absolute_percentage_error(yv, pv) * 100, 1),
            "RMSE": round(mean_squared_error(yv, pv) ** 0.5, 2), "R2": round(r2_score(yv, pv), 3)}

prueba, preds = {}, {}
for k in ORDEN:
    preds[k] = np.clip(finales[k].predict(Xte), 3, 255)
    prueba[k] = metricas(yte, preds[k])
# líneas base calculadas solo con entrenamiento
mediana = np.median(ytr)
prueba["Línea base: mediana"] = metricas(yte, np.full(len(yte), mediana))
reg = pd.DataFrame({"y": ytr, "l": Xtr["legendario"].values, "e": Xtr["Evolution Stage"].values}).groupby(["l", "e"])["y"].median()
base_regla = [reg.get((l, e), mediana) for l, e in zip(Xte["legendario"], Xte["Evolution Stage"])]
prueba["Línea base: legendario × etapa"] = metricas(yte, np.array(base_regla))
R["prueba"] = prueba
R["mejor_prueba"] = min(ORDEN, key=lambda k: prueba[k]["MAE_log"])

# Error trasladado a Poké Balls: generación VII, Ultra Ball, media vida, sin estado
def bolas(C, factor_vida=2 / 3, B=2):
    X_ = np.minimum(255, factor_vida * C * B)
    return 1 / (X_ / 255) ** 0.75

pb = preds[mejor]
e_real, e_pred = bolas(yte), bolas(pb)
R["error_bolas"] = {"escenario": "Generación VII, Ultra Ball, barra a la mitad, sin estado",
                    "mae_bolas": round(float(np.mean(np.abs(e_real - e_pred))), 2),
                    "mediana_error_bolas": round(float(np.median(np.abs(e_real - e_pred))), 2),
                    "pct_misma_cantidad": round(float(np.mean(np.ceil(e_real - 1e-9) == np.ceil(e_pred - 1e-9)) * 100), 1),
                    "pct_error_max_1": round(float(np.mean(np.abs(np.ceil(e_real - 1e-9) - np.ceil(e_pred - 1e-9)) <= 1) * 100), 1)}
leg_te = Xte["legendario"].values == 1
# error por tramo de tasa
tr_te = tramo[idx_te]
nombres_tramo = {0: "3", 1: "4–45", 2: "46–120", 3: "121–255"}
R["error_por_tramo"] = {nombres_tramo[t]: {"n": int((tr_te == t).sum()),
                                           "MAE": round(mean_absolute_error(yte[tr_te == t], pb[tr_te == t]), 1)}
                        for t in range(4)}
R["sesgo_por_tramo"] = {nombres_tramo[t]: round(float(np.mean(pb[tr_te == t] - yte[tr_te == t])), 1) for t in range(4)}
# peores casos
nombres_te = df["Name"].values[idx_te]
orden_err = np.argsort(-np.abs(yte - pb))[:6]
R["peores"] = [[nombres_te[i], int(yte[i]), round(float(pb[i]), 1)] for i in orden_err]
R["ejemplos"] = [[nombres_te[i], int(yte[i]), round(float(pb[i]), 1)]
                 for i in range(len(yte)) if nombres_te[i] in ("gyarados", "pikachu", "dragonite", "mewtwo", "eevee", "snorlax", "lapras")]

# Importancia por permutación del mejor modelo, en prueba
imp = permutation_importance(finales[mejor], Xte, yte, scoring=ESCORER, n_repeats=10,
                             random_state=SEMILLA, n_jobs=1)
s_imp = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
R["importancia"] = {k: round(v, 3) for k, v in s_imp.head(10).items()}

# ------------------------------------------------------------------ regla de seguridad para legendarios
# Un bosque (bagging) da una predicción por árbol. Para legendarios se usa un percentil bajo de esas
# predicciones (una tasa más baja = más Poké Balls): se prefiere sobrar a quedarse corto.
# El percentil se elige con la validación cruzada del 70 %, no con la prueba.
def pred_conservadora(m, Xv, q):
    arboles = np.stack([t.predict(Xv.values) for t in m.regressor_.estimators_])
    media, baja = np.exp(arboles.mean(0)), np.exp(np.percentile(arboles, q, axis=0))
    return np.clip(np.where(Xv["legendario"].values == 1, baja, media), 3, 255)


def control_leg(yv, pv, legv):
    er_, ep_ = bolas(yv), bolas(pv)
    return {"MAE": round(mean_absolute_error(yv, pv), 2), "MAE_log": round(mae_log(yv, pv), 3),
            "leg_menos_mitad": round(float(np.mean(ep_[legv] < 0.5 * er_[legv]) * 100), 1),
            "leg_mas_doble": round(float(np.mean(ep_[legv] > 2 * er_[legv]) * 100), 1)}


if hasattr(finales[mejor], "regressor_") and hasattr(finales[mejor].regressor_, "estimators_"):
    PERC = [50, 40, 30, 25, 20, 10]
    pcv = {q: np.zeros(len(ytr)) for q in PERC}
    for tr, va in cv_interna:
        m = clone(finales[mejor]).fit(Xtr.iloc[tr], ytr[tr])
        for q in PERC:
            pcv[q][va] = pred_conservadora(m, Xtr.iloc[va], q)
    leg_tr = Xtr["legendario"].values == 1
    tabla_q = {q: control_leg(ytr, pcv[q], leg_tr) for q in PERC}
    q_elegido = max([q for q in PERC if tabla_q[q]["leg_menos_mitad"] <= 5] or [min(PERC)])
    R["seguridad_legendarios"] = {"percentiles_cv": tabla_q, "percentil": q_elegido,
                                  "prueba_sin_regla": control_leg(yte, pb, leg_te),
                                  "prueba_con_regla": control_leg(yte, pred_conservadora(finales[mejor], Xte, q_elegido), leg_te)}
    print("regla legendarios", q_elegido, R["seguridad_legendarios"]["prueba_sin_regla"], R["seguridad_legendarios"]["prueba_con_regla"], flush=True)

# ------------------------------------------------------------------ figuras
CORTO = {"Ridge": "Ridge", "KNN": "KNN", "Árbol de decisión": "Árbol", "SVR": "SVR", "MLP": "MLP", "Votación": "Votación",
         "Random Forest (bagging)": "Random\nForest", "Gradient Boosting (boosting)": "Gradient\nBoosting"}
fig, ax = plt.subplots(figsize=(10, 3.8))
bp = ax.boxplot([puntajes[k] for k in ORDEN], tick_labels=[CORTO[k] for k in ORDEN], patch_artist=True,
                medianprops=dict(color=AZUL))
for caja, k in zip(bp["boxes"], ORDEN):
    caja.set_facecolor(ROJO if k == mejor else (AMARILLO if k in iguales else "#ECE6DA"))
ax.set_ylabel("MAE-log en validación")
ax.set_title("Error relativo (MAE-log) de 15 validaciones (5 pliegues × 3 repeticiones)")
fig.tight_layout(); fig.savefig(OUT / "fig4_cv_boxplot.png"); plt.close(fig)

ci = tk.confidence_interval(0.95)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
otros = [k for k in ORDEN if k != mejor]
ys = np.arange(len(otros))
dif = [np.mean(puntajes[k]) - np.mean(puntajes[mejor]) for k in otros]
lo = [ci.low[ORDEN.index(k), ib] for k in otros]
hi = [ci.high[ORDEN.index(k), ib] for k in otros]
for yy, d, a, b, k in zip(ys, dif, lo, hi, otros):
    col = AMARILLO if k in iguales else ROJO
    ax.plot([a, b], [yy, yy], color=col, lw=3)
    ax.plot(d, yy, "o", color=AZUL)
ax.axvline(0, color=GRIS, ls="--")
ax.set_yticks(ys, [CORTO[k].replace("\n", " ") for k in otros])
ax.set_xlabel(f"Diferencia de MAE-log frente a {CORTO[mejor].replace(chr(10), ' ')} (IC 95 % de Tukey)")
ax.set_title("Tukey HSD: amarillo = sin diferencia significativa")
fig.tight_layout(); fig.savefig(OUT / "fig4_tukey.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].scatter(yte, pb, s=12, alpha=0.6, color=AZUL)
ax[0].plot([3, 255], [3, 255], color=ROJO, lw=1)
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xticks([3, 10, 30, 100, 255], ["3", "10", "30", "100", "255"]); ax[0].set_yticks([3, 10, 30, 100, 255], ["3", "10", "30", "100", "255"])
ax[0].set_xlabel("Tasa real"); ax[0].set_ylabel("Tasa predicha")
ax[0].set_title(f"{CORTO[mejor].replace(chr(10), ' ')} en prueba")
top = s_imp.head(8).iloc[::-1]
ax[1].barh(range(len(top)), top.values, color=ROJO)
ax[1].set_yticks(range(len(top)), top.index)
ax[1].set_xlabel("Aumento del MAE-log al permutar")
ax[1].set_title("Importancia por permutación")
fig.tight_layout(); fig.savefig(OUT / "fig4_prueba.png"); plt.close(fig)

# ------------------------------------------------------------------ modelo para despliegue
final = clone(finales[mejor]).fit(X, y)          # se reentrena con el 100 % para la app
joblib.dump({"modelo": final, "columnas": list(X.columns), "nombre": mejor, "objetivo": "ln(tasa)",
             "percentil_legendarios": R.get("seguridad_legendarios", {}).get("percentil")}, OUT / "modelo_final.joblib")
json.dump(R, open(OUT / "modelamiento.json", "w", encoding="utf8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: R[k] for k in ["particion", "anova", "mejor_cv", "grupo_sin_diferencia", "prueba", "error_bolas", "sesgo_por_tramo", "seguridad_legendarios"]},
                 ensure_ascii=False, indent=1, default=str))
