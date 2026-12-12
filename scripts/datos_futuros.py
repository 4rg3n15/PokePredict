"""
Numeral 5.1 a 5.3 - Predicción con datos que el modelo no ha visto.

Entrada : datos_nuevos/especies_nuevas.csv (9 especies inventadas para este trabajo, cada una
          diseñada a semejanza de un tipo de Pokémon real, el "análogo")
Salida  : datos_nuevos/especies_nuevas_preparadas.csv, datos_nuevos/predicciones.csv,
          datos_nuevos/fig5_predicciones.png

Uso (desde la carpeta del proyecto): python scripts/datos_futuros.py
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import cargar_modelo, construir_features, predecir
from motor_captura import Especie, analizar

nuevas = pd.read_csv(RAIZ / "datos_nuevos" / "especies_nuevas.csv")
paquete = cargar_modelo()

# 5.2 Preparar el conjunto nuevo con las mismas transformaciones del numeral 3
filas = []
for _, r in nuevas.iterrows():
    reg = r.to_dict()
    reg["Secondary Typing"] = reg["Secondary Typing"] if isinstance(reg["Secondary Typing"], str) else None
    filas.append(construir_features(reg, paquete["columnas"]))
X = pd.concat(filas, ignore_index=True)
X.insert(0, "Name", nuevas["Name"])
X.to_csv(RAIZ / "datos_nuevos" / "especies_nuevas_preparadas.csv", index=False)
X = X.drop(columns="Name")

# 5.3 Predicción
p = predecir(paquete, X)
TITULO = "Sol, Luna, Ultrasol y Ultraluna"
salida = []
for i, r in nuevas.iterrows():
    tasa = int(p.loc[i, "tasa_final"])
    esp = Especie(r["Name"], tasa, int(r["Health"]), int(r["Speed"]), r["Weight (hg)"] / 10,
                  tuple(t for t in (r["Primary Typing"], r["Secondary Typing"]) if isinstance(t, str)), 1, "Base")
    a = analizar(None, r["Name"], TITULO, int(r["Nivel del encuentro"]), r["Ubicacion"], False, especie=esp)
    verde = a["matriz"]["Ultra Ball"][("Verde", "Sin estado")]
    rec = a["recomendacion"][("Verde", "Sin estado")]
    facil = a["fichas"]["Ultra Ball"]["condicion_minima"]
    salida.append({"Especie": r["Name"], "Análogo real": r["Analogo real"], "Tasa del análogo": r["Tasa del analogo"],
                   "Tasa del modelo": round(p.loc[i, "tasa_modelo"], 1),
                   "Intervalo P10–P90": f"{p.loc[i, 'p10']:.0f}–{p.loc[i, 'p90']:.0f}",
                   "Regla de seguridad": "Sí" if p.loc[i, "regla_seguridad"] else "No",
                   "Tasa final": tasa,
                   "Ultra Balls (verde, sin estado)": round(verde["esperadas"], 1),
                   "Ultra Balls 95 %": verde["N95"],
                   "Mejor bola (verde, sin estado)": f"{rec['bola']} · {rec['esperadas']:.1f}",
                   "Ultra Ball ≤ 3 desde": f"{facil[0]}, {facil[1].lower()}" if facil else "No llega"})
res = pd.DataFrame(salida)
res.to_csv(RAIZ / "datos_nuevos" / "predicciones.csv", index=False)
pd.set_option("display.width", 220)
print(res.to_string(index=False))

# Figura: tasa predicha (con intervalo) frente a la tasa del análogo real
fig, ax = plt.subplots(figsize=(9, 4.6))
y = np.arange(len(res))
ax.hlines(y, p["p10"], p["p90"], color="#8A93A3", lw=3, label="Intervalo P10–P90 de los árboles")
ax.scatter(p["tasa_modelo"], y, color="#16213A", zorder=3, label="Promedio del modelo")
ax.scatter(p["tasa_final"], y, color="#C8361F", marker="D", zorder=4, label="Tasa final (con regla)")
ax.scatter(res["Tasa del análogo"], y, color="#F2C14E", marker="*", s=140, zorder=5, label="Tasa del análogo real")
ax.set_xscale("log")
ax.set_xticks([3, 10, 30, 100, 255], ["3", "10", "30", "100", "255"])
ax.set_yticks(y, res["Especie"])
ax.invert_yaxis()
ax.set_xlabel("Tasa de captura (escala logarítmica)")
ax.set_title("Predicción para 9 especies nuevas")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=4, fontsize=8, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(RAIZ / "datos_nuevos" / "fig5_predicciones.png", dpi=150)
