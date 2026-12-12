"""
Numeral 3 - Preparación de los datos (CRISP-DM).
Proyecto: Predicción de la tasa de captura Pokémon (generaciones I a VII).

Entrada : all_pokemon_data.csv (Kaggle, sarahtaha/1025-pokemon), 1184 filas x 24 columnas.
Salida  : out/dataset_preparado.csv, out/resumen.json y las figuras out/fig_*.png

Uso: python preparacion_datos.py all_pokemon_data.csv
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

OUT = Path("out")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
ROJO, AZUL, GRIS, AMARILLO = "#C8361F", "#16213A", "#8A93A3", "#F2C14E"
R = {}  # resumen de resultados para el informe

df = pd.read_csv(sys.argv[1])
OBJ = "Catch Rate"
STATS = ["Health", "Attack", "Defense", "Special Attack", "Special Defense", "Speed"]
R["filas"], R["columnas"] = df.shape
R["duplicados"] = int(df.duplicated().sum())

# ---------------------------------------------------------------- 3.1 Selección de variables
EXCLUIDAS = {
    "Name": "Identificador único: no generaliza a especies nuevas",
    "National Dex #": "Se usa solo como clave de grupo en la partición (evita fuga entre formas de una especie)",
    "Height (in)": "Duplica Height (dm) en otra unidad",
    "Weight (lbs)": "Duplica Weight (hg) en otra unidad y redondea a 0 los Pokémon de menos de 0,5 lb",
    "Secondary Typing Flag": "Se deduce de Secondary Typing (ninguno / con tipo)",
}
R["excluidas"] = EXCLUIDAS
# comprobaciones que justifican la exclusión
R["corr_altura_unidades"] = round(df["Height (dm)"].corr(df["Height (in)"]), 4)
R["corr_peso_unidades"] = round(df["Weight (hg)"].corr(df["Weight (lbs)"]), 4)
R["bst_igual_suma"] = bool((df[STATS].sum(axis=1) == df["Base Stat Total"]).all())
R["flag_coherente"] = bool((df["Secondary Typing"].notna() == df["Secondary Typing Flag"]).all())

# ---------------------------------------------------------------- 3.4 Nulos (se trata antes para describir)
nulos = df.isna().sum()
R["nulos"] = {k: int(v) for k, v in nulos[nulos > 0].items()}
df["Secondary Typing"] = df["Secondary Typing"].fillna("ninguno")

# ---------------------------------------------------------------- Partición 70/30 (se fija aquí, una sola vez)
# Agrupada por especie (todas sus formas del mismo lado) y estratificada por tramo de tasa (3.8).
# La descripción y las figuras usan todos los datos (análisis exploratorio); toda decisión que use la
# tasa para elegir variables se toma solo con el 70 % de entrenamiento. modelamiento.py lee esta partición.
tramo = pd.cut(df[OBJ], [0, 3, 45, 120, 255], labels=False)
pliegues = [te for _, te in StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
            .split(np.zeros(len(df)), tramo, df["National Dex #"])]
es_prueba = np.isin(np.arange(len(df)), np.concatenate(pliegues[:3]))
pd.DataFrame({"National Dex #": df["National Dex #"], "Name": df["Name"],
              "conjunto": np.where(es_prueba, "prueba", "entrenamiento")}).to_csv(OUT / "particion.csv", index=False)
entrena = ~es_prueba

# ---------------------------------------------------------------- 3.2 Descripción estadística
num = ["Catch Rate", "Height (dm)", "Weight (hg)", "Base Stat Total"] + STATS + ["Evolution Stage", "Number of Evolution"]
desc = df[num].describe().T
desc["asimetria"] = df[num].skew()
desc["curtosis"] = df[num].kurt()
desc = desc.round(2)
desc.to_csv(OUT / "descripcion_numericas.csv")
R["descripcion"] = desc[["mean", "std", "min", "25%", "50%", "75%", "max", "asimetria"]].to_dict("index")
R["tasa_valores_distintos"] = int(df[OBJ].nunique())
R["tasa_top"] = {int(k): int(v) for k, v in df[OBJ].value_counts().head(5).items()}
R["categoricas"] = {c: int(df[c].nunique()) for c in ["Primary Typing", "Secondary Typing", "Generation", "Color ID", "Form"]}

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].hist(df[OBJ], bins=np.arange(0, 262, 8), color=AZUL)
ax[0].set_title("Distribución de la tasa de captura")
ax[0].set_xlabel("Tasa de captura (3 a 255)")
ax[0].set_ylabel("Filas")
leg = df.groupby("Legendary Status")[OBJ]
ax[1].boxplot([leg.get_group(False), leg.get_group(True)], tick_labels=["No legendario", "Legendario"],
              patch_artist=True, boxprops=dict(facecolor=AMARILLO), medianprops=dict(color=ROJO))
ax[1].set_title("Tasa de captura según legendario (sin corregir)")
fig.tight_layout()
fig.savefig(OUT / "fig_distribucion.png")
plt.close(fig)

# ---------------------------------------------------------------- 3.3 Atípicos
atip = {}
for c in ["Height (dm)", "Weight (hg)"] + STATS + ["Base Stat Total"]:
    q1, q3 = df[c].quantile([0.25, 0.75])
    li, ls = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    atip[c] = {"lim_inf": round(li, 1), "lim_sup": round(ls, 1), "n": int(((df[c] < li) | (df[c] > ls)).sum())}
R["atipicos_iqr"] = atip
R["ejemplos_extremos"] = df.nlargest(3, "Weight (hg)")[["Name", "Weight (hg)"]].values.tolist() + \
    df.nlargest(2, "Health")[["Name", "Health"]].values.tolist()

# Regla de negocio: el estado legendario de una forma debe ser el de su especie base.
# Error detectado: el origen marca como legendario todo nombre que contiene "mega".
R["spearman_legendario_original"] = round(stats.spearmanr(df["Legendary Status"], df[OBJ]).statistic, 3)
base_leg = df[df["Form"] == "Base"].set_index("National Dex #")["Legendary Status"]
falsos_base = df[(df["Form"] == "Base") & df["Name"].isin(["meganium", "yanmega"])]
base_leg.loc[falsos_base["National Dex #"]] = False
leg_corr = df["National Dex #"].map(base_leg)
cambios = df[leg_corr != df["Legendary Status"]]
R["legendario_corregidos"] = int(len(cambios))
R["legendario_corregidos_megas"] = int(cambios["Form"].str.startswith("Mega").sum())
R["legendario_corregidos_nombres"] = cambios["Name"].head(6).tolist()
df["Legendary Status"] = leg_corr.astype(bool)
R["legendarios_tras_correccion"] = int(df["Legendary Status"].sum())
R["spearman_legendario_corregido"] = round(stats.spearmanr(df["Legendary Status"], df[OBJ]).statistic, 3)
R["mediana_tasa_legendario"] = df.groupby("Legendary Status")[OBJ].median().to_dict()

for c in ["Height (dm)", "Weight (hg)"]:
    z = np.log1p(df[c]); q1, q3 = z.quantile([0.25, 0.75])
    atip[c]["n_tras_log"] = int(((z < q1 - 1.5 * (q3 - q1)) | (z > q3 + 1.5 * (q3 - q1))).sum())
# Peso y altura: extremos reales (Celesteela, Cosmoem...) -> se conservan y se usa log
R["peso_tope_9999"] = df.loc[df["Weight (hg)"] == 9999, "Name"].tolist()
R["peso_lbs_cero"] = df.loc[df["Weight (lbs)"] == 0, "Name"].tolist()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].boxplot([df[c] for c in STATS], tick_labels=["PS", "Ataque", "Defensa", "At. esp.", "Def. esp.", "Velocidad"],
              patch_artist=True, boxprops=dict(facecolor="#ECE6DA"), medianprops=dict(color=ROJO),
              flierprops=dict(marker="o", markersize=3, markerfacecolor=GRIS, markeredgecolor=GRIS))
ax[0].set_title("Estadísticas base: atípicos por IQR")
ax[1].hist(np.log1p(df["Weight (hg)"]), bins=30, color=AZUL)
ax[1].set_title("Peso tras log(1 + hg): ya sin cola larga")
ax[1].set_xlabel("log(1 + peso en hg)")
fig.tight_layout()
fig.savefig(OUT / "fig_atipicos.png")
plt.close(fig)

# ---------------------------------------------------------------- 3.7 Nuevas variables (antes de relaciones para evaluarlas)
df["gen_num"] = df["Generation"].str.replace("generation-", "").map(
    {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9})
df["log_peso"] = np.log1p(df["Weight (hg)"])
df["log_altura"] = np.log1p(df["Height (dm)"])
df["densidad"] = np.log1p(df["Weight (hg)"] / (df["Height (dm)"] ** 2))
df["es_final"] = (df["Evolution Stage"] == df["Number of Evolution"]).astype(int)
df["sin_evolucion"] = (df["Number of Evolution"] == 1).astype(int)
df["es_mega"] = df["Form"].str.startswith(("Mega", "Primal")).astype(int)
df["es_regional"] = df["Form"].isin(["Alolan", "Galarian", "Hisuian", "Paldean"]).astype(int)
df["ofensiva_defensiva"] = (df["Attack"] + df["Special Attack"]) / (df["Defense"] + df["Special Defense"])
for c, n in zip(STATS[:5], ["prop_ps", "prop_ataque", "prop_defensa", "prop_at_esp", "prop_def_esp"]):
    df[n] = df[c] / df["Base Stat Total"]          # perfil; la velocidad queda implícita (suman 1)
PROPS = ["prop_ps", "prop_ataque", "prop_defensa", "prop_at_esp", "prop_def_esp"]
df["legendario"] = df["Legendary Status"].astype(int)
df["forma_alterna"] = df["Alt Form Flag"].astype(int)
NUEVAS = PROPS + ["gen_num", "log_peso", "log_altura", "densidad", "es_final", "sin_evolucion", "es_mega",
          "es_regional", "ofensiva_defensiva", "legendario", "forma_alterna"]

# ---------------------------------------------------------------- 3.5 Relaciones con la tasa de captura
cand = ["Base Stat Total"] + STATS + ["log_peso", "log_altura", "densidad", "Evolution Stage",
                                       "Number of Evolution", "es_final", "sin_evolucion", "legendario",
                                       "es_mega", "es_regional", "forma_alterna", "gen_num", "ofensiva_defensiva"] + PROPS
rel = pd.DataFrame(index=cand)
rel["pearson"] = [df[c].corr(df[OBJ]) for c in cand]
rel["spearman"] = [stats.spearmanr(df[c], df[OBJ]).statistic for c in cand]
rel["info_mutua"] = mutual_info_regression(df[cand], df[OBJ], random_state=42,
                                           discrete_features=[df[c].nunique() <= 9 for c in cand])
rel = rel.round(3).sort_values("info_mutua", ascending=False)
rel.to_csv(OUT / "relaciones.csv")
R["relaciones"] = rel.to_dict("index")

# categóricas: Kruskal-Wallis y eta cuadrado
cat_rel = {}
for c in ["Primary Typing", "Secondary Typing", "Color ID", "Generation"]:
    grupos = [g[OBJ].values for _, g in df.groupby(c)]
    h = stats.kruskal(*grupos)
    media = df[OBJ].mean()
    ss_b = sum(len(g) * (g.mean() - media) ** 2 for g in grupos)
    ss_t = ((df[OBJ] - media) ** 2).sum()
    cat_rel[c] = {"H": round(h.statistic, 1), "p": float(f"{h.pvalue:.2e}"), "eta2": round(ss_b / ss_t, 3)}
R["relaciones_categoricas"] = cat_rel

fig, ax = plt.subplots(figsize=(10, 4.6))
top = rel.head(12).iloc[::-1]
nombres = {"Base Stat Total": "Total de estadísticas", "Health": "PS", "Attack": "Ataque", "Defense": "Defensa",
           "Special Attack": "At. especial", "Special Defense": "Def. especial", "Speed": "Velocidad",
           "log_peso": "log peso", "log_altura": "log altura", "densidad": "densidad",
           "Evolution Stage": "Etapa evolutiva", "Number of Evolution": "N.º de etapas", "es_final": "es etapa final",
           "sin_evolucion": "sin evolución", "legendario": "legendario", "es_mega": "es Mega",
           "es_regional": "forma regional", "forma_alterna": "forma alterna", "gen_num": "generación",
           "ofensiva_defensiva": "ofensiva/defensiva", "prop_ps": "% PS", "prop_ataque": "% ataque",
           "prop_defensa": "% defensa", "prop_at_esp": "% at. esp.", "prop_def_esp": "% def. esp."}
y = np.arange(len(top))
ax.barh(y + 0.2, top["pearson"].abs(), height=0.4, color=GRIS, label="|Pearson| (lineal)")
ax.barh(y - 0.2, top["spearman"].abs(), height=0.4, color=AZUL, label="|Spearman| (monótona)")
ax.scatter(top["info_mutua"], y, color=ROJO, zorder=3, label="Información mutua (no lineal)")
ax.set_yticks(y, [nombres[i] for i in top.index])
ax.set_title("Relación de cada variable con la tasa de captura (12 más informativas)")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_relaciones.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.scatter(df["Base Stat Total"], df[OBJ], s=8, alpha=0.45, color=AZUL)
ax.set_xlabel("Total de estadísticas base")
ax.set_ylabel("Tasa de captura")
ax.set_title("Relación no lineal: escalones, no una recta")
fig.tight_layout()
fig.savefig(OUT / "fig_bst_tasa.png")
plt.close(fig)

# ---------------------------------------------------------------- 3.6 Reducción de dimensiones
X6 = StandardScaler().fit_transform(df[STATS])
pca = PCA().fit(X6)
var = pca.explained_variance_ratio_
R["pca_varianza"] = [round(v, 3) for v in var]
R["pca_acumulada"] = [round(v, 3) for v in np.cumsum(var)]
R["pca_cargas_pc1"] = dict(zip(STATS, np.round(pca.components_[0], 3)))
pc1 = pca.transform(X6)[:, 0]
R["corr_pc1_bst"] = round(abs(np.corrcoef(pc1, df["Base Stat Total"])[0, 1]), 3)
R["comp_90"] = int(np.argmax(np.cumsum(var) >= 0.90) + 1)
# multicolinealidad del total con las seis estadísticas
from numpy.linalg import lstsq
A = np.c_[np.ones(len(df)), df[STATS].values]
res = df["Base Stat Total"].values - A @ lstsq(A, df["Base Stat Total"].values, rcond=None)[0]
R["r2_bst_desde_stats"] = round(1 - res.var() / df["Base Stat Total"].var(), 6)

fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.bar(range(1, 7), var, color=AZUL)
ax.plot(range(1, 7), np.cumsum(var), color=ROJO, marker="o")
ax.axhline(0.9, color=GRIS, ls="--", lw=1)
ax.set_xticks(range(1, 7))
ax.set_xlabel("Componente principal")
ax.set_ylabel("Varianza explicada")
ax.set_title("PCA de las 6 estadísticas base")
fig.tight_layout()
fig.savefig(OUT / "fig_pca.png")
plt.close(fig)

# ---------------------------------------------------------------- 3.7 Codificación
onehot = pd.get_dummies(df[["Primary Typing", "Secondary Typing", "Color ID"]],
                        prefix=["tipo1", "tipo2", "color"], dtype=int)
# regla de descarte: información mutua < 0,02 y |Spearman| < 0,10 (no aporta ni lineal ni no lineal)
# La regla se evalúa solo con el 70 % de entrenamiento para no usar la tasa de las especies de prueba
dtr = df[entrena]
mi_tr = dict(zip(cand, mutual_info_regression(dtr[cand], dtr[OBJ], random_state=42,
                                              discrete_features=[df[c].nunique() <= 9 for c in cand])))
sp_tr = {c: stats.spearmanr(dtr[c], dtr[OBJ]).statistic for c in cand}
DESCARTE = [c for c in cand if mi_tr[c] < 0.02 and abs(sp_tr[c]) < 0.10]
R["descarte_entrenamiento"] = {c: {"info_mutua": round(mi_tr[c], 3), "spearman": round(sp_tr[c], 3)} for c in DESCARTE}
R["descartadas_por_relacion"] = DESCARTE
FINAL_NUM = ["Base Stat Total"] + PROPS + ["log_peso", "log_altura", "densidad", "Evolution Stage", "Number of Evolution",
                     "es_final", "sin_evolucion", "legendario", "es_mega", "es_regional", "forma_alterna",
                     "gen_num", "ofensiva_defensiva"]
FINAL_NUM = [c for c in FINAL_NUM if c not in DESCARTE]
R["final_numericas"] = FINAL_NUM
prep = pd.concat([df[["National Dex #", "Name"]], df[FINAL_NUM], onehot, df[[OBJ]]], axis=1)
prep.to_csv(OUT / "dataset_preparado.csv", index=False)
R["onehot_columnas"] = {"tipo1": int(onehot.filter(like="tipo1_").shape[1]),
                        "tipo2": int(onehot.filter(like="tipo2_").shape[1]),
                        "color": int(onehot.filter(like="color_").shape[1])}
R["predictoras_finales"] = int(prep.shape[1] - 3)
R["predictoras_numericas"] = len(FINAL_NUM)

# ---------------------------------------------------------------- 3.8 Balanceo
bins = pd.cut(df[OBJ], [0, 3, 45, 120, 255], labels=["3", "4-45", "46-120", "121-255"])
R["tramos_tasa"] = {str(k): int(v) for k, v in bins.value_counts().sort_index().items()}

# Gen I-VII (alcance de la app)
R["filas_gen1_7"] = int((df["gen_num"] <= 7).sum())
R["formas_alternas"] = int(df["Alt Form Flag"].sum())

json.dump(R, open(OUT / "resumen.json", "w", encoding="utf8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(R, ensure_ascii=False, indent=1, default=str))
