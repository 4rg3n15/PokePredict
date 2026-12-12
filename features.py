"""
Preparación de una especie nueva y predicción de su tasa de captura (numeral 5).

Aplica a un registro nuevo exactamente las mismas transformaciones del numeral 3
(preparacion_datos.py) y usa el modelo del numeral 4 (Random Forest sobre ln(tasa))
con la regla de seguridad para legendarios.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).parent
TIPOS = ["bug", "dark", "dragon", "electric", "fairy", "fighting", "fire", "flying", "ghost", "grass",
         "ground", "ice", "normal", "poison", "psychic", "rock", "steel", "water"]
COLORES = ["black", "blue", "brown", "gray", "green", "pink", "purple", "red", "white", "yellow"]
STATS = ["Health", "Attack", "Defense", "Special Attack", "Special Defense", "Speed"]


def cargar_modelo(ruta=RAIZ / "modelo" / "modelo_final.joblib"):
    return joblib.load(ruta)


def construir_features(registro: dict, columnas: list) -> pd.DataFrame:
    """registro: claves del dataset original (Primary Typing, Secondary Typing, Generation (1-9),
    Legendary Status, Form, Alt Form Flag, Evolution Stage, Number of Evolution, Color ID,
    Height (dm), Weight (hg) y las 6 estadísticas)."""
    r = dict(registro)
    tipo2 = r.get("Secondary Typing") or "ninguno"
    for clave, permitidos in (("Primary Typing", TIPOS), ("Color ID", COLORES)):
        if r[clave] not in permitidos:
            raise ValueError(f"{clave} no válido: {r[clave]}")
    if tipo2 != "ninguno" and tipo2 not in TIPOS:
        raise ValueError(f"Secondary Typing no válido: {tipo2}")
    if not 1 <= r["Evolution Stage"] <= r["Number of Evolution"] <= 3:
        raise ValueError("La etapa evolutiva debe estar entre 1 y el número de etapas (máximo 3)")
    if any(not 1 <= r[s] <= 255 for s in STATS):
        raise ValueError("Cada estadística base debe estar entre 1 y 255")
    if r["Height (dm)"] < 1 or r["Weight (hg)"] < 1:
        raise ValueError("La altura y el peso deben ser de al menos 1 dm y 1 hg")
    bst = sum(r[s] for s in STATS)
    forma = r.get("Form", "Base")
    f = {"Base Stat Total": bst,
         "prop_ps": r["Health"] / bst, "prop_ataque": r["Attack"] / bst, "prop_defensa": r["Defense"] / bst,
         "prop_at_esp": r["Special Attack"] / bst, "prop_def_esp": r["Special Defense"] / bst,
         "log_peso": np.log1p(r["Weight (hg)"]), "log_altura": np.log1p(r["Height (dm)"]),
         "densidad": np.log1p(r["Weight (hg)"] / r["Height (dm)"] ** 2),
         "Evolution Stage": r["Evolution Stage"], "Number of Evolution": r["Number of Evolution"],
         "es_final": int(r["Evolution Stage"] == r["Number of Evolution"]),
         "sin_evolucion": int(r["Number of Evolution"] == 1),
         "legendario": int(bool(r["Legendary Status"])),
         "es_mega": int(str(forma).startswith(("Mega", "Primal"))),
         "forma_alterna": int(bool(r.get("Alt Form Flag", forma != "Base"))),
         "gen_num": int(r["Generation"]),
         "ofensiva_defensiva": (r["Attack"] + r["Special Attack"]) / (r["Defense"] + r["Special Defense"])}
    for t in TIPOS:
        f[f"tipo1_{t}"] = int(r["Primary Typing"] == t)
    for t in TIPOS + ["ninguno"]:
        f[f"tipo2_{t}"] = int(tipo2 == t)
    for c in COLORES:
        f[f"color_{c}"] = int(r["Color ID"] == c)
    return pd.DataFrame([f])[columnas]


def predecir(paquete: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Tasa predicha (con la regla de seguridad para legendarios) e intervalo P10–P90 de los árboles."""
    m = paquete["modelo"]
    q = paquete.get("percentil_legendarios") or 50
    arboles = np.stack([t.predict(X.values) for t in m.regressor_.estimators_])   # ln(tasa) por árbol
    media = np.exp(arboles.mean(0))
    baja = np.exp(np.percentile(arboles, q, axis=0))
    leg = X["legendario"].values == 1
    final = np.where(leg, baja, media)
    return pd.DataFrame({
        "tasa_modelo": np.clip(media, 3, 255),
        "tasa_final": np.clip(np.round(final), 3, 255).astype(int),
        "regla_seguridad": leg,
        "p10": np.clip(np.exp(np.percentile(arboles, 10, axis=0)), 3, 255),
        "p90": np.clip(np.exp(np.percentile(arboles, 90, axis=0)), 3, 255),
    })
