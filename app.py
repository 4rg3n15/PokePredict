"""
Calculadora de captura Pokémon (generaciones I a VII) — numeral 5 del trabajo final.

Modo 1: Pokémon de los juegos. Usa la tasa de captura oficial y muestra al lado la del modelo.
Modo 2: especie nueva. Prepara sus datos como en el numeral 3 y usa la tasa que predice el modelo.

Ejecutar: streamlit run app.py
"""
import math
from pathlib import Path

import pandas as pd
import streamlit as st

from features import COLORES, TIPOS, cargar_modelo, construir_features, predecir
from motor_captura import (ESTADOS, EXCLUIDAS, FORMAS_SALVAJES, ROMANOS, TITULOS, UBICACIONES,
                           Especie, analizar, tasa_del_titulo)

RAIZ = Path(__file__).parent
COLORES_VIDA = ["Verde", "Amarilla", "Roja"]
EST_CORTO = {"Sin estado": "Sin estado", "Paralizado": "Paralizado", "Dormido": "Dormido", "Congelado": "Congelado",
             "Envenenado": "Envenenado", "Gravemente envenenado": "Grav. envenenado", "Quemado": "Quemado"}
TIPOS_ES = {"bug": "Bicho", "dark": "Siniestro", "dragon": "Dragón", "electric": "Eléctrico", "fairy": "Hada",
            "fighting": "Lucha", "fire": "Fuego", "flying": "Volador", "ghost": "Fantasma", "grass": "Planta",
            "ground": "Tierra", "ice": "Hielo", "normal": "Normal", "poison": "Veneno", "psychic": "Psíquico",
            "rock": "Roca", "steel": "Acero", "water": "Agua"}
COLORES_ES = {"black": "Negro", "blue": "Azul", "brown": "Marrón", "gray": "Gris", "green": "Verde", "pink": "Rosa",
              "purple": "Morado", "red": "Rojo", "white": "Blanco", "yellow": "Amarillo"}

st.set_page_config(page_title="Calculadora de captura Pokémon", page_icon="🎯", layout="wide")


@st.cache_data
def cargar_datos():
    crudo = pd.read_csv(RAIZ / "data" / "all_pokemon_data.csv")
    prep = pd.read_csv(RAIZ / "data" / "dataset_preparado.csv")
    nuevas = pd.read_csv(RAIZ / "datos_nuevos" / "especies_nuevas.csv")
    return crudo, prep, nuevas


@st.cache_resource
def modelo():
    return cargar_modelo()


def gen_de(texto):
    sufijo = texto.split("-")[1]
    return ROMANOS.index(sufijo) + 1 if sufijo in ROMANOS else 99


def especies_del_titulo(crudo, gen):
    ok = crudo["Generation"].map(gen_de) <= gen
    ok &= crudo["Form"].isin(FORMAS_SALVAJES)
    if gen < 7:
        ok &= crudo["Form"] != "Alolan"
    return crudo.loc[ok, "Name"].tolist()


def bonito(nombre):
    return nombre.replace("-", " ").title()


def color_celda(v):
    if v <= 1:
        return "background-color:#2E7D6B;color:white;font-weight:600"
    if v == 2:
        return "background-color:#8CC5AE;color:#16213A"
    if v == 3:
        return "background-color:#F2C14E;color:#16213A"
    if v <= 6:
        return "background-color:#F4B183;color:#16213A"
    if v <= 9:
        return "background-color:#E07A5F;color:white"
    return "background-color:#C8361F;color:white"


# ------------------------------------------------------------------ barra lateral: el encuentro
crudo, prep, nuevas = cargar_datos()
paquete = modelo()
st.sidebar.title("🎯 El encuentro")
modo = st.sidebar.radio("Modo", ["Pokémon de los juegos", "Especie nueva"],
                        help="Modo 1 usa la tasa oficial; modo 2 usa la tasa que predice el modelo.")
titulo = st.sidebar.selectbox("Título de juego", list(TITULOS), index=len(TITULOS) - 1)
reglas = TITULOS[titulo]
gen = reglas["gen"]
ubicaciones = [u for u in UBICACIONES if u != "Bajo el agua" or reglas.get("submarino")]
nivel = st.sidebar.slider("Nivel del Pokémon salvaje", 1, 100, 30)
ubicacion = st.sidebar.selectbox("Ubicación", ubicaciones)
capturado = st.sidebar.checkbox("Ya tengo esta especie registrada como capturada")
inventario = st.sidebar.multiselect("Poké Balls que tienes", reglas["bolas"], default=reglas["bolas"],
                                    help=f"No se incluyen {EXCLUIDAS}.")
with st.sidebar.expander("Opcionales (Nivel Ball y Amor Ball)"):
    usar_nivel = st.checkbox("Indicar el nivel de mi Pokémon", value=False)
    nivel_propio = st.number_input("Nivel de mi Pokémon", 1, 100, 50) if usar_nivel else None
    amor = st.checkbox("Mi Pokémon es de la misma especie y del sexo opuesto (Amor Ball)")

# ------------------------------------------------------------------ cabecera
st.title("Calculadora de captura Pokémon")
st.caption("Juegos principales de las generaciones I a VII · Proyecto CRISP-DM · Argenis Omaña Molina")

# ------------------------------------------------------------------ especie
if modo == "Pokémon de los juegos":
    lista = especies_del_titulo(crudo, gen)
    defecto = lista.index("gyarados") if "gyarados" in lista else 0
    nombre = st.selectbox(f"Pokémon ({len(lista)} disponibles en {titulo})", lista, index=defecto, format_func=bonito)
    fila = crudo[crudo["Name"] == nombre].iloc[0]
    X = prep.loc[prep["Name"] == nombre, paquete["columnas"]]
    pred = predecir(paquete, X).iloc[0]
    tasa = tasa_del_titulo(nombre, titulo, int(fila["Catch Rate"]))
    especie = None
    if tasa != int(fila["Catch Rate"]):
        st.info(f"En {titulo} la tasa de {bonito(nombre)} era {tasa}; en los juegos recientes es {int(fila['Catch Rate'])}. "
                "La calculadora usa la de este título.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tasa de captura oficial en este título", tasa, help="De 3 (muy difícil) a 255 (muy fácil). Es la que usa la calculadora.")
    c2.metric("Tasa que estima el modelo", f"{pred['tasa_final']}",
              delta=f"{pred['tasa_final'] - tasa:+d} frente a la oficial", delta_color="off",
              help="Random Forest del numeral 4. Esta especie estuvo en el entrenamiento final, así que la estimación es optimista.")
    c3.metric("Tipos", " / ".join(TIPOS_ES[t] for t in (fila["Primary Typing"], fila["Secondary Typing"]) if isinstance(t, str)))
    c4.metric("Legendario", "Sí" if prep.loc[prep["Name"] == nombre, "legendario"].iloc[0] else "No")
else:
    st.subheader("Datos de la especie nueva")
    presets = ["(en blanco)"] + nuevas["Name"].tolist()
    base = st.selectbox("Cargar un ejemplo de las especies nuevas del numeral 5", presets, index=presets.index("Aurorion"))
    b = nuevas[nuevas["Name"] == base].iloc[0] if base != "(en blanco)" else None
    v = lambda col, d: (b[col] if b is not None and not (isinstance(b[col], float) and math.isnan(b[col])) else d)
    c1, c2, c3, c4 = st.columns(4)
    nombre = c1.text_input("Nombre", v("Name", "Especie nueva"))
    tipo1 = c2.selectbox("Tipo principal", TIPOS, index=TIPOS.index(v("Primary Typing", "normal")), format_func=TIPOS_ES.get)
    op2 = ["ninguno"] + TIPOS
    tipo2 = c3.selectbox("Segundo tipo", op2, index=op2.index(v("Secondary Typing", "ninguno")),
                         format_func=lambda t: "Ninguno" if t == "ninguno" else TIPOS_ES[t])
    color = c4.selectbox("Color de la Pokédex", COLORES, index=COLORES.index(v("Color ID", "gray")), format_func=COLORES_ES.get)
    c1, c2, c3, c4 = st.columns(4)
    n_etapas = c1.selectbox("Etapas de su línea evolutiva", [1, 2, 3], index=int(v("Number of Evolution", 1)) - 1)
    etapa = c2.selectbox("Etapa de esta especie", list(range(1, n_etapas + 1)), index=min(int(v("Evolution Stage", 1)), n_etapas) - 1)
    altura = c3.number_input("Altura (m)", 0.1, 100.0, float(v("Height (dm)", 10)) / 10, step=0.1)
    peso = c4.number_input("Peso (kg)", 0.1, 999.9, float(v("Weight (hg)", 100)) / 10, step=0.1)
    legendario = st.checkbox("Es legendario o singular", value=bool(v("Legendary Status", False)))
    nombres_st = ["Health", "Attack", "Defense", "Special Attack", "Special Defense", "Speed"]
    etiquetas = ["PS", "Ataque", "Defensa", "Ataque especial", "Defensa especial", "Velocidad"]
    cols = st.columns(6)
    stats = {s: cols[i].number_input(etiquetas[i], 1, 255, int(v(s, 60))) for i, s in enumerate(nombres_st)}
    registro = {"Primary Typing": tipo1, "Secondary Typing": None if tipo2 == "ninguno" else tipo2, "Generation": 10,
                "Legendary Status": legendario, "Form": "Base", "Alt Form Flag": False, "Evolution Stage": etapa,
                "Number of Evolution": n_etapas, "Color ID": color, "Height (dm)": round(altura * 10),
                "Weight (hg)": round(peso * 10), **stats}
    try:
        X = construir_features(registro, paquete["columnas"])
    except ValueError as e:
        st.error(str(e))
        st.stop()
    pred = predecir(paquete, X).iloc[0]
    tasa = int(pred["tasa_final"])
    especie = Especie(nombre, tasa, stats["Health"], stats["Speed"], peso,
                      tuple(t for t in (tipo1, None if tipo2 == "ninguno" else tipo2) if t), 1, "Base")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tasa predicha (usada)", tasa)
    c2.metric("Promedio de los 300 árboles", f"{pred['tasa_modelo']:.1f}")
    c3.metric("Rango probable (P10–P90)", f"{pred['p10']:.0f}–{pred['p90']:.0f}")
    c4.metric("Regla de seguridad", "Aplicada" if pred["regla_seguridad"] else "No aplica",
              help=f"A los legendarios se les asigna el percentil {paquete['percentil_legendarios']} de los árboles: "
                   "una tasa más baja, para no prometer menos Poké Balls de las necesarias.")
    with st.expander("Ver los datos preparados que entran al modelo (numeral 3)"):
        st.dataframe(X.T.rename(columns={0: "valor"}), use_container_width=True)

# ------------------------------------------------------------------ cálculo
try:
    r = analizar(crudo, nombre, titulo, nivel, ubicacion, capturado, inventario or None,
                 nivel_propio=nivel_propio, amor=amor, especie=especie)
except ValueError as e:
    st.error(str(e))
    st.stop()
if not inventario:
    st.warning("No marcaste ninguna Poké Ball; se muestran todas las del título.")

st.markdown(f"**{bonito(nombre)}** · nivel {nivel} · {ubicacion.lower()} · {titulo} · PS máximos calculados: **{r['M']}** · "
            f"{len(r['inventario'])} de {len(reglas['bolas'])} Poké Balls disponibles")

tab1, tab2, tab3, tab4 = st.tabs(["✅ Qué bola usar", "📊 Las bolas en los 21 escenarios", "🧾 Qué necesita cada bola", "ℹ️ Cómo funciona"])

with tab1:
    st.markdown("Bola con menos lanzamientos esperados entre las que tienes, para cada color de la barra de vida y cada estado.")
    filas = {}
    for c in COLORES_VIDA:
        filas[c] = {}
        for e in ESTADOS:
            rec = r["recomendacion"][(c, e)]
            txt = f"{rec['bola'].replace(' Ball', '')}: {rec['esperadas']:.1f} (95 %: {rec['N95']})"
            filas[c][EST_CORTO[e]] = txt
    st.dataframe(pd.DataFrame(filas).T, use_container_width=True)
    mejor = min(r["recomendacion"].items(), key=lambda kv: (round(kv[1]["esperadas"], 2),
                                                            COLORES_VIDA.index(kv[0][0]), ESTADOS.index(kv[0][1])))
    (c, e), rec = mejor
    verde = r["recomendacion"][("Verde", "Sin estado")]
    st.success(f"Sin preparar nada (barra verde, sin estado): **{verde['bola']}**, {verde['esperadas']:.1f} lanzamientos en promedio "
               f"y {verde['N95']} para 95 % de seguridad.  \nMejor escenario posible: barra **{c.lower()}** y **{e.lower()}** con "
               f"**{rec['bola']}**: {rec['esperadas']:.1f} en promedio.")
    for esc, rr in r["recomendacion"].items():
        if "combinacion" in rr and esc == ("Verde", "Sin estado"):
            st.info(f"Truco: {rr['combinacion'][0]} baja el promedio a {rr['combinacion'][1]:.1f}.")

with tab2:
    st.markdown("Poké Balls que hacen falta **en promedio** (redondeado hacia arriba) para cada bola del título. "
                "Verde oscuro = 1 bola · amarillo = 3 · rojo = 10 o más.")
    for c in COLORES_VIDA:
        st.markdown(f"**Barra {c.lower()}**")
        tabla = pd.DataFrame({b: {EST_CORTO[e]: r["matriz"][b][(c, e)]["N"] for e in ESTADOS} for b in r["matriz"]}).T
        tabla.index = [f"{b}{'' if b in r['inventario'] else ' (no la tienes)'}" for b in tabla.index]
        st.dataframe(tabla.style.map(color_celda), use_container_width=True, height=min(38 + 35 * len(tabla), 780))

with tab3:
    st.markdown(f"Condición mínima: el escenario más fácil (menos daño y estado más sencillo) en que la bola lo atrapa con "
                f"**{r['meta']} bolas o menos** en promedio.")
    fichas = []
    for b, f in r["fichas"].items():
        cm = f["condicion_minima"]
        fichas.append({"Poké Ball": b, "¿La tienes?": "Sí" if f["en_inventario"] else "No",
                       "Qué la activa aquí": f["efecto"],
                       "Verde, sin estado": round(f["peor"]["esperadas"], 1),
                       "Mejor escenario": f"{f['mejor_escenario'][0]}, {f['mejor_escenario'][1].lower()}: {f['mejor']['esperadas']:.1f}",
                       f"Condición mínima (≤ {r['meta']})": f"Barra {cm[0].lower()}, {cm[1].lower()}" if cm else "No llega"})
    st.dataframe(pd.DataFrame(fichas), use_container_width=True, hide_index=True, height=min(38 + 35 * len(fichas), 780))

with tab4:
    st.markdown(f"""
**Qué calcula.** La probabilidad de atrapar al Pokémon con cada lanzamiento sale de la fórmula de cada generación
(The Cave of Dragonflies y Bulbapedia). En las generaciones VI y VII:

`X = ((3M − 2H) / 3M) · C · B · S`  y  `p ≈ (X / 255)^(3/4)`;  Poké Balls esperadas = `1 / p`.

- **M**: PS máximos del Pokémon salvaje (se calculan con su nivel y sus PS base).
- **H**: PS que le quedan (límite superior de cada color de la barra, para no prometer de menos).
- **C**: tasa de captura de la especie (3 a 255). En el modo 1 es la oficial; en el modo 2 la predice el modelo.
- **B**: multiplicador de la Poké Ball, que puede depender del lugar, el nivel o si ya está capturado.
- **S**: estado alterado (dormido o congelado ×2,5; paralizado, envenenado o quemado ×1,5 en la generación VII).

**El modelo.** Random Forest de 300 árboles entrenado sobre el logaritmo de la tasa con 1184 especies y formas.
En prueba: error relativo (MAE-log) de 0,40 y MAE de 28 puntos de tasa. A los legendarios se les aplica una regla de
seguridad (percentil {paquete['percentil_legendarios']} de los árboles) para no prometer menos bolas de las necesarias.

**No incluye** {EXCLUIDAS}, capturas críticas ni poderes de captura (O-Poder, Rotom Captura).
""")
