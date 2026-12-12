"""
Motor de reglas de captura Pokémon para los juegos principales de las generaciones I a VII.

Entradas: título del juego, Pokémon, nivel, ubicación, si la especie ya fue capturada y las
Poké Balls que tiene el jugador (por defecto, todas las del título).
Opcionales: nivel de tu Pokémon (Nivel Ball) y si tu Pokémon es de la misma especie y sexo
opuesto (Amor Ball).

Salida:
  1. Matriz completa: para cada bola del título, cada color de la barra de vida (verde,
     amarilla, roja) y cada uno de los 7 estados, cuántas bolas hacen falta en promedio y
     para 95 % de seguridad.
  2. Recomendación por escenario entre las bolas que tiene el jugador.
  3. Ficha por bola: qué la activa, su mejor escenario y la condición más fácil para
     atrapar al Pokémon con 3 bolas o menos en promedio.

No se incluyen la Master Ball, la Safari Ball ni las bolas de zonas especiales
(Parque, Competi, Ensueño) ni la Gloria Ball.

La tasa de captura C sale del dataset "1025 Pokémon" (Kaggle) o, para una especie sin tasa
conocida, del modelo de regresión del proyecto (parámetro tasa_predicha).

Fuentes: The Cave of Dragonflies (Gen I, II, III-IV, V, VI-VII) y Bulbapedia (Poké Ball, HP, Stat).
"""
import math
from dataclasses import dataclass

import pandas as pd

ESTADOS = ["Sin estado", "Paralizado", "Dormido", "Congelado", "Envenenado",
           "Gravemente envenenado", "Quemado"]
GRUPO_ESTADO = {"Sin estado": "none", "Paralizado": "leve", "Envenenado": "leve",
                "Gravemente envenenado": "leve", "Quemado": "leve",
                "Dormido": "fuerte", "Congelado": "fuerte"}
UBICACIONES = ["Hierba o camino de día", "Hierba o camino de noche", "Cueva",
               "Surfeando", "Pescando", "Bajo el agua"]

ULTRAENTES = {"nihilego", "buzzwole", "pheromosa", "xurkitree", "celesteela", "kartana",
              "guzzlord", "poipole", "naganadel", "stakataka", "blacephalon"}
PIEDRA_LUNAR = {"nidorina", "nidorino", "clefairy", "jigglypuff", "skitty", "munna"}
# Formas que pueden aparecer en estado salvaje en los juegos I a VII. Las demás (Megaevoluciones,
# formas Primigenias, formas regionales posteriores, formas de combate o fusión, Tótem) no se capturan.
FORMAS_SALVAJES = {"Base", "Alolan", "Sandy", "Trash", "Pom-pom", "Pau", "Sensu",
                   "Red", "Orange", "Yellow", "Green", "Blue", "Indigo", "Violet"}
ROMANOS = ["i", "ii", "iii", "iv", "v", "vi", "vii"]

# Títulos de juego del alcance: generación, bolas que el jugador puede usar en un combate normal
# (sin Master Ball ni bolas de zonas especiales) y reglas propias del título.
_G3 = ["Poké Ball", "Super Ball", "Ultra Ball", "Malla Ball", "Buceo Ball", "Nido Ball",
       "Acopio Ball", "Turno Ball", "Lujo Ball", "Honor Ball"]
_G4 = _G3 + ["Ocaso Ball", "Sana Ball", "Veloz Ball"]
_BONGURI = ["Rapid Ball", "Nivel Ball", "Cebo Ball", "Peso Ball", "Amor Ball", "Amigo Ball", "Luna Ball"]
TITULOS = {
    "Rojo, Azul y Amarillo": {"gen": 1, "bolas": ["Poké Ball", "Super Ball", "Ultra Ball"]},
    "Oro, Plata y Cristal": {"gen": 2, "bolas": ["Poké Ball", "Super Ball", "Ultra Ball"] + _BONGURI},
    "Rubí y Zafiro": {"gen": 3, "bolas": _G3, "submarino": True, "toxico_sin_bono": True},
    "Esmeralda": {"gen": 3, "bolas": _G3, "submarino": True},
    "Rojo Fuego y Verde Hoja": {"gen": 3, "bolas": _G3},
    "Diamante, Perla y Platino": {"gen": 4, "bolas": _G4},
    "HeartGold y SoulSilver": {"gen": 4, "bolas": _G4 + _BONGURI},
    "Negro, Blanco, Negro 2 y Blanco 2": {"gen": 5, "bolas": _G4},
    "X e Y": {"gen": 6, "bolas": _G4},
    "Rubí Omega y Zafiro Alfa": {"gen": 6, "bolas": _G4, "submarino": True},
    "Sol, Luna, Ultrasol y Ultraluna": {"gen": 7, "bolas": _G4 + ["Ente Ball"] + _BONGURI},
}
EXCLUIDAS = "Master Ball, Safari Ball, Parque Ball, Competi Ball, Ensueño Ball y Gloria Ball"

# El dataset trae una sola tasa por especie (la de los juegos recientes). Estas especies tuvieron otra
# tasa en títulos anteriores (Bulbapedia, "List of Pokémon by catch rate", sección "Changes to catch rate").
# Sol/Luna y Ultrasol/Ultraluna se analizan juntos: donde la tasa cambió entre ellos se usa la más baja,
# para no prometer menos Poké Balls de las necesarias.
_ANTES_ORAS = ["Rubí y Zafiro", "Esmeralda", "Rojo Fuego y Verde Hoja", "Diamante, Perla y Platino",
               "HeartGold y SoulSilver", "Negro, Blanco, Negro 2 y Blanco 2", "X e Y"]
_SM = "Sol, Luna, Ultrasol y Ultraluna"
TASAS_POR_TITULO = {
    "raticate": {t: 90 for t in ["Rojo, Azul y Amarillo", "Oro, Plata y Cristal"]},
    "kyogre": {t: 5 for t in _ANTES_ORAS}, "groudon": {t: 5 for t in _ANTES_ORAS},
    "dialga": {t: 30 for t in _ANTES_ORAS}, "palkia": {t: 30 for t in _ANTES_ORAS},
    "reshiram": {t: 45 for t in _ANTES_ORAS}, "zekrom": {t: 45 for t in _ANTES_ORAS},
    "rayquaza": {t: 3 for t in _ANTES_ORAS},
    "buzzwole": {_SM: 25}, "xurkitree": {_SM: 30}, "celesteela": {_SM: 25}, "guzzlord": {_SM: 15},
    "necrozma": {_SM: 3}, "poipole": {_SM: 3}, "naganadel": {_SM: 3}, "stakataka": {_SM: 3}, "blacephalon": {_SM: 3},
}


def tasa_del_titulo(nombre: str, titulo: str, tasa_dataset: int) -> int:
    """Tasa oficial de la especie en ese título."""
    return TASAS_POR_TITULO.get(nombre, {}).get(titulo, tasa_dataset)


@dataclass
class Especie:
    nombre: str
    tasa: int            # C
    ps_base: int         # Health
    velocidad: int       # Speed
    peso_kg: float       # Weight (hg) / 10
    tipos: tuple
    generacion: int
    forma: str


def cargar_especie(df: pd.DataFrame, nombre: str, tasa_predicha: int | None = None) -> Especie:
    fila = df[df["Name"].str.lower() == nombre.strip().lower()]
    if fila.empty:
        raise ValueError(f"'{nombre}' no está en el dataset")
    r = fila.iloc[0]
    sufijo = r["Generation"].split("-")[1]
    gen = ROMANOS.index(sufijo) + 1 if sufijo in ROMANOS else 99
    tipos = tuple(t for t in (r["Primary Typing"], r["Secondary Typing"]) if isinstance(t, str))
    return Especie(r["Name"], int(tasa_predicha if tasa_predicha is not None else r["Catch Rate"]),
                   int(r["Health"]), int(r["Speed"]), r["Weight (hg)"] / 10, tipos, gen, r["Form"])


def validar(esp: Especie, nivel: int, titulo: str, ubicacion: str, nivel_propio: int | None) -> None:
    if titulo not in TITULOS:
        raise ValueError(f"Título no válido: {titulo}")
    gen = TITULOS[titulo]["gen"]
    if not 1 <= nivel <= 100:
        raise ValueError("El nivel debe estar entre 1 y 100")
    if nivel_propio is not None and not 1 <= nivel_propio <= 100:
        raise ValueError("El nivel de tu Pokémon debe estar entre 1 y 100")
    if esp.generacion > gen:
        raise ValueError(f"{esp.nombre} no existe en {titulo}")
    if esp.forma == "Alolan" and gen < 7:
        raise ValueError("Las formas de Alola solo existen en Sol, Luna, Ultrasol y Ultraluna")
    if esp.forma not in FORMAS_SALVAJES:
        raise ValueError("Esta forma no aparece en estado salvaje en los juegos de las generaciones I a VII")
    if ubicacion not in UBICACIONES:
        raise ValueError(f"Ubicación no válida: {ubicacion}")
    if ubicacion == "Bajo el agua" and not TITULOS[titulo].get("submarino"):
        raise ValueError("Solo Rubí, Zafiro, Esmeralda, Rubí Omega y Zafiro Alfa tienen zonas bajo el agua")


def ps_maximos(base: int, nivel: int, gen: int) -> int:
    """PS máximos de un ejemplar promedio: DV 8 (gen I-II) o IV 15 (gen III+), sin entrenamiento."""
    if base == 1:                       # Shedinja
        return 1
    if gen <= 2:
        return (base + 8) * 2 * nivel // 100 + nivel + 10
    return (2 * base + 15) * nivel // 100 + nivel + 10


def ps_por_color(M: int, gen: int) -> dict:
    """PS actuales en el límite superior de cada color (caso conservador)."""
    if gen == 1:   # barra de 48 píxeles: amarilla con 26 o menos, roja con 9 o menos
        amarilla = max(h for h in range(1, M + 1) if 48 * h // M <= 26)
        roja = max([h for h in range(1, M + 1) if 48 * h // M <= 9] or [1])
    else:          # verde > 1/2, amarilla entre 1/5 y 1/2, roja < 1/5
        amarilla = max(1, M // 2)
        roja = max(1, math.ceil(M / 5) - 1)
    return {"Verde": M, "Amarilla": amarilla, "Roja": roja}


# --------------------------------------------------------------- probabilidad por lanzamiento
def p_gen1(C, M, H, bola, estado):
    T = {"Super Ball": 201, "Ultra Ball": 151}.get(bola, 256)
    K = 8 if bola == "Super Ball" else 12
    S = {"none": 0, "leve": 12, "fuerte": 25}[GRUPO_ESTADO[estado]]
    F = min(255, (M * 255 // K) // max(1, H // 4))
    return S / T + min(C + 1, T - S) / T * (F + 1) / 256


def p_gen2(C_bola, M, H, estado):
    S = 10 if GRUPO_ESTADO[estado] == "fuerte" else 0      # parálisis, veneno y quemadura: error del juego
    a, b = 3 * M, 2 * H
    if a > 255:
        a, b = a // 4, b // 4
    X = min(255, max((a - b) * C_bola // a, 1) + S)
    return (X + 1) / 256


def p_moderna(C, M, H, B, estado, gen):
    if gen in (3, 4):
        S = {"none": 1, "leve": 1.5, "fuerte": 2}[GRUPO_ESTADO[estado]]
        X = max(1, int(int((3 * M - 2 * H) * int(C * B) / (3 * M)) * S))
        if X >= 255:
            return 1.0
        Y = int(1048560 / int(math.sqrt(int(math.sqrt(int(16711680 / X))))))
        return min(1.0, (Y / 65536) ** 4)
    S = {"none": 1, "leve": 1.5, "fuerte": 2.5}[GRUPO_ESTADO[estado]]
    X = (3 * M - 2 * H) * C * B / (3 * M) * S
    if X >= 255:
        return 1.0
    if gen == 5:
        return (int(65536 / (255 / X) ** 0.25) / 65536) ** 3
    return (int(65536 / (255 / X) ** (3 / 16)) / 65536) ** 4


# --------------------------------------------------------------- efecto de cada bola
def peso_bono(peso_kg, gen):
    if gen == 2:
        return 40 if peso_kg >= 409.6 else 30 if peso_kg >= 307.2 else 20 if peso_kg >= 204.8 else 0 if peso_kg >= 102.4 else -20
    if gen == 4:   # HeartGold y SoulSilver, con el error que resta 20 al resto
        return 40 if peso_kg >= 409.6 else 30 if peso_kg >= 307.2 else 20 if peso_kg >= 204.8 else -20
    return 30 if peso_kg >= 300 else 20 if peso_kg >= 200 else 0 if peso_kg >= 100 else -20


def nivel_bono(nivel_propio, nivel, gen):
    if nivel_propio is None:
        return 1
    if gen == 7:
        return 8 if nivel_propio // 4 >= nivel else 4 if nivel_propio // 2 >= nivel else 2 if nivel_propio > nivel else 1
    return 8 if nivel_propio // 4 > nivel else 4 if nivel_propio // 2 > nivel else 2 if nivel_propio > nivel else 1


def efecto(nombre, esp, nivel, gen, ubicacion, capturado, nivel_propio, amor):
    """Devuelve (modo, valor, motivo). modo: 'B' multiplica, 'C' cambia la tasa, 'turno', 'veloz', 'master'."""
    agua_bicho = any(t in ("water", "bug") for t in esp.tipos)
    noche_cueva = ubicacion in ("Hierba o camino de noche", "Cueva")
    pescando = ubicacion == "Pescando"
    en_agua = ubicacion == "Bajo el agua" if gen == 3 else ubicacion in ("Surfeando", "Pescando", "Bajo el agua")
    sin_efecto = ("B", 1, "Sin bono de captura")
    if nombre == "Master Ball":
        return ("master", None, "Captura segura; hay una sola por partida")
    if nombre == "Poké Ball":
        return ("B", 1, "Bola básica")
    if nombre == "Super Ball":
        return ("B", 1.5, "×1,5" if gen > 1 else "Rango de azar menor")
    if nombre == "Ultra Ball":
        return ("B", 2, "×2" if gen > 1 else "Rango de azar menor")
    if nombre == "Malla Ball":
        v = 3.5 if gen == 7 else 3
        return ("B", v, f"×{v:g} contra Agua o Bicho".replace(".", ",")) if agua_bicho else ("B", 1, "Solo sirve contra Agua o Bicho")
    if nombre == "Buceo Ball":
        cond = "bajo el agua" if gen == 3 else "en el agua (surfeando, pescando o buceando)"
        return ("B", 3.5, f"×3,5 {cond}") if en_agua else ("B", 1, f"Solo sirve {cond}")
    if nombre == "Nido Ball":
        v = max(1, ((40 if gen <= 4 else 41) - nivel) / 10) if (gen <= 4 or nivel < 30) else 1
        return ("B", v, f"×{v:g} por el nivel".replace(".", ",") if v > 1 else "Nivel muy alto para la Nido Ball")
    if nombre == "Acopio Ball":
        v = 3.5 if gen == 7 else 3
        return ("B", v, f"×{v:g}: especie ya capturada".replace(".", ",")) if capturado else ("B", 1, "Especie no capturada antes")
    if nombre == "Turno Ball":
        return ("turno", None, "Sube cada turno, hasta ×4")
    if nombre == "Ocaso Ball":
        v = 3 if gen == 7 else 3.5
        return ("B", v, f"×{v:g} de noche o en cueva".replace(".", ",")) if noche_cueva else ("B", 1, "Solo sirve de noche o en cuevas")
    if nombre == "Veloz Ball":
        return ("veloz", 4 if gen == 4 else 5, "Solo el primer lanzamiento")
    if nombre == "Ente Ball":
        return ("B", 5, "×5 contra ultraentes") if esp.nombre in ULTRAENTES else ("B", 410 / 4096, "×0,1: no es ultraente")
    if nombre in ("Lujo Ball", "Honor Ball", "Sana Ball", "Amigo Ball"):
        return sin_efecto
    if nombre == "Rapid Ball":
        if gen == 2:
            return ("C", 4, "×4 (error: solo Grimer, Tangela, Magnemite)") if esp.nombre in ("grimer", "tangela", "magnemite") else ("C", 1, "Error del juego: no funciona")
        return ("B", 4, "×4: velocidad base ≥ 100") if esp.velocidad >= 100 else ("B", 1, "Velocidad base menor que 100")
    if nombre == "Nivel Ball":
        v = nivel_bono(nivel_propio, nivel, gen)
        modo = "C" if gen == 2 else "B"
        return (modo, v, f"×{v} por tu nivel" if v > 1 else ("×1: falta el nivel de tu Pokémon" if nivel_propio is None else "Tu nivel no supera el suyo"))
    if nombre == "Cebo Ball":
        v = 5 if gen == 7 else 3
        modo = "C" if gen == 2 else "B"
        return (modo, v, f"×{v} pescando") if pescando else (modo, 1, "Solo sirve pescando")
    if nombre == "Peso Ball":
        b = peso_bono(esp.peso_kg, gen)
        return ("suma", b, f"{b:+d} a la tasa por el peso")
    if nombre == "Amor Ball":
        modo = "C" if gen == 2 else "B"
        cond = "misma especie y mismo sexo (error del juego)" if gen == 2 else "misma especie y sexo opuesto"
        return (modo, 8, f"×8: {cond}") if amor else (modo, 1, f"Solo sirve con {cond}")
    if nombre == "Luna Ball":
        if gen == 2:
            return ("C", 1, "Error del juego: no funciona")
        return ("B", 4, "×4: evoluciona con Piedra Lunar") if esp.nombre in PIEDRA_LUNAR else ("B", 1, "No evoluciona con Piedra Lunar")
    raise ValueError(nombre)


def serie_probs(esp, M, H, gen, nombre, modo, valor, estado):
    """Probabilidad de cada lanzamiento si solo se usa esa bola, desde el turno 1."""
    def p_con(C, B):
        if gen == 7 and esp.nombre in ULTRAENTES and nombre != "Ente Ball":
            B = B * 410 / 4096
        if gen == 1:
            return p_gen1(C, M, H, nombre, estado)
        if gen == 2:
            return p_gen2(min(255, max(1, int(C * B))), M, H, estado)
        return p_moderna(C, M, H, B, estado, gen)
    C = esp.tasa
    if modo == "master":
        return lambda t: 1.0
    if modo == "suma":
        C2 = max(1, min(255, C + valor))
        return lambda t: p_con(C2, 1)
    if modo == "C":   # generación II: la bola cambia la tasa directamente
        C2 = max(1, min(255, int(C * valor)))
        return lambda t: p_con(C2, 1)
    if modo == "B":
        p = p_con(C, valor)
        return lambda t: p
    if modo == "turno":
        return lambda t: p_con(C, min(4, (t - 1 + 10) / 10) if gen <= 4 else min(4, 1 + (t - 1) * 1229 / 4096))
    if modo == "veloz":
        p1, pn = p_con(C, valor), p_con(C, 1)
        return lambda t: p1 if t == 1 else pn
    raise ValueError(modo)


def lanzamientos(f, max_t=5000):
    """Lanzamientos esperados y necesarios para 95 % con probabilidades f(t) por turno."""
    sobrevive, esperado, n95 = 1.0, 0.0, None
    for t in range(1, max_t + 1):
        esperado += sobrevive
        sobrevive *= (1 - f(t))
        if n95 is None and sobrevive <= 0.05:
            n95 = t
        if sobrevive < 1e-12:
            break
    return esperado, n95


ESFUERZO_VIDA = {"Verde": 0, "Amarilla": 1, "Roja": 2}
ESFUERZO_ESTADO = {"none": 0, "leve": 1, "fuerte": 2}


def analizar(df, nombre, titulo, nivel, ubicacion, capturado, inventario=None,
             nivel_propio=None, amor=False, tasa_predicha=None, meta=3, especie=None):
    """Calcula la matriz completa, la recomendación por escenario y la ficha de cada bola.
    Para una especie nueva (modo 2) se pasa `especie` (con la tasa predicha) y df puede ser None."""
    esp = especie if especie is not None else cargar_especie(df, nombre, tasa_predicha)
    if especie is None and tasa_predicha is None:
        esp.tasa = tasa_del_titulo(esp.nombre, titulo, esp.tasa)
    validar(esp, nivel, titulo, ubicacion, nivel_propio)
    reglas = TITULOS[titulo]
    gen = reglas["gen"]
    bolas_titulo = reglas["bolas"]
    inventario = [b for b in (inventario or bolas_titulo) if b in bolas_titulo]
    if not inventario:
        raise ValueError("Selecciona al menos una Poké Ball de este juego")
    M = ps_maximos(esp.ps_base, nivel, gen)
    efectos = {b: efecto(b, esp, nivel, gen, ubicacion, capturado, nivel_propio, amor) for b in bolas_titulo}

    matriz = {}            # matriz[bola][(color, estado)] = {...}
    for b, (modo, valor, _) in efectos.items():
        matriz[b] = {}
        for color, H in ps_por_color(M, gen).items():
            for estado in ESTADOS:
                efectivo = "Sin estado" if (estado == "Gravemente envenenado" and reglas.get("toxico_sin_bono")) else estado
                f = serie_probs(esp, M, H, gen, b, modo, valor, efectivo)
                e, n95 = lanzamientos(f)
                matriz[b][(color, estado)] = {"esperadas": e, "N": math.ceil(round(e, 6)), "N95": n95, "p1": f(1)}

    escenarios = [(c, e) for c in ESFUERZO_VIDA for e in ESTADOS]
    recomendacion = {}
    for esc in escenarios:
        cand = {b: matriz[b][esc] for b in inventario}
        # empate (diferencia menor a 0,05 bolas): se prefiere la bola más común del título,
        # y la Veloz Ball va al final porque solo sirve en el primer turno
        minimo = min(c["esperadas"] for c in cand.values())
        emp = [b for b in cand if cand[b]["esperadas"] <= minimo + 0.05]
        mejor = min(emp, key=lambda b: (b == "Veloz Ball", bolas_titulo.index(b)))
        reco = {"bola": mejor, "empatadas": emp, "esperadas": cand[mejor]["esperadas"], "N95": cand[mejor]["N95"]}
        if "Veloz Ball" in cand and mejor != "Veloz Ball":
            combo = 1 + (1 - cand["Veloz Ball"]["p1"]) * cand[mejor]["esperadas"]
            if combo < cand[mejor]["esperadas"] - 0.05:
                reco["combinacion"] = (f"Veloz Ball en el turno 1 y luego {mejor}", combo)
        recomendacion[esc] = reco

    def esfuerzo(esc):
        c, e = esc
        return (ESFUERZO_VIDA[c] + ESFUERZO_ESTADO[GRUPO_ESTADO[e]], ESFUERZO_ESTADO[GRUPO_ESTADO[e]])

    fichas = {}
    for b in bolas_titulo:
        celdas = matriz[b]
        mejor_esc = min(escenarios, key=lambda x: (celdas[x]["esperadas"], esfuerzo(x)))
        faciles = sorted([x for x in escenarios if celdas[x]["esperadas"] <= meta], key=esfuerzo)
        fichas[b] = {
            "efecto": efectos[b][2],
            "en_inventario": b in inventario,
            "peor": celdas[("Verde", "Sin estado")],
            "mejor_escenario": mejor_esc,
            "mejor": celdas[mejor_esc],
            "condicion_minima": faciles[0] if faciles else None,
        }
    return {"especie": esp, "M": M, "titulo": titulo, "gen": gen, "efectos": efectos,
            "inventario": inventario, "matriz": matriz, "recomendacion": recomendacion,
            "fichas": fichas, "meta": meta}
