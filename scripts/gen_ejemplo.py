"""Genera los datos del ejemplo del Anexo B y de la presentación con el motor de captura."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motor_captura import ESTADOS, analizar

df = pd.read_csv(sys.argv[1])
TIT = "Sol, Luna, Ultrasol y Ultraluna"
COLORES = ["Verde", "Amarilla", "Roja"]


def resumen(r):
    fichas = []
    for b, f in r["fichas"].items():
        cm = f["condicion_minima"]
        fichas.append({
            "bola": b, "efecto": f["efecto"],
            "verde_sin_estado": round(f["peor"]["esperadas"], 1),
            "mejor_escenario": f"{f['mejor_escenario'][0]}, {f['mejor_escenario'][1].lower()}",
            "mejor": round(f["mejor"]["esperadas"], 1),
            "condicion_minima": f"{cm[0]}, {cm[1].lower()}" if cm else "No llega a 3 en ningún escenario",
        })
    reco = {f"{c}|{e}": {"bola": v["bola"], "esperadas": round(v["esperadas"], 2), "N95": v["N95"],
                         "empatadas": v["empatadas"], "combo": v.get("combinacion")}
            for (c, e), v in r["recomendacion"].items()}
    verde = {b: [r["matriz"][b][("Verde", e)]["N"] for e in ESTADOS] for b in r["matriz"]}
    matriz = {c: {b: [r["matriz"][b][(c, e)]["N"] for e in ESTADOS] for b in r["matriz"]} for c in COLORES}
    return {"especie": r["especie"].nombre, "tasa": r["especie"].tasa, "M": r["M"], "titulo": r["titulo"],
            "inventario": r["inventario"], "fichas": fichas, "recomendacion": reco, "matriz": matriz}


salida = {
    "completo": resumen(analizar(df, "gyarados", TIT, 30, "Pescando", False, nivel_propio=50)),
    "basico": resumen(analizar(df, "gyarados", TIT, 30, "Pescando", False, nivel_propio=50,
                               inventario=["Poké Ball", "Super Ball", "Ultra Ball"])),
    "dratini_hgss": resumen(analizar(df, "dratini", "HeartGold y SoulSilver", 15, "Pescando", False, nivel_propio=40)),
    "mewtwo_rby": resumen(analizar(df, "mewtwo", "Rojo, Azul y Amarillo", 70, "Cueva", False)),
    "nihilego": resumen(analizar(df, "nihilego", TIT, 55, "Hierba o camino de día", False)),
}
json.dump(salida, open(Path("out") / "ejemplo.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
for k, v in salida.items():
    print("==", k, v["especie"], v["tasa"], v["M"], len(v["inventario"]))
    for f in v["fichas"]:
        print(f"  {f['bola']:12s} {f['efecto'][:40]:40s} {f['verde_sin_estado']:>6} | {f['mejor_escenario']:24s} {f['mejor']:>5} | {f['condicion_minima']}")
    for esc, rec in v["recomendacion"].items():
        print("   ", esc, rec["bola"], rec["esperadas"], rec["N95"], rec["combo"] or "")
