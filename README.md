# Calculadora de captura Pokémon (generaciones I a VII)

Proyecto final CRISP-DM · Argenis Omaña Molina · UPB, diciembre de 2026.

La app responde: **¿cuántas Poké Balls de cada tipo necesito para atrapar a este Pokémon, según el juego, el lugar,
el nivel, la vida y el estado, y cuál de las bolas que tengo me conviene?**

- **Modo 1 – Pokémon de los juegos:** usa la tasa de captura oficial y muestra al lado la que estima el modelo.
- **Modo 2 – Especie nueva:** prepara sus datos como en el numeral 3 y usa la tasa que predice el modelo
  (Random Forest sobre ln(tasa), con regla de seguridad para legendarios).

## Estructura

| Ruta | Qué es |
|---|---|
| `app.py` | Aplicación de Streamlit (numeral 5.4) |
| `motor_captura.py` | Motor de reglas: fórmulas de captura de las generaciones I a VII y bolas de cada título |
| `features.py` | Preparación de una especie nueva y predicción con el modelo |
| `modelo/modelo_final.joblib` | Modelo final (numeral 4), reentrenado con el 100 % de los datos |
| `data/all_pokemon_data.csv` | Dataset original (Kaggle, sarahtaha/1025-pokemon) |
| `data/dataset_preparado.csv` | Dataset preparado (numeral 3) |
| `datos_nuevos/` | Especies nuevas, datos preparados, predicciones y figura (numerales 5.1 a 5.3) |
| `scripts/preparacion_datos.py` | Numeral 3 |
| `scripts/modelamiento.py` | Numeral 4 (lee la partición 70/30 que fija el numeral 3 en `out/particion.csv`) |
| `scripts/comparacion_sin_log.py` | Tabla del informe: mismo modelo con tasa directa frente a ln(tasa) |
| `scripts/datos_futuros.py` | Numerales 5.1 a 5.3 |
| `scripts/gen_ejemplo.py` | Datos del ejemplo del Anexo B |
| `Proyecto_Final.ipynb` | El mismo código de los scripts, paso a paso y con sus resultados (numerales 3 a 5) |

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Para reproducir los numerales desde cero (desde esta carpeta; los resultados quedan en `out/`):

```bash
python scripts/preparacion_datos.py data/all_pokemon_data.csv   # numeral 3
python scripts/modelamiento.py                                  # numeral 4 (≈ 6 min con 2 núcleos)
python scripts/comparacion_sin_log.py                           # tabla de 4.3.2
python scripts/datos_futuros.py                                 # numerales 5.1 a 5.3
```

O abre `Proyecto_Final.ipynb`, que tiene el mismo código dividido por pasos y con sus resultados. El modelo que genera `modelamiento.py` queda en `out/modelo_final.joblib`; para que la app use uno nuevo, cópialo a `modelo/`.

## Publicar en Streamlit Community Cloud

1. Crea un repositorio público en GitHub (por ejemplo `calculadora-captura-pokemon`) y sube **todo el contenido de
   esta carpeta** (con `app.py` y `requirements.txt` en la raíz).
2. Entra a <https://share.streamlit.io> con tu cuenta de GitHub y pulsa **Create app → Deploy a public app from GitHub**.
3. Repositorio: el que creaste · Rama: `main` · Archivo principal: `app.py`.
4. En **Advanced settings**, elige **Python 3.13** (la versión con la que se entrenó el modelo).
5. Pulsa **Deploy**. En 2 a 4 minutos la app queda en una dirección del tipo `https://<nombre>.streamlit.app`.
   Esa es la URL que va en el numeral 5.4 del informe.

Si el despliegue falla por versiones, revisa el registro en "Manage app": las versiones fijadas en
`requirements.txt` son las del entorno donde se entrenó el modelo; el archivo `.joblib` necesita la misma versión
de scikit-learn.
