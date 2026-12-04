# App web · Cobertura del suelo con IA (EuroSAT)

Proyecto integrador · Tema 5 · TecNM. Aplicación web que usa los modelos exportados por el notebook
`PI_Tema5_EuroSAT` para clasificar imágenes satelitales Sentinel-2 en 10 coberturas del suelo.

| Modelo | Entrada | Dónde se usa |
|---|---|---|
| **RGB** (`modelo.tflite`, `modelo_q.tflite`, `config.json`) | foto JPG/PNG, 3 canales | app web **y** app móvil |
| **Multiespectral + NDVI** (`modelo_ms.tflite`, `modelo_ms_q.tflite`, `config_ms.json`) | GeoTIFF de 13 bandas (EuroSAT_MS): usa B4, B5, B6, B7, B8 y NDVI | **solo** Colab y app web |

## Qué hace

- **Diagnóstico:** arrastra una imagen o elige un ejemplo. Muestra la clase, la confianza contra el umbral
  ("no concluyente" si queda por debajo) y la probabilidad de las 10 clases. Con un `.tif` de 13 bandas
  clasifica con **los dos modelos a la vez** (RGB en color verdadero y multiespectral), muestra el mapa de
  **NDVI** y dice si coinciden. Botón para comparar el modelo normal contra el cuantizado (tamaño y tiempo).
- **Historial:** junta los diagnósticos guardados desde la web y desde el teléfono (sincronización diferida).
  Filtra por parcela, dispositivo y fechas; muestra el resumen por clase y por parcela, se actualiza cada 10 s
  y exporta CSV. En Render el disco es temporal: el historial se borra cuando el servicio se reinicia.
- **Evaluar modelos:** sube muchos archivos o una carpeta de EuroSAT (`Forest_12.tif`, `River/River_3.jpg`).
  Como el nombre trae la clase real, calcula **exactitud, F1 macro, precisión/recall por clase, matriz de
  confusión** y la exactitud con umbral. Descarga los resultados en CSV.
- **Mapa por celdas:** divide una imagen grande en celdas, clasifica cada una y pinta un mapa de cobertura
  con porcentajes por clase.
- **Sobre los modelos:** archivos cargados, métricas, arquitectura y limitaciones. API documentada en `/docs`.

> App móvil (Android, modelo RGB): <https://github.com/hernanheri/eurosat-cobertura-app>
>
> En línea (Render): <https://eurosat-cobertura-web.onrender.com>

## Cómo correrla con Docker (contenedor)

```bash
docker build -t eurosat-web .
docker run -p 8000:8000 eurosat-web
```

Abre <http://127.0.0.1:8000>. El contenedor lee el puerto de la variable `PORT` (Render la asigna sola).
Incluye los modelos `.tflite` y los ejemplos; usa unos 60 MB de RAM.

## Desplegar en Render

1. Entra a <https://render.com> con tu cuenta de GitHub.
2. **New + → Blueprint** y elige este repositorio. Render lee `render.yaml` (servicio web, Docker, plan free,
   chequeo de salud en `/api/info`).
3. Espera a que diga **Live** y abre la URL `https://….onrender.com`.

Cada `git push` vuelve a desplegar. En el plan gratis el servicio se duerme tras 15 min sin uso: la primera
visita tarda ~1 min en despertar (abrirla antes de la revisión).

## Cómo correrla sin Docker

```bash
cd PI_EuroSAT_Web
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Abre <http://127.0.0.1:8000>. Con `--host 0.0.0.0`, otros equipos de la misma red pueden entrar con la IP
de esta computadora.

## Poner los modelos de Colab

1. En Colab (Entorno de ejecución → Cambiar tipo → **GPU T4**) ejecuta, en este orden, las secciones del
   notebook y las celdas de `notebook/`:

   | Orden | Archivo | Qué hace |
   |---|---|---|
   | 1–2 | notebook base | datos, CNN base en Keras y PyTorch |
   | 2b | `seccion2b_componentes_tolerancia.py` | quita componentes (pooling, filtros, dropout, aumento), aciertos/errores con mapas de activación, criterios de aceptación y pruebas de tolerancia |
   | 3 | notebook base | entrenamiento y métricas |
   | 3b | `seccion3b_tiempos_cpu_gpu.py` | segundos por época CPU vs GPU en Keras y PyTorch |
   | 4–5 | notebook base | exportación y sesgos |
   | 5b | `seccion5b_cnn_mejorada.py` | CNN mejorada contra la base |
   | 5c | `seccion5c_transferencia.py` | MobileNetV2 (transferencia), tabla de 3 modelos y exportación del mejor |
   | 6 | `seccion6_multiespectral.py` | modelo multiespectral + NDVI |
   | 7 | `seccion7_sesgos_gradcam.py` | imágenes de campo, mitigación por color, Grad-CAM, tarjeta del modelo y `entrega_colab.zip` |

   Pega cada archivo en celdas nuevas al final del notebook; las líneas `# %%` marcan dónde empieza cada
   celda y `# %% [markdown]` las celdas de texto.
2. La última celda crea `modelos.zip`. Descárgalo y descomprímelo dentro de la carpeta `modelos/` de esta app.
   Debe quedar así:
   ```
   modelos/config.json        modelos/modelo.tflite      modelos/modelo_q.tflite    modelos/modelo_base.tflite
   modelos/config_ms.json     modelos/modelo_ms.tflite   modelos/modelo_ms_q.tflite
   ```
3. En la pestaña **Sobre los modelos**, pulsa **Volver a leer la carpeta modelos/** (o reinicia el servidor).

Si falta el multiespectral, la app funciona solo con el RGB y avisa arriba qué falta.

> Los modelos que vienen ahora en `modelos/` son **de prueba**: se entrenaron fuera de Colab
> (el multiespectral con solo 80 imágenes por clase) para comprobar que todo funciona. Su nombre termina en
> "PRUEBA LOCAL". Reemplázalos con los tuyos antes de entregar.

## API

Rutas que piden los lineamientos (documentadas en `/docs`):

| Ruta | Qué hace |
|---|---|
| `GET /salud` | Estado del servicio, versión, modelos cargados y diagnósticos guardados |
| `POST /predecir` | `archivo` (+ `umbral`, `perfil`, `parcela`, `guardar`) → diagnóstico, confianza, "No concluyente" bajo el umbral, tiempos |
| `POST /resultados` | Uno o varios diagnósticos en JSON (el teléfono los manda al recuperar red); no duplica por `id` |
| `GET /resultados` | Historial con filtros `parcela`, `dispositivo`, `desde`, `hasta`, `limite` y resumen por clase |

Rutas internas de la página:

| Ruta | Qué hace |
|---|---|
| `GET /api/info` | Modelos cargados de los dos perfiles (`rgb`, `ms`) |
| `POST /api/clasificar` | `archivo` (+ `umbral`, `recortar`) → resultado de cada perfil que aplique |
| `POST /api/comparar` | `archivo`, `perfil` → modelo normal contra cuantizado |
| `POST /api/lote` | `archivos[]`, `perfil`, `modelo` → resultados y evaluación si los nombres traen la clase |
| `POST /api/mosaico` | `archivo`, `tam_celda`, `perfil` → mapa de clases por celda |
| `POST /api/recargar` | Vuelve a leer `modelos/` |

Ejemplo: `curl -F archivo=@Forest_1.tif http://127.0.0.1:8000/api/clasificar`

## Preprocesamiento (igual que en el entrenamiento)

- **RGB:** recorte cuadrado central → 64×64 bilineal → píxeles 0–255. La capa `Rescaling(1/255)` está dentro
  del modelo.
- **Multiespectral:** bandas B4, B5, B6, B7, B8 tal cual (reflectancia × 10 000) + NDVI = (B8 − B4)/(B8 + B4).
  La capa `Normalization` (media y varianza del entrenamiento) está dentro del modelo.

## Estructura

```
app.py              API FastAPI + servidor de la página
static/             interfaz (HTML, CSS, JS sin CDNs)
modelos/            config.json, config_ms.json y los .tflite
ejemplos/           imágenes de EuroSAT para probar (.jpg RGB y .tif de 13 bandas)
historial.py        historial SQLite (datos/historial.db)
notebook/           celdas de Colab 2b, 3b, 5b, 5c, 6 y 7
src/                módulos reutilizables (datos, modelo, entrenar, evaluar)
campo/              imágenes de campo (EOX Sentinel-2 cloudless) con etiquetas.csv
mediciones/         CSV de tiempos y métricas que genera Colab
pruebas.py          pruebas de la API
Dockerfile          imagen del contenedor
render.yaml         despliegue en Render
```

## Pruebas

```bash
.venv/bin/python pruebas.py
```

## Declaración de uso de IA

| Herramienta | Modelo | Dónde se usó | Para qué | % aprox. |
|---|---|---|---|---|
| Claude Code (Anthropic) | Claude Opus | `app.py`, `historial.py`, `static/`, `Dockerfile`, `render.yaml`, `pruebas.py` | generar y depurar código de la app web, API y despliegue | _por definir_ |
| Claude Code (Anthropic) | Claude Opus | `notebook/` (2b, 3b, 5b, 5c, 6, 7), `src/` | celdas de experimentos, mediciones, transferencia, Grad-CAM | _por definir_ |
| Claude Code (Anthropic) | Claude Opus | `campo/` | recorte de teselas y propuesta de etiquetas (verificadas por el equipo) | _por definir_ |

Evidencia: historial de commits de este repositorio. Todo el código fue revisado, ejecutado y probado por el
equipo; las decisiones de diseño, la interpretación de resultados y la Parte A son propias.
