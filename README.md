# App web · Cobertura del suelo con IA (EuroSAT)

Proyecto integrador · Tema 5 · TecNM. Aplicación web que usa los modelos exportados por el notebook
`PI_Tema5_EuroSAT` para clasificar imágenes satelitales Sentinel-2 en 10 coberturas del suelo.

| Modelo | Entrada | Dónde se usa |
|---|---|---|
| **RGB** (`modelo.tflite`, `modelo_q.tflite`, `config.json`) | foto JPG/PNG, 3 canales | app web **y** app móvil |
| **Multiespectral + NDVI** (`modelo_ms.tflite`, `modelo_ms_q.tflite`, `config_ms.json`) | GeoTIFF de 13 bandas (EuroSAT_MS): usa B4, B5, B6, B7, B8 y NDVI | **solo** Colab y app web |

## Qué hace

- **Clasificar:** arrastra una imagen o elige un ejemplo. Muestra la clase, la confianza contra el umbral
  ("no concluyente" si queda por debajo) y la probabilidad de las 10 clases. Con un `.tif` de 13 bandas
  clasifica con **los dos modelos a la vez** (RGB en color verdadero y multiespectral), muestra el mapa de
  **NDVI** y dice si coinciden. Botón para comparar el modelo normal contra el cuantizado (tamaño y tiempo).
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

1. En Colab (Entorno de ejecución → Cambiar tipo → **GPU T4**) ejecuta, en este orden:
   - secciones 1 a 5 del notebook (CNN base, exportación y sesgos);
   - **sección 5b**, `notebook/seccion5b_cnn_mejorada.py`: entrena la CNN mejorada, la compara con la base y
     exporta la mejor como `modelo.tflite` (la base queda como `modelo_base.tflite`);
   - **sección 6**, `notebook/seccion6_multiespectral.py`: modelo multiespectral con la misma arquitectura
     que ganó en la 5b.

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
notebook/           celdas de Colab: 5b (CNN mejorada) y 6 (multiespectral)
pruebas.py          pruebas de la API
Dockerfile          imagen del contenedor
render.yaml         despliegue en Render
```

## Pruebas

```bash
.venv/bin/python pruebas.py
```
