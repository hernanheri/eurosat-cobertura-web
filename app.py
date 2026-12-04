# -*- coding: utf-8 -*-
"""Aplicación web del Proyecto integrador · Tema 5 (EuroSAT).

Sirve la página web (carpeta static/) y una API que clasifica imágenes satelitales con los modelos
TensorFlow Lite exportados desde el notebook:

  * Perfil RGB  (sección 4):  modelos/config.json     + modelo.tflite / modelo_q.tflite
                              → es el mismo que va en la app móvil.
  * Perfil multiespectral (sección 6): modelos/config_ms.json + modelo_ms.tflite (+ modelo_ms_q.tflite)
                              → bandas B4, B5, B6, B7, B8 y NDVI de Sentinel-2. Solo se evalúa en Colab
                                y en esta app web (el mapa satelital del teléfono solo trae RGB).

Rutas que piden los lineamientos (Fase 5): POST /predecir, POST /resultados, GET /resultados, GET /salud.
Las rutas /api/... sirven a las pestañas extra de la página (evaluar lotes, mapa por celdas, comparar).

Ejecutar:  uvicorn app:app --reload        →  http://127.0.0.1:8000
"""
import base64
import io
import json
import os
import pathlib
import re
import threading
import time

import numpy as np
import tifffile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

import historial

try:                                    # intérprete ligero (sin instalar TensorFlow completo)
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                     # si ya está TensorFlow instalado, también sirve
    from tensorflow.lite import Interpreter  # type: ignore

RAIZ = pathlib.Path(__file__).resolve().parent
CARPETA_MODELOS = pathlib.Path(os.environ.get("CARPETA_MODELOS", RAIZ / "modelos"))
CARPETA_EJEMPLOS = RAIZ / "ejemplos"
MAX_BYTES = 40 * 1024 * 1024            # 40 MB por archivo
MAX_CELDAS = 4096                       # límite del mosaico (p. ej. 64 × 64 celdas)
MAX_LOTE = 500

# Orden de las 13 bandas en los .tif de EuroSAT_MS (Sentinel-2)
BANDAS_S2 = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
# Para mostrar un .tif en color verdadero (B4, B3, B2). Reflectancia × 10 000; 3000 ≈ blanco.
ESCALA_COLOR = 3000.0

# Color fijo por clase (mismo orden alfabético que CLASES en el notebook)
COLORES = {
    "AnnualCrop": "#E3A72F", "Forest": "#1F6B3A", "HerbaceousVegetation": "#8CC152",
    "Highway": "#7F8C8D", "Industrial": "#8E5EA2", "Pasture": "#C9D86B",
    "PermanentCrop": "#B5651D", "Residential": "#D64545", "River": "#3A8DDE", "SeaLake": "#1B3F73",
}
NOMBRE_PERFIL = {"rgb": "RGB (3 bandas)", "ms": "Multiespectral + NDVI"}


# ====================================================================== modelos

class Modelo:
    """Un archivo .tflite con su intérprete. El intérprete no admite hilos simultáneos: se usa un candado."""

    def __init__(self, ruta: pathlib.Path, tam: int, canales: int):
        self.nombre = ruta.name
        self.kb = round(ruta.stat().st_size / 1024, 1)
        self.it = Interpreter(model_path=str(ruta))
        self.it.allocate_tensors()
        self.ent = self.it.get_input_details()[0]
        self.sal = self.it.get_output_details()[0]
        self.candado = threading.Lock()
        forma = [int(v) for v in self.ent["shape"]]
        if forma[1:] != [tam, tam, canales]:
            raise ValueError(f"{self.nombre} espera una entrada {forma[1:]}, pero la configuración dice "
                             f"{[tam, tam, canales]}")
        self.lote_actual = forma[0]

    def predecir(self, x: np.ndarray) -> np.ndarray:
        """x: (n, alto, ancho, canales) ya preprocesado → (n, n_clases) probabilidades."""
        escala, cero = self.ent.get("quantization", (0.0, 0))
        if self.ent["dtype"] != np.float32 and escala:          # modelo con entrada entera
            x = np.round(x / escala + cero)
        x = x.astype(self.ent["dtype"])
        with self.candado:
            if len(x) != self.lote_actual:
                self.it.resize_tensor_input(self.ent["index"], [len(x)] + list(self.ent["shape"][1:]))
                self.it.allocate_tensors()
                self.lote_actual = len(x)
            self.it.set_tensor(self.ent["index"], x)
            self.it.invoke()
            y = self.it.get_tensor(self.sal["index"]).astype(np.float32)
        escala, cero = self.sal.get("quantization", (0.0, 0))
        if self.sal["dtype"] != np.float32 and escala:
            y = (y - cero) * escala
        # Si el modelo devolviera logits (sin softmax, como en PyTorch), convertirlos a probabilidades
        if (y < 0).any() or not np.allclose(y.sum(1), 1, atol=1e-2):
            y = np.exp(y - y.max(1, keepdims=True)); y /= y.sum(1, keepdims=True)
        return y


class Perfil:
    """Un tipo de entrada (RGB o multiespectral) con su config.json y sus modelos .tflite."""

    def __init__(self, clave: str, archivo_config: str):
        self.clave, self.archivo_config = clave, archivo_config
        self.config, self.modelos, self.error = {}, {}, None

    def cargar(self):
        self.config, self.modelos, self.error = {}, {}, None
        ruta = CARPETA_MODELOS / self.archivo_config
        if not ruta.exists():
            self.error = f"No se encontró modelos/{self.archivo_config}"
            return
        try:
            cfg = json.loads(ruta.read_text(encoding="utf-8"))
            cfg.setdefault("tam_imagen", 64); cfg.setdefault("umbral", 0.7)
            cfg.setdefault("clases_es", cfg["clases"])
            if self.clave == "rgb":
                cfg.setdefault("media", 0.0); cfg.setdefault("desviacion", 1.0)
                canales = 3
            else:
                cfg.setdefault("indices_bandas", [3, 4, 5, 6, 7])          # B4, B5, B6, B7, B8
                cfg.setdefault("bandas", [BANDAS_S2[i] for i in cfg["indices_bandas"]])
                cfg.setdefault("ndvi", {"nir": 7, "rojo": 3})               # NDVI = (B8 − B4) / (B8 + B4)
                cfg.setdefault("media", 0.0); cfg.setdefault("desviacion", 1.0)
                canales = len(cfg["indices_bandas"]) + (1 if cfg["ndvi"] else 0)
            cfg["canales"] = canales
            nombres = [cfg["modelo"]] + [m for m in cfg.get("modelos_comparar", []) if m != cfg["modelo"]]
            for n in nombres:
                if (CARPETA_MODELOS / n).exists():
                    self.modelos[n] = Modelo(CARPETA_MODELOS / n, cfg["tam_imagen"], canales)
            if cfg["modelo"] not in self.modelos:
                self.error = f"Falta el archivo del modelo: modelos/{cfg['modelo']}"
            self.config = cfg
        except Exception as e:                                    # config mal escrita, modelo incompatible…
            self.error = f"modelos/{self.archivo_config}: {e}"

    @property
    def listo(self):
        return self.error is None and bool(self.modelos)

    def modelo(self, nombre: str | None = None) -> Modelo:
        if not self.listo:
            raise HTTPException(503, f"Modelo {NOMBRE_PERFIL[self.clave]} no disponible. {self.error}")
        nombre = nombre or self.config["modelo"]
        if nombre not in self.modelos:
            raise HTTPException(404, f"Modelo desconocido: {nombre}")
        return self.modelos[nombre]

    def umbral(self, u: float | None) -> float:
        u = self.config["umbral"] if u is None else float(u)
        if not 0 <= u <= 1:
            raise HTTPException(400, "El umbral debe estar entre 0 y 1.")
        return u

    def info(self) -> dict:
        cfg = self.config
        return {
            "clave": self.clave, "titulo": NOMBRE_PERFIL[self.clave], "listo": self.listo, "error": self.error,
            "nombre": cfg.get("nombre"), "tam_imagen": cfg.get("tam_imagen"), "umbral": cfg.get("umbral"),
            "bandas": cfg.get("bandas", ["R", "G", "B"] if self.clave == "rgb" else None),
            "ndvi": bool(cfg.get("ndvi")) if self.clave == "ms" else False,
            "modelo_principal": cfg.get("modelo"),
            "modelos": [{"nombre": m.nombre, "kb": m.kb, "entrada": str(np.dtype(m.ent["dtype"]))}
                        for m in self.modelos.values()],
            "clases": [{"clase": c, "clase_es": e, "color": COLORES.get(c, "#666")}
                       for c, e in zip(cfg.get("clases", []), cfg.get("clases_es", []))],
            "metricas": cfg.get("metricas"),
        }


PERFILES = {"rgb": Perfil("rgb", "config.json"), "ms": Perfil("ms", "config_ms.json")}


def cargar_todo():
    for p in PERFILES.values():
        p.cargar()


cargar_todo()


def perfil(clave: str) -> Perfil:
    if clave not in PERFILES:
        raise HTTPException(400, "El perfil debe ser 'rgb' o 'ms'.")
    return PERFILES[clave]


# ====================================================================== lectura de imágenes

class Muestra:
    """Una imagen subida. `rgb` siempre existe (para el modelo RGB y para mostrarla);
    `bandas` solo si es un GeoTIFF multiespectral (alto × ancho × 13, reflectancia × 10 000)."""

    def __init__(self, rgb: Image.Image, bandas: np.ndarray | None = None):
        self.rgb, self.bandas = rgb, bandas

    @property
    def tam(self):
        return list(self.rgb.size)

    def recortada(self, x0, y0, lado_x, lado_y=None) -> "Muestra":
        lado_y = lado_y or lado_x
        rgb = self.rgb.crop((x0, y0, x0 + lado_x, y0 + lado_y))
        b = None if self.bandas is None else self.bandas[y0:y0 + lado_y, x0:x0 + lado_x]
        return Muestra(rgb, b)

    def cuadrada(self) -> "Muestra":
        """Cuadrado central, para no deformar la imagen al pasarla a 64 × 64."""
        w, h = self.rgb.size
        if w == h:
            return self
        l = min(w, h)
        return self.recortada((w - l) // 2, (h - l) // 2, l)


def color_verdadero(bandas: np.ndarray) -> Image.Image:
    rgb = bandas[..., [3, 2, 1]].astype(np.float32) / ESCALA_COLOR * 255
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def leer_muestra(datos: bytes, nombre: str = "") -> Muestra:
    if len(datos) > MAX_BYTES:
        raise HTTPException(413, "El archivo pesa más de 40 MB.")
    if nombre.lower().endswith((".tif", ".tiff")) or datos[:4] in (b"II*\x00", b"MM\x00*"):
        try:
            a = tifffile.imread(io.BytesIO(datos))
        except Exception:
            a = None
        if a is not None and a.ndim == 3:
            if a.shape[0] == len(BANDAS_S2) and a.shape[-1] != len(BANDAS_S2):
                a = np.moveaxis(a, 0, -1)                       # (bandas, alto, ancho) → (alto, ancho, bandas)
            if a.shape[-1] == len(BANDAS_S2):
                a = a.astype(np.float32)
                return Muestra(color_verdadero(a), a)
    try:
        img = Image.open(io.BytesIO(datos))
        img = ImageOps.exif_transpose(img)                     # fotos de celular giradas
        return Muestra(img.convert("RGB"))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "No se pudo leer el archivo. Usa JPG, PNG o WEBP (RGB), "
                                 "o un GeoTIFF de 13 bandas de Sentinel-2 (EuroSAT_MS).")


def a_png(img: Image.Image, lado_max=512) -> str:
    img = img.copy(); img.thumbnail((lado_max, lado_max))
    b = io.BytesIO(); img.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def ndvi_de(bandas: np.ndarray, nir=7, rojo=3) -> np.ndarray:
    n, r = bandas[..., nir], bandas[..., rojo]
    return (n - r) / (n + r + 1e-6)


def ndvi_png(bandas: np.ndarray) -> str:
    """NDVI en una paleta café → amarillo → verde (−0.2 a 0.9)."""
    v = np.clip((ndvi_de(bandas) + 0.2) / 1.1, 0, 1)
    paradas = np.array([[140, 81, 10], [246, 232, 195], [199, 234, 229], [90, 174, 97], [27, 120, 55]], float)
    pos = v * (len(paradas) - 1); i = np.minimum(pos.astype(int), len(paradas) - 2); f = (pos - i)[..., None]
    rgb = paradas[i] * (1 - f) + paradas[i + 1] * f
    return a_png(Image.fromarray(rgb.astype(np.uint8)).resize((256, 256), Image.NEAREST))


def preparar(p: Perfil, muestras: list[Muestra]) -> np.ndarray:
    """Convierte las muestras en el tensor que espera el modelo, igual que en el entrenamiento."""
    cfg, t = p.config, p.config["tam_imagen"]
    if p.clave == "rgb":
        # Píxeles 0–255 tal cual; la capa Rescaling del modelo divide entre 255.
        x = np.stack([np.asarray(m.rgb.resize((t, t), Image.BILINEAR), dtype=np.float32) for m in muestras])
    else:
        capas = []
        for m in muestras:
            if m.bandas is None:
                raise HTTPException(400, "El modelo multiespectral necesita un GeoTIFF de 13 bandas "
                                         "(como los de EuroSAT_MS). Una foto JPG/PNG solo tiene RGB.")
            b = m.bandas
            if b.shape[:2] != (t, t):
                b = np.stack([np.asarray(Image.fromarray(b[..., k]).resize((t, t), Image.BILINEAR))
                              for k in range(b.shape[-1])], -1)
            canales = [b[..., i] for i in cfg["indices_bandas"]]
            if cfg["ndvi"]:
                canales.append(ndvi_de(b, cfg["ndvi"]["nir"], cfg["ndvi"]["rojo"]))
            capas.append(np.stack(canales, -1))
        x = np.stack(capas).astype(np.float32)
    media, desv = np.asarray(cfg["media"], np.float32), np.asarray(cfg["desviacion"], np.float32)
    return (x - media) / desv


def resultado(p: Perfil, prob: np.ndarray, umbral: float, completo=True) -> dict:
    cfg = p.config
    k = int(prob.argmax())
    r = {"clase": cfg["clases"][k], "clase_es": cfg["clases_es"][k], "color": COLORES.get(cfg["clases"][k], "#666"),
         "confianza": round(float(prob[k]), 4), "concluyente": bool(prob[k] >= umbral)}
    if completo:
        r["probabilidades"] = [{"clase": cfg["clases"][i], "clase_es": cfg["clases_es"][i],
                                "color": COLORES.get(cfg["clases"][i], "#666"), "p": round(float(prob[i]), 4)}
                               for i in np.argsort(prob)[::-1]]
    return r


def etiqueta_de_nombre(p: Perfil, nombre: str) -> int | None:
    """EuroSAT nombra sus archivos 'Clase_123.jpg' o los guarda en carpetas por clase: se usa para evaluar."""
    partes = re.split(r"[\\/_\-\s.]+", nombre.lower())
    for i, c in enumerate(p.config["clases"]):
        if c.lower() in partes:
            return i
    return None


# ====================================================================== API

app = FastAPI(title="EuroSAT · cobertura del suelo", version="2.0",
              description="Proyecto integrador · Tema 5 · TecNM. Perfiles: rgb (app móvil) y ms (multiespectral).")


@app.get("/api/info")
def info():
    return {"perfiles": {k: p.info() for k, p in PERFILES.items()}}


@app.post("/api/clasificar")
async def clasificar(archivo: UploadFile = File(...), umbral: float | None = Form(None),
                     recortar: bool = Form(True), perfiles: str = Form("rgb,ms")):
    """Clasifica una imagen con todos los perfiles que apliquen.
    JPG/PNG → solo RGB. GeoTIFF de 13 bandas → RGB (color verdadero) y multiespectral, para compararlos."""
    m = leer_muestra(await archivo.read(), archivo.filename or "")
    tam_original = m.tam
    if recortar:
        m = m.cuadrada()
    salida = []
    for clave in [c.strip() for c in perfiles.split(",") if c.strip()]:
        p = perfil(clave)
        if not p.listo or (clave == "ms" and m.bandas is None):
            continue
        u = p.umbral(umbral)
        x = preparar(p, [m])
        t0 = time.perf_counter()
        prob = p.modelo().predecir(x)[0]
        salida.append({"perfil": clave, "titulo": NOMBRE_PERFIL[clave], "modelo": p.config["modelo"],
                       "umbral": u, "ms": round((time.perf_counter() - t0) * 1000, 2),
                       **resultado(p, prob, u)})
    if not salida:
        faltan = [f"{NOMBRE_PERFIL[k]}: {p.error}" for k, p in PERFILES.items() if not p.listo]
        raise HTTPException(503, "Ningún modelo pudo clasificar esta imagen. " + " · ".join(faltan))
    real = etiqueta_de_nombre(next(PERFILES[r["perfil"]] for r in salida), archivo.filename or "")
    return {
        "resultados": salida, "multiespectral": m.bandas is not None, "tam_original": tam_original,
        "vista": a_png(m.rgb) if m.bandas is not None else None,       # el navegador no muestra .tif
        "ndvi": ndvi_png(m.bandas) if m.bandas is not None else None,
        "ndvi_medio": round(float(ndvi_de(m.bandas).mean()), 3) if m.bandas is not None else None,
        "clase_real": PERFILES[salida[0]["perfil"]].config["clases"][real] if real is not None else None,
        "coinciden": len({r["clase"] for r in salida}) == 1 if len(salida) > 1 else None,
    }


@app.post("/api/comparar")
async def comparar(archivo: UploadFile = File(...), perfil_: str = Form("rgb", alias="perfil"),
                   umbral: float | None = Form(None)):
    """Misma imagen en todos los modelos del perfil (normal contra cuantizado): clase, tamaño y tiempo."""
    p = perfil(perfil_); p.modelo(); u = p.umbral(umbral)
    x = preparar(p, [leer_muestra(await archivo.read(), archivo.filename or "").cuadrada()])
    salida = []
    for m in p.modelos.values():
        m.predecir(x)                                   # calentamiento: no contar la primera vez
        t0 = time.perf_counter()
        for _ in range(20):
            prob = m.predecir(x)[0]
        salida.append({**resultado(p, prob, u), "modelo": m.nombre, "kb": m.kb,
                       "ms": round((time.perf_counter() - t0) * 1000 / 20, 3)})
    return {"resultados": salida, "coinciden": len({r["clase"] for r in salida}) == 1, "umbral": u}


@app.post("/api/lote")
async def lote(archivos: list[UploadFile] = File(...), perfil_: str = Form("rgb", alias="perfil"),
               modelo: str | None = Form(None), umbral: float | None = Form(None)):
    """Clasifica muchas imágenes. Si los nombres traen la clase (p. ej. 'Forest_12.tif', como en EuroSAT),
    calcula también exactitud, F1 macro y la matriz de confusión: así se evalúa el modelo en la app web."""
    p = perfil(perfil_); m = p.modelo(modelo); u = p.umbral(umbral)
    if len(archivos) > MAX_LOTE:
        raise HTTPException(400, f"Máximo {MAX_LOTE} imágenes por lote.")
    filas, muestras, nombres = [], [], []
    for a in archivos:
        try:
            mu = leer_muestra(await a.read(), a.filename or "").cuadrada()
            if p.clave == "ms" and mu.bandas is None:
                raise HTTPException(400, "no es un GeoTIFF de 13 bandas")
            muestras.append(mu); nombres.append(a.filename or "")
        except HTTPException as e:
            filas.append({"archivo": a.filename, "error": e.detail})
    ms, evaluacion = 0.0, None
    if muestras:
        t0 = time.perf_counter()
        P = np.concatenate([m.predecir(preparar(p, muestras[i:i + 128])) for i in range(0, len(muestras), 128)])
        ms = (time.perf_counter() - t0) * 1000 / len(muestras)
        reales = [etiqueta_de_nombre(p, n) for n in nombres]
        for n, prob, r in zip(nombres, P, reales):
            fila = {"archivo": n, **resultado(p, prob, u, completo=False)}
            if r is not None:
                fila["clase_real"] = p.config["clases"][r]; fila["clase_real_es"] = p.config["clases_es"][r]
                fila["acierto"] = bool(int(prob.argmax()) == r)
            filas.append(fila)
        con = [(r, int(prob.argmax()), prob.max() >= u) for prob, r in zip(P, reales) if r is not None]
        if con:
            evaluacion = evaluar(p, con)
    return {"resultados": filas, "perfil": p.clave, "modelo": m.nombre, "umbral": u,
            "ms_por_imagen": round(ms, 2), "evaluacion": evaluacion}


def evaluar(p: Perfil, con: list[tuple[int, int, bool]]) -> dict:
    n_c = len(p.config["clases"])
    y = np.array([c[0] for c in con]); yp = np.array([c[1] for c in con]); resp = np.array([c[2] for c in con])
    cm = np.zeros((n_c, n_c), int)
    np.add.at(cm, (y, yp), 1)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(n_c), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(n_c), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n_c), where=(prec + rec) > 0)
    presentes = cm.sum(1) > 0
    return {
        "n": int(len(y)), "exactitud": round(float((y == yp).mean()), 4),
        "f1_macro": round(float(f1[presentes].mean()), 4),
        "cobertura_umbral": round(float(resp.mean()), 4),
        "exactitud_respondidas": round(float((y[resp] == yp[resp]).mean()), 4) if resp.any() else None,
        "por_clase": [{"clase": p.config["clases"][i], "clase_es": p.config["clases_es"][i],
                       "n": int(cm[i].sum()), "precision": round(float(prec[i]), 3),
                       "recall": round(float(rec[i]), 3), "f1": round(float(f1[i]), 3)}
                      for i in range(n_c) if presentes[i]],
        "matriz": cm.tolist(),
    }


@app.post("/api/mosaico")
async def mosaico(archivo: UploadFile = File(...), tam_celda: int = Form(64), perfil_: str = Form("rgb", alias="perfil"),
                  umbral: float | None = Form(None)):
    """Divide una imagen grande en celdas cuadradas, clasifica cada una y devuelve el mapa de clases.
    En EuroSAT cada imagen de 64 px cubre 640 m × 640 m (10 m por píxel de Sentinel-2)."""
    p = perfil(perfil_); m = p.modelo(); u = p.umbral(umbral)
    mu = leer_muestra(await archivo.read(), archivo.filename or "")
    w, h = mu.tam
    if tam_celda < 8:
        raise HTTPException(400, "La celda debe medir al menos 8 píxeles.")
    cols, filas = w // tam_celda, h // tam_celda
    if cols == 0 or filas == 0:
        raise HTTPException(400, f"La imagen ({w}×{h}) es más chica que una celda de {tam_celda} px.")
    if cols * filas > MAX_CELDAS:
        raise HTTPException(400, f"Serían {cols * filas} celdas (máximo {MAX_CELDAS}). Usa una celda más grande.")
    celdas = [mu.recortada(c * tam_celda, f * tam_celda, tam_celda) for f in range(filas) for c in range(cols)]
    t0 = time.perf_counter()
    P = np.concatenate([m.predecir(preparar(p, celdas[i:i + 256])) for i in range(0, len(celdas), 256)])
    ms = (time.perf_counter() - t0) * 1000
    k, conf = P.argmax(1), P.max(1)
    resp = conf >= u
    conteo = np.bincount(k[resp], minlength=len(p.config["clases"]))
    resumen = [{"clase": p.config["clases"][i], "clase_es": p.config["clases_es"][i],
                "color": COLORES.get(p.config["clases"][i], "#666"),
                "celdas": int(conteo[i]), "porcentaje": round(100 * conteo[i] / len(k), 1)}
               for i in np.argsort(conteo)[::-1] if conteo[i] > 0]
    return {
        "columnas": cols, "filas": filas, "tam_celda": tam_celda, "ancho": w, "alto": h,
        "vista": a_png(mu.rgb, 2048) if mu.bandas is not None else None,
        "clases": k.reshape(filas, cols).tolist(), "confianza": np.round(conf, 3).reshape(filas, cols).tolist(),
        "resumen": resumen, "no_concluyentes": int((~resp).sum()),
        "porcentaje_no_concluyente": round(100 * float((~resp).mean()), 1),
        "perfil": p.clave, "modelo": m.nombre, "umbral": u, "ms": round(ms, 1),
    }


@app.get("/api/ejemplos")
def ejemplos():
    if not CARPETA_EJEMPLOS.is_dir():
        return []
    salida = []
    for f in sorted(CARPETA_EJEMPLOS.iterdir()):
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff") and not f.name.endswith(".vista.png"):
            salida.append({"archivo": f.name, "url": f"/ejemplos/{f.name}", "clase": f.stem.rsplit("_", 1)[0],
                           "multiespectral": f.suffix.lower() in (".tif", ".tiff")})
    return salida


@app.post("/api/recargar")
def recargar():
    """Vuelve a leer modelos/ (por ejemplo, después de copiar un modelo nuevo desde Colab)."""
    cargar_todo()
    return info()


# ====================================================================== rutas de los lineamientos (Fase 5)

class Diagnostico(BaseModel):
    """Un diagnóstico que envía el teléfono (o la vista Diagnóstico de la web)."""
    id: str | None = Field(None, description="Lo genera el teléfono; evita duplicados en el envío diferido")
    fecha: str | None = Field(None, description="Cuándo se clasificó, ISO 8601 (puede ser antes del envío)")
    dispositivo: str | None = None
    parcela: str | None = None
    clase: str
    clase_es: str | None = None
    probabilidad: float = Field(..., ge=0, le=1)
    concluyente: bool | None = None
    modelo: str | None = None
    ms: float | None = Field(None, description="Tiempo de inferencia en el teléfono, en milisegundos")
    origen: str | None = Field(None, description="mapa, galería, ejemplo…")
    lat: float | None = None
    lon: float | None = None


@app.get("/salud", tags=["lineamientos"])
def salud():
    """Estado del servicio: si los modelos están cargados y cuántos diagnósticos hay guardados."""
    rgb = PERFILES["rgb"]
    return {"estado": "ok" if rgb.listo else "sin modelo", "version": app.version,
            "hora": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "modelos": {k: {"listo": p.listo, "nombre": p.config.get("nombre") if p.listo else None,
                            "error": p.error} for k, p in PERFILES.items()},
            "diagnosticos_guardados": len(historial.listar(limite=100000))}


@app.post("/predecir", tags=["lineamientos"])
async def predecir(archivo: UploadFile = File(...), umbral: float | None = Form(None),
                   perfil_: str = Form("rgb", alias="perfil"), parcela: str | None = Form(None),
                   guardar: bool = Form(False)):
    """Recibe una imagen y devuelve la clase, su probabilidad y "No concluyente" si no supera el umbral.
    Con guardar=true la anota en el historial (como si la enviara un teléfono)."""
    t0 = time.perf_counter()
    p = perfil(perfil_)
    if not p.listo:
        raise HTTPException(503, f"El modelo {NOMBRE_PERFIL[p.clave]} no está cargado: {p.error}")
    m = leer_muestra(await archivo.read(), archivo.filename or "").cuadrada()
    if p.clave == "ms" and m.bandas is None:
        raise HTTPException(400, "El modelo multiespectral necesita un GeoTIFF de 13 bandas (EuroSAT_MS).")
    u = p.umbral(umbral)
    x = preparar(p, [m])
    t1 = time.perf_counter()
    prob = p.modelo().predecir(x)[0]
    t2 = time.perf_counter()
    r = resultado(p, prob, u)
    salida = {"diagnostico": r["clase_es"] if r["concluyente"] else "No concluyente",
              "clase": r["clase"], "clase_es": r["clase_es"], "probabilidad": r["confianza"],
              "concluyente": r["concluyente"], "umbral": u, "perfil": p.clave, "modelo": p.config["modelo"],
              "ms_inferencia": round((t2 - t1) * 1000, 2), "ms_total": round((time.perf_counter() - t0) * 1000, 2),
              "probabilidades": r["probabilidades"]}
    if guardar:
        historial.guardar([{"dispositivo": "web", "parcela": parcela, "clase": r["clase"], "clase_es": r["clase_es"],
                            "probabilidad": r["confianza"], "concluyente": r["concluyente"],
                            "modelo": p.config["modelo"], "ms": salida["ms_inferencia"],
                            "origen": archivo.filename}])
    return salida


@app.post("/resultados", tags=["lineamientos"])
def recibir_resultados(datos: Diagnostico | list[Diagnostico]):
    """Recibe uno o varios diagnósticos de los teléfonos. Los repetidos (mismo id) se ignoran,
    así el teléfono puede reenviar sin miedo lo que guardó mientras estaba sin red."""
    lista = datos if isinstance(datos, list) else [datos]
    if len(lista) > 1000:
        raise HTTPException(413, "Máximo 1000 diagnósticos por envío.")
    nuevos, repetidos = historial.guardar([d.model_dump() for d in lista])
    return {"guardados": nuevos, "repetidos": repetidos}


@app.get("/resultados", tags=["lineamientos"])
def ver_resultados(parcela: str | None = None, dispositivo: str | None = None,
                   desde: str | None = None, hasta: str | None = None, limite: int = 500):
    """Historial de todos los teléfonos, del más reciente al más antiguo. Fechas: AAAA-MM-DD."""
    filas = historial.listar(parcela, dispositivo, desde, hasta, max(1, min(limite, 5000)))
    resumen = {}
    for f in filas:
        k = (f["clase_es"] or f["clase"]) if f["concluyente"] is not False else "No concluyente"
        resumen[k] = resumen.get(k, 0) + 1
    return {"total": len(filas), "resumen": resumen,
            "dispositivos": sorted({f["dispositivo"] for f in filas if f["dispositivo"]}),
            "parcelas": sorted({f["parcela"] for f in filas if f["parcela"]}),
            "resultados": filas}


@app.exception_handler(HTTPException)
async def error_en_espanol(_, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


if CARPETA_EJEMPLOS.is_dir():
    app.mount("/ejemplos", StaticFiles(directory=CARPETA_EJEMPLOS), name="ejemplos")
app.mount("/static", StaticFiles(directory=RAIZ / "static"), name="static")


@app.get("/", include_in_schema=False)
def inicio():
    return FileResponse(RAIZ / "static" / "index.html")
