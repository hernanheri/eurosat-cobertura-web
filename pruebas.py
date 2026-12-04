# -*- coding: utf-8 -*-
"""Pruebas de la API. Uso:  .venv/bin/python pruebas.py   (necesita modelos/ y ejemplos/)"""
import io
import pathlib
import sys

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import app, PERFILES

c = TestClient(app)
EJ = pathlib.Path(__file__).parent / "ejemplos"
jpgs = sorted(EJ.glob("*.jpg"))
tifs = sorted(EJ.glob("*.tif"))
fallos = 0


def prueba(nombre, cond, detalle=""):
    global fallos
    print(("  OK   " if cond else "  FALLA ") + nombre + (f"  ({detalle})" if detalle else ""))
    fallos += not cond


def subir(ruta):
    return {"archivo": (ruta.name, ruta.read_bytes())}


print("Info")
r = c.get("/api/info").json()
prueba("perfil RGB listo", r["perfiles"]["rgb"]["listo"], r["perfiles"]["rgb"]["error"])
prueba("perfil multiespectral listo", r["perfiles"]["ms"]["listo"], r["perfiles"]["ms"]["error"])
prueba("página principal", c.get("/").status_code == 200)

print("Clasificar JPG (solo RGB)")
r = c.post("/api/clasificar", files=subir(jpgs[0]))
j = r.json()
prueba("responde 200", r.status_code == 200, r.text[:200])
prueba("un solo resultado (RGB)", [x["perfil"] for x in j["resultados"]] == ["rgb"])
p = j["resultados"][0]["probabilidades"]
prueba("10 probabilidades que suman 1", len(p) == 10 and abs(sum(x["p"] for x in p) - 1) < 1e-3)
prueba("clase real leída del nombre", j["clase_real"] == jpgs[0].stem.rsplit("_", 1)[0], j["clase_real"])
r2 = c.post("/api/clasificar", files=subir(jpgs[0]), data={"umbral": "0.999"}).json()
prueba("umbral 0.999 → no concluyente", not r2["resultados"][0]["concluyente"])

print("Clasificar GeoTIFF (RGB y multiespectral)")
r = c.post("/api/clasificar", files=subir(tifs[0]))
j = r.json()
prueba("responde 200", r.status_code == 200, r.text[:200])
prueba("dos resultados", sorted(x["perfil"] for x in j["resultados"]) == ["ms", "rgb"])
prueba("trae vista y NDVI", j["vista"].startswith("data:image/png") and j["ndvi"].startswith("data:image/png"))
prueba("NDVI medio en rango", -1 <= j["ndvi_medio"] <= 1, j["ndvi_medio"])

print("Mismo preprocesamiento que el entrenamiento")
import tifffile
a = tifffile.imread(tifs[0]).astype("float32")
ndvi = (a[..., 7] - a[..., 3]) / (a[..., 7] + a[..., 3] + 1e-6)
x_ref = np.concatenate([a[..., [3, 4, 5, 6, 7]], ndvi[..., None]], -1)[None]
p_ref = PERFILES["ms"].modelo().predecir(x_ref)[0]
res_ms = next(x for x in j["resultados"] if x["perfil"] == "ms")
prueba("multiespectral: igual que leer el .tif a mano", abs(res_ms["confianza"] - p_ref.max()) < 1e-3,
       f'{res_ms["confianza"]} vs {p_ref.max():.4f}')
x_rgb = np.asarray(Image.open(jpgs[0]).convert("RGB"), dtype=np.float32)[None]
p_rgb = PERFILES["rgb"].modelo().predecir(x_rgb)[0]
j0 = c.post("/api/clasificar", files=subir(jpgs[0])).json()["resultados"][0]
prueba("RGB: igual que leer el .jpg a mano", abs(j0["confianza"] - p_rgb.max()) < 1e-3)

print("Comparar normal contra cuantizado")
for perfil, f in (("rgb", jpgs[0]), ("ms", tifs[0])):
    r = c.post("/api/comparar", files=subir(f), data={"perfil": perfil})
    prueba(f"{perfil}: compara todos los modelos del perfil", r.status_code == 200 and len(r.json()["resultados"]) == len(PERFILES[perfil].modelos), r.text[:200])

print("Evaluar (lote)")
for perfil, lista in (("rgb", jpgs), ("ms", tifs)):
    r = c.post("/api/lote", files=[("archivos", (f.name, f.read_bytes())) for f in lista], data={"perfil": perfil})
    j = r.json()
    prueba(f"{perfil}: {len(lista)} filas", r.status_code == 200 and len(j["resultados"]) == len(lista), r.text[:200])
    ev = j.get("evaluacion") or {}
    prueba(f"{perfil}: evaluación con matriz 10×10", ev.get("n") == len(lista) and len(ev.get("matriz", [])) == 10)
    print(f"         exactitud {ev.get('exactitud')} · F1 macro {ev.get('f1_macro')}")

print("Mapa por celdas")
grande = Image.new("RGB", (64 * 4, 64 * 3))
for k, f in enumerate(jpgs[:12]):
    grande.paste(Image.open(f), ((k % 4) * 64, (k // 4) * 64))
b = io.BytesIO(); grande.save(b, "PNG")
r = c.post("/api/mosaico", files={"archivo": ("mosaico.png", b.getvalue())}, data={"tam_celda": "64"})
j = r.json()
prueba("RGB: 4×3 celdas", r.status_code == 200 and j["columnas"] == 4 and j["filas"] == 3, r.text[:200])
reales = [f.stem.rsplit("_", 1)[0] for f in jpgs[:12]]
pred = [PERFILES["rgb"].config["clases"][k] for fila in j["clases"] for k in fila]
prueba("cada celda = clasificar su imagen sola", pred == [
    c.post("/api/clasificar", files=subir(f)).json()["resultados"][0]["clase"] for f in jpgs[:12]])
arr = np.concatenate([np.concatenate([tifffile.imread(t) for t in tifs[i:i + 2]], 1) for i in (0, 2)], 0)
b = io.BytesIO(); tifffile.imwrite(b, arr)
r = c.post("/api/mosaico", files={"archivo": ("m.tif", b.getvalue())}, data={"perfil": "ms"})
prueba("multiespectral: 2×2 celdas", r.status_code == 200 and r.json()["columnas"] == 2, r.text[:200])

print("Errores en español")
r = c.post("/api/clasificar", files={"archivo": ("x.txt", b"hola")})
prueba("archivo que no es imagen → 400", r.status_code == 400 and "No se pudo leer" in r.json()["error"])
r = c.post("/api/lote", files=[("archivos", (jpgs[0].name, jpgs[0].read_bytes()))], data={"perfil": "ms"})
prueba("JPG con perfil multiespectral → fila con error", "error" in r.json()["resultados"][0])
r = c.post("/api/clasificar", files=subir(jpgs[0]), data={"umbral": "3"})
prueba("umbral fuera de rango → 400", r.status_code == 400)
r = c.post("/api/mosaico", files=subir(jpgs[0]), data={"tam_celda": "128"})
prueba("imagen más chica que la celda → 400", r.status_code == 400)

print("\n" + ("TODO BIEN" if not fallos else f"{fallos} PRUEBA(S) FALLARON"))
sys.exit(1 if fallos else 0)
