# -*- coding: utf-8 -*-
"""Celdas para la SECCIÓN 6 del notebook PI_Tema5_EuroSAT (modelo multiespectral con NDVI).

Pégalas en Colab después de la sección 5b (CNN mejorada). Usan variables de las secciones anteriores:
SEMILLA, EPOCAS, LOTE, TAM, CLASES, CLASES_ES, N_CLASES, rutas, y, aumento, preparar, TiempoPorEpoca,
y UMBRAL; y de la sección 5b o 5c: ARQ_FINAL, construir_cnn_mejorada y pred_final (predicciones del
modelo RGB elegido). El multiespectral usa la MISMA arquitectura que el RGB elegido, para comparar justo.

Genera en modelos/:  modelo_ms.tflite, modelo_ms_q.tflite y config_ms.json  → van a la app web
(no a la app móvil, porque el mapa satelital del teléfono solo trae RGB).
Necesita ~6 GB de RAM (Colab normal tiene 12 GB).
"""

# %% [markdown]
# ## 6. Modelo multiespectral con NDVI (variante obligatoria del Tema 5)
# EuroSAT_MS trae las **13 bandas** de Sentinel-2 en GeoTIFF (reflectancia × 10 000). Se usan:
#
# | Canal | Banda | Qué mide |
# |---|---|---|
# | 1 | B4 | rojo (la clorofila lo absorbe) |
# | 2–4 | B5, B6, B7 | borde rojo (cambia mucho con el estado de la planta) |
# | 5 | B8 | infrarrojo cercano (la hoja sana lo refleja) |
# | 6 | NDVI = (B8 − B4) / (B8 + B4) | índice de vegetación, de −1 a 1 |
#
# Se usa **la misma división** entrenamiento/validación/prueba que el modelo RGB (las mismas imágenes)
# para que la comparación sea justa.

# %%
# Descarga (~2 GB) desde Zenodo, solo la primera vez
if not os.path.isdir("EuroSAT_MS"):
    !wget -q -O EuroSAT_MS.zip "https://zenodo.org/api/records/7711810/files/EuroSAT_MS.zip/content"
    !unzip -q EuroSAT_MS.zip && rm EuroSAT_MS.zip
!pip -q install tifffile
import tifffile

CARPETA_MS = pathlib.Path("EuroSAT_MS")
BANDAS_S2 = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
INDICES_MS = [3, 4, 5, 6, 7]                 # B4, B5, B6, B7, B8
NIR, ROJO = 7, 3                             # B8 y B4 para el NDVI

def leer_ms(ruta):
    a = tifffile.imread(ruta).astype("float32")              # (64, 64, 13)
    ndvi = (a[..., NIR] - a[..., ROJO]) / (a[..., NIR] + a[..., ROJO] + 1e-6)
    return np.concatenate([a[..., INDICES_MS], ndvi[..., None]], axis=-1)   # (64, 64, 6)

# Mismo orden que las imágenes RGB: cada .jpg tiene su .tif con el mismo nombre
rutas_ms = [CARPETA_MS / r.parent.name / (r.stem + ".tif") for r in rutas]
faltan = [r for r in rutas_ms if not r.exists()]
assert not faltan, f"Faltan {len(faltan)} archivos .tif, por ejemplo {faltan[:3]}"
X_ms = np.stack([leer_ms(r) for r in rutas_ms])
print("X_ms:", X_ms.shape, X_ms.dtype, f"≈ {X_ms.nbytes / 1e9:.1f} GB")

# %%
# La MISMA división que en la sección 1: train_test_split sobre los índices con la misma semilla
# y la misma estratificación da exactamente las mismas imágenes en cada parte.
idx = np.arange(len(y))
i_ent, i_tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEMILLA)
i_val, i_pru = train_test_split(i_tmp, test_size=0.50, stratify=y[i_tmp], random_state=SEMILLA)
assert (y[i_pru] == y_pru).all(), "La división no coincide con la del modelo RGB"
Xm_ent, Xm_val, Xm_pru = X_ms[i_ent], X_ms[i_val], X_ms[i_pru]
del X_ms                                                   # liberar memoria
dsm_ent, dsm_val, dsm_pru = preparar(Xm_ent, y_ent, True), preparar(Xm_val, y_val), preparar(Xm_pru, y_pru)

# NDVI promedio por clase: la vegetación debería tener NDVI alto y el agua negativo
ndvi_clase = [Xm_ent[y_ent == k, :, :, 5].mean() for k in range(N_CLASES)]
plt.figure(figsize=(8, 3.3))
plt.bar([CLASES_ES[c] for c in CLASES], ndvi_clase, color=["#1F6B3A" if v > 0.4 else "#B5651D" for v in ndvi_clase])
plt.xticks(rotation=40, ha="right"); plt.ylabel("NDVI medio"); plt.title("NDVI promedio por clase (entrenamiento)")
plt.axhline(0, color="k", lw=.8); plt.tight_layout(); plt.show()

# %% [markdown]
# ### Normalización
# Las bandas valen de 0 a ~10 000 y el NDVI de −1 a 1: escalas muy distintas. Una capa `Normalization`
# aprende la media y la desviación de cada canal **solo con el conjunto de entrenamiento** y va dentro
# del modelo (igual que el `Rescaling` del modelo RGB): la app web le pasa las bandas tal cual.

# %%
normalizador = layers.Normalization(axis=-1, name="normalizacion")
normalizador.adapt(Xm_ent[::5])          # una de cada 5 imágenes basta para estimar media y varianza

def construir_cnn_ms(canales=6):
    """La misma arquitectura que construir_cnn_base(), con 6 canales de entrada en lugar de 3."""
    return keras.Sequential([
        layers.Input((TAM, TAM, canales)),
        layers.Conv2D(16, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(N_CLASES, activation="softmax"),
    ], name="cnn_ms")

tf.random.set_seed(SEMILLA)
# Misma arquitectura que el modelo RGB que ganó en la sección 5b, con 6 canales de entrada
# MobileNetV2 trae pesos de ImageNet para 3 canales: con 6 canales se usa la CNN mejorada
ARQ_MS = "mejorada" if ARQ_FINAL in ("mejorada", "mobilenet") else "base"
cnn_ms = construir_cnn_mejorada(6) if ARQ_MS == "mejorada" else construir_cnn_ms()
modelo_ms = keras.Sequential([layers.Input((TAM, TAM, 6)), normalizador, cnn_ms], name="modelo_ms")
modelo_ms.summary()

modelo_ms.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
reloj_ms = TiempoPorEpoca()
epocas_ms = EPOCAS_MEJ if ARQ_MS == "mejorada" else EPOCAS      # mismas condiciones que el RGB elegido
cb = [reloj_ms, keras.callbacks.EarlyStopping(monitor="val_loss", patience=6 if ARQ_MS == "mejorada" else 4,
                                              restore_best_weights=True,
                                              start_from_epoch=5 if ARQ_MS == "mejorada" else 0)]
if ARQ_MS == "mejorada":
    cb.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5))
hist_ms = modelo_ms.fit(dsm_ent, validation_data=dsm_val, epochs=epocas_ms, verbose=2, callbacks=cb)

# %%
prob_ms = modelo_ms.predict(dsm_pru, verbose=0)
pred_ms = prob_ms.argmax(1)
exact_ms, f1_ms = (pred_ms == y_pru).mean(), f1_score(y_pru, pred_ms, average="macro")
# Comparación justa: el RGB con la MISMA arquitectura que el multiespectral
pred_rgb_cmp = pred_mej if ARQ_MS == "mejorada" else pred_pru
exact_rgb, f1_rgb = (pred_rgb_cmp == y_pru).mean(), f1_score(y_pru, pred_rgb_cmp, average="macro")
print(f"RGB             exactitud {exact_rgb:.4f} | F1 macro {f1_rgb:.4f}")
print(f"Multiespectral  exactitud {exact_ms:.4f} | F1 macro {f1_ms:.4f}\n")
print(classification_report(y_pru, pred_ms, target_names=nombres, digits=3))

# F1 por clase: RGB contra multiespectral
f1c_rgb, f1c_ms = f1_score(y_pru, pred_rgb_cmp, average=None), f1_score(y_pru, pred_ms, average=None)
pos = np.arange(N_CLASES)
plt.figure(figsize=(9, 3.8))
plt.bar(pos - .2, f1c_rgb, .4, label="RGB", color="#9AA5A0")
plt.bar(pos + .2, f1c_ms, .4, label="Multiespectral + NDVI", color="#1F6B3A")
plt.xticks(pos, nombres, rotation=40, ha="right"); plt.ylim(0.5, 1); plt.ylabel("F1 en prueba")
plt.title("F1 por clase: RGB contra multiespectral"); plt.legend(); plt.tight_layout(); plt.show()
ia, ip = CLASES.index("AnnualCrop"), CLASES.index("PermanentCrop")
print("Cultivo anual (maíz) confundido con cultivo permanente (caña) y al revés:")
for nom, pr in (("RGB", pred_rgb_cmp), ("Multiespectral", pred_ms)):
    print(f"  {nom:15s} anual→permanente {((y_pru == ia) & (pr == ip)).sum():3d} | "
          f"permanente→anual {((y_pru == ip) & (pr == ia)).sum():3d}")

# %% [markdown]
# **Interpretación (escríbela tú):** ¿mejoró el modelo con el borde rojo, el infrarrojo y el NDVI?
# ¿En qué clases? ¿Bajaron las confusiones entre cultivo anual y permanente?

# %%
# Exportación para la APP WEB (el teléfono usa el RGB)
modelo_ms.save("modelos/modelo_ms.keras")
conv_ms = tf.lite.TFLiteConverter.from_keras_model(modelo_ms)
open("modelos/modelo_ms.tflite", "wb").write(conv_ms.convert())
conv_ms.optimizations = [tf.lite.Optimize.DEFAULT]
open("modelos/modelo_ms_q.tflite", "wb").write(conv_ms.convert())
config_ms = {
    "modelo": "modelo_ms.tflite", "modelos_comparar": ["modelo_ms.tflite", "modelo_ms_q.tflite"],
    "nombre": f"CNN {ARQ_MS} multiespectral EuroSAT (B4, B5, B6, B7, B8 + NDVI)",
    "clases": CLASES, "clases_es": [CLASES_ES[c] for c in CLASES], "tam_imagen": TAM,
    "bandas": [BANDAS_S2[i] for i in INDICES_MS], "indices_bandas": INDICES_MS,
    "ndvi": {"nir": NIR, "rojo": ROJO},
    "media": 0.0, "desviacion": 1.0,     # la capa Normalization del modelo ya normaliza por dentro
    "umbral": UMBRAL,
    "metricas": {"exactitud_prueba": round(float(exact_ms), 4), "f1_macro_prueba": round(float(f1_ms), 4),
                 "exactitud_prueba_rgb": round(float(exact_rgb), 4)},
}
json.dump(config_ms, open("modelos/config_ms.json", "w"), ensure_ascii=False, indent=2)

# Verificación: el .tflite debe predecir lo mismo que Keras
it = tf.lite.Interpreter(model_path="modelos/modelo_ms.tflite"); it.allocate_tensors()
e, s = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
p_tfl = []
for img in Xm_pru[:1000]:
    it.set_tensor(e, img[None]); it.invoke(); p_tfl.append(it.get_tensor(s)[0].argmax())
print(f"modelo_ms.tflite coincide con Keras en {(np.array(p_tfl) == pred_ms[:1000]).mean() * 100:.2f} % (1000 imágenes)")
for f in ("modelo_ms.tflite", "modelo_ms_q.tflite", "config_ms.json"):
    print(f"{f:20s} {os.path.getsize('modelos/' + f) / 1024:8.1f} KB")

# %%
# Opcional: 30 .tif de prueba (3 por clase) para probar la app web y la pestaña "Evaluar modelos"
os.makedirs("modelos/muestras_ms", exist_ok=True)
rng = np.random.default_rng(SEMILLA)
for k in range(N_CLASES):
    for j in rng.choice(np.where(y_pru == k)[0], 3, replace=False):
        r = rutas_ms[i_pru[j]]
        !cp "{r}" modelos/muestras_ms/
!cd modelos && zip -qr ../modelos.zip . && cd .. && ls -la modelos.zip
# Descarga modelos.zip y descomprímelo en la carpeta modelos/ de la app web.
