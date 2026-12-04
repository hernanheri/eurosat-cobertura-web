# -*- coding: utf-8 -*-
"""Celdas para la SECCIÓN 5b del notebook PI_Tema5_EuroSAT: CNN mejorada.

Pégalas en Colab DESPUÉS de la sección 5 y ANTES de la sección 6.
Entorno de ejecución → Cambiar tipo → GPU T4 (con CPU tarda unas 10 veces más).

Qué hacen:
  1. Entrenan una CNN más grande (BatchNorm, más filtros) con los mismos datos, división, aumento y semilla.
  2. La comparan con la CNN base (exactitud, F1, parámetros, tamaño, tiempo).
  3. Exportan la MEJOR como modelos/modelo.tflite (+ modelo_q.tflite) para la app móvil y la web,
     y guardan la base como modelos/modelo_base.tflite para poder compararlas en la app web.

Usa variables de las secciones 1–4: TAM, N_CLASES, CLASES, CLASES_ES, nombres, SEMILLA, ds_ent, ds_val, ds_pru,
y_pru, pred_pru, modelo (CNN base con Rescaling), cnn_base, con_normalizacion, TiempoPorEpoca, UMBRAL, dispositivo.
"""

# %% [markdown]
# ## 5b. CNN mejorada
# La CNN base tiene 3 capas convolucionales con 16, 32 y 64 filtros (24 234 parámetros). Para subir la
# exactitud se prueba una red más profunda **sin cambiar los datos ni el preprocesamiento**:
#
# | Cambio | Para qué sirve |
# |---|---|
# | Dos convoluciones por bloque (en lugar de una) | cada bloque aprende patrones más complejos antes de reducir la imagen |
# | Más filtros: 32 → 64 → 128 → 256 | más tipos de textura y forma que la red puede detectar |
# | `padding="same"` | la imagen no pierde 1 píxel por lado en cada convolución |
# | `BatchNormalization` después de cada convolución | estabiliza el entrenamiento y permite aprender más rápido (`momentum=0.9` para que sus promedios se ajusten pronto) |
# | `ReduceLROnPlateau` | baja la tasa de aprendizaje a la mitad cuando la validación deja de mejorar |
# | Más épocas (hasta 40) con `EarlyStopping` | la red grande necesita más tiempo, pero se detiene si deja de mejorar |
#
# El aumento de datos (giros y rotaciones de 90°) y la división 70/15/15 son los mismos que en la base,
# así que la comparación es justa.

# %%
def construir_cnn_mejorada(canales=3):
    entrada = layers.Input((TAM, TAM, canales))
    x = entrada
    for filtros in (32, 64, 128):
        for _ in range(2):
            x = layers.Conv2D(filtros, (3, 3), padding="same", use_bias=False)(x)
            x = layers.BatchNormalization(momentum=0.9)(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D((2, 2))(x)                    # 64 → 32 → 16 → 8
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    salida = layers.Dense(N_CLASES, activation="softmax")(x)
    return keras.Model(entrada, salida, name="cnn_mejorada")

cnn_mej = construir_cnn_mejorada()
cnn_mej.summary()
print("Parámetros: base", cnn_base.count_params(), "| mejorada", cnn_mej.count_params())

# %%
EPOCAS_MEJ = 40
tf.random.set_seed(SEMILLA)
modelo_mej = con_normalizacion(cnn_mej)                     # misma capa Rescaling(1/255) que la base
modelo_mej.compile(optimizer=keras.optimizers.Adam(1e-3),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
reloj_mej = TiempoPorEpoca()
hist_mej = modelo_mej.fit(
    ds_ent, validation_data=ds_val, epochs=EPOCAS_MEJ, verbose=2,
    callbacks=[reloj_mej,
               keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
               keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True,
                                             start_from_epoch=5)])

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.5))
a.plot(hist.history["val_loss"], label="base"); a.plot(hist_mej.history["val_loss"], label="mejorada")
a.set_title("Pérdida en validación"); a.set_xlabel("época"); a.legend()
b.plot(hist.history["val_accuracy"], label="base"); b.plot(hist_mej.history["val_accuracy"], label="mejorada")
b.set_title("Exactitud en validación"); b.set_xlabel("época"); b.legend()
plt.tight_layout(); plt.show()

# %%
# Evaluación en PRUEBA (las imágenes que ningún modelo vio al entrenar)
prob_mej = modelo_mej.predict(ds_pru, verbose=0)
pred_mej = prob_mej.argmax(1)

def tiempo_por_imagen(m, n=200):
    x = X_pru[:n].astype("float32")
    m.predict(x[:8], verbose=0)                              # calentamiento
    t0 = time.perf_counter(); m.predict(x, batch_size=1, verbose=0)
    return (time.perf_counter() - t0) * 1000 / n

comparacion = pd.DataFrame([
    ["CNN base", (pred_pru == y_pru).mean(), f1_score(y_pru, pred_pru, average="macro"),
     cnn_base.count_params(), len(hist.history["loss"]), f"{tiempo_por_imagen(modelo):.2f} ms"],
    ["CNN mejorada", (pred_mej == y_pru).mean(), f1_score(y_pru, pred_mej, average="macro"),
     cnn_mej.count_params(), len(hist_mej.history["loss"]), f"{tiempo_por_imagen(modelo_mej):.2f} ms"],
], columns=["Modelo", "Exactitud", "F1 macro", "Parámetros", "Épocas", f"Tiempo por imagen ({dispositivo})"])
display(comparacion.round(4))
print(classification_report(y_pru, pred_mej, target_names=nombres, digits=3))

# F1 por clase: dónde mejora
f1_b, f1_m = f1_score(y_pru, pred_pru, average=None), f1_score(y_pru, pred_mej, average=None)
pos = np.arange(N_CLASES)
plt.figure(figsize=(9, 3.8))
plt.bar(pos - .2, f1_b, .4, label="base", color="#9AA5A0"); plt.bar(pos + .2, f1_m, .4, label="mejorada", color="#1F6B3A")
plt.xticks(pos, nombres, rotation=40, ha="right"); plt.ylim(0.5, 1); plt.ylabel("F1 en prueba")
plt.title("F1 por clase: CNN base contra CNN mejorada"); plt.legend(); plt.tight_layout(); plt.show()
fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay(confusion_matrix(y_pru, pred_mej), display_labels=nombres).plot(
    ax=ax, xticks_rotation=45, colorbar=False, cmap="Greens")
ax.set_title("Matriz de confusión · CNN mejorada (prueba)"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Interpretación (escríbela tú):** ¿cuánto subió la exactitud? ¿En qué clases mejoró más? ¿Vale la pena
# tener más parámetros y un archivo más grande en el teléfono?

# %%
# Exportar la MEJOR como modelo principal de la app (móvil y web). La base queda como modelo_base.tflite.
mejor_es_mejorada = f1_score(y_pru, pred_mej, average="macro") > f1_score(y_pru, pred_pru, average="macro")
modelo_final = modelo_mej if mejor_es_mejorada else modelo
pred_final = pred_mej if mejor_es_mejorada else pred_pru      # la sección 6 compara contra este
ARQ_FINAL = "mejorada" if mejor_es_mejorada else "base"
print("Modelo para la app:", ARQ_FINAL)

def exportar(m, ruta, cuantizar=False):
    c = tf.lite.TFLiteConverter.from_keras_model(m)
    if cuantizar:
        c.optimizations = [tf.lite.Optimize.DEFAULT]
    open(ruta, "wb").write(c.convert())

modelo_mej.save("modelos/cnn_mejorada.keras")
exportar(modelo_final, "modelos/modelo.tflite")
exportar(modelo_final, "modelos/modelo_q.tflite", cuantizar=True)
exportar(modelo, "modelos/modelo_base.tflite")               # la CNN base, para compararla en la app web

exact_f, f1_f = (pred_final == y_pru).mean(), f1_score(y_pru, pred_final, average="macro")
config = {"modelo": "modelo.tflite", "modelos_comparar": ["modelo.tflite", "modelo_q.tflite", "modelo_base.tflite"],
          "nombre": f"CNN {ARQ_FINAL} EuroSAT RGB (10 clases)", "clases": CLASES,
          "clases_es": [CLASES_ES[c] for c in CLASES], "tam_imagen": TAM,
          "media": 0.0, "desviacion": 1.0,   # el modelo ya divide entre 255 por dentro
          "umbral": UMBRAL,
          "metricas": {"exactitud_prueba": round(float(exact_f), 4), "f1_macro_prueba": round(float(f1_f), 4),
                       "exactitud_base": round(float((pred_pru == y_pru).mean()), 4),
                       "exactitud_mejorada": round(float((pred_mej == y_pru).mean()), 4)}}
json.dump(config, open("modelos/config.json", "w"), ensure_ascii=False, indent=2)

for f in ("modelo.tflite", "modelo_q.tflite", "modelo_base.tflite"):
    p, ms = evaluar_tflite("modelos/" + f)                    # función de la sección 4
    print(f"{f:20s} {os.path.getsize('modelos/' + f) / 1024:8.1f} KB | exactitud {(p == y_pru).mean():.4f} | {ms:.2f} ms")
