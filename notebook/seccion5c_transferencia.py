# -*- coding: utf-8 -*-
# Celdas para pegar en Colab DESPUÉS de la sección 5b (usa modelo, modelo_mej, cnn_base, cnn_mej, pred_pru,
# pred_mej, hist, hist_mej, red_pt, evaluar_tflite, exportar, UMBRAL, CLASES, CLASES_ES, nombres).
# Fase 4: transferencia de aprendizaje, tabla de rendimiento (exactitud, F1, parámetros, tamaño, latencia en
# CPU y GPU), exportación a TFLite con y sin cuantizar verificada contra el original, y mediciones de Colab
# (primera inferencia contra las siguientes) para la Fase 6.

# %% [markdown]
# ## 5c. Transferencia de aprendizaje con MobileNetV2 (Fase 4)
# MobileNetV2 se diseñó para teléfonos (convoluciones separables en profundidad). Se reutiliza lo que aprendió
# con ImageNet (1.2 millones de fotos) y solo se entrena la parte final para las 10 clases de EuroSAT.
#
# - La entrada sigue siendo **64 × 64 en 0–255**, igual que la CNN base: el modelo amplía a 128 × 128 y
#   escala a [−1, 1] por dentro. Así la app web y el teléfono no cambian nada.
# - Etapa 1: la base congelada, se entrena solo la cabeza. Etapa 2 (ajuste fino): se descongelan las
#   últimas capas con una tasa de aprendizaje 100 veces menor.

# %%
TAM_TL = 128          # máximo 224 para transferencia según los lineamientos; 128 es suficiente para 64×64
ALFA = 1.0            # ancho de MobileNetV2 (0.35 lo hace ~5 veces más chico y algo menos exacto)


def construir_mobilenet():
    base = keras.applications.MobileNetV2(input_shape=(TAM_TL, TAM_TL, 3), include_top=False,
                                          weights="imagenet", alpha=ALFA)
    base.trainable = False
    ent = layers.Input((TAM, TAM, 3))
    x = layers.Resizing(TAM_TL, TAM_TL)(ent)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)             # = preprocess_input de MobileNetV2
    x = base(x, training=False)                                # BatchNorm de la base en modo inferencia
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    sal = layers.Dense(N_CLASES, activation="softmax")(x)
    return keras.Model(ent, sal, name="mobilenetv2_eurosat"), base


tf.random.set_seed(SEMILLA)
modelo_tl, base_tl = construir_mobilenet()
modelo_tl.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
reloj_tl = TiempoPorEpoca()
h1 = modelo_tl.fit(ds_ent, validation_data=ds_val, epochs=6, verbose=2, callbacks=[reloj_tl])

# Etapa 2: ajuste fino de las últimas 40 capas
base_tl.trainable = True
for capa in base_tl.layers[:-40]:
    capa.trainable = False
modelo_tl.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
reloj_tl2 = TiempoPorEpoca()
h2 = modelo_tl.fit(ds_ent, validation_data=ds_val, epochs=10, verbose=2, callbacks=[
    reloj_tl2, keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])

prob_tl = modelo_tl.predict(ds_pru, verbose=0)
pred_tl = prob_tl.argmax(1)
print(f"MobileNetV2: exactitud en prueba {(pred_tl == y_pru).mean():.4f} | "
      f"F1 macro {f1_score(y_pru, pred_tl, average='macro'):.4f} | parámetros {modelo_tl.count_params():,}")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.5))
ep1 = len(h1.history["loss"])
for h_, desde, et in ((h1.history, 0, "congelada"), (h2.history, ep1, "ajuste fino")):
    xs = range(desde, desde + len(h_["loss"]))
    a.plot(xs, h_["val_loss"], label=f"validación ({et})"); b.plot(xs, h_["val_accuracy"], label=f"validación ({et})")
a.set_title("Pérdida"); b.set_title("Exactitud")
for e_ in (a, b): e_.axvline(ep1 - 0.5, color="gray", ls=":"); e_.set_xlabel("época"); e_.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Tabla de rendimiento de los tres modelos
# Latencia = tiempo por imagen con lote de 1, en Keras sobre CPU y GPU, y en el intérprete TFLite (CPU), que
# es el que usan la app web y el teléfono.

# %%
os.makedirs("modelos", exist_ok=True)


def latencia_keras(m, dispositivo, n=100):
    x1 = X_pru[:1].astype("float32")
    with tf.device(dispositivo):
        t0 = time.perf_counter(); m(x1, training=False); primera = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        for i in range(n): m(X_pru[i:i + 1].astype("float32"), training=False)
        return primera, (time.perf_counter() - t0) * 1000 / n


candidatos = {"CNN base": (modelo, pred_pru, "cnn_base"), "CNN mejorada": (modelo_mej, pred_mej, "cnn_mejorada"),
              "MobileNetV2 (transferencia)": (modelo_tl, pred_tl, "mobilenetv2")}
dispositivos = [("CPU", "/CPU:0")] + ([("GPU", "/GPU:0")] if tf.config.list_physical_devices("GPU") else [])
filas_r, medic = [], []
for nombre_m, (m, p, archivo) in candidatos.items():
    m.save(f"modelos/{archivo}.keras")
    exportar(m, f"modelos/{archivo}.tflite"); exportar(m, f"modelos/{archivo}_q.tflite", cuantizar=True)
    fila = {"Modelo": nombre_m, "Exactitud": (p == y_pru).mean(), "F1 macro": f1_score(y_pru, p, average="macro"),
            "Parámetros": m.count_params(), ".keras (KB)": os.path.getsize(f"modelos/{archivo}.keras") / 1024,
            ".tflite (KB)": os.path.getsize(f"modelos/{archivo}.tflite") / 1024,
            ".tflite cuantizado (KB)": os.path.getsize(f"modelos/{archivo}_q.tflite") / 1024}
    for nd, dv in dispositivos:
        primera, sig = latencia_keras(m, dv)
        fila[f"ms/imagen Keras {nd}"] = sig
        medic.append(["Colab", f"Keras {nd}", nombre_m, primera, sig])
    for sufijo, et in (("", "TFLite"), ("_q", "TFLite cuantizado")):
        it = tf.lite.Interpreter(model_path=f"modelos/{archivo}{sufijo}.tflite")
        t0 = time.perf_counter(); it.allocate_tensors()
        ent_, sal_ = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
        it.set_tensor(ent_, X_pru[:1].astype("float32")); it.invoke(); primera = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        for i in range(100): it.set_tensor(ent_, X_pru[i:i + 1].astype("float32")); it.invoke()
        sig = (time.perf_counter() - t0) * 10
        fila[f"ms/imagen {et}"] = sig
        medic.append(["Colab", f"{et} CPU", nombre_m, primera, sig])
    filas_r.append(fila)

tabla_rend = pd.DataFrame(filas_r)
display(tabla_rend.round(3))
mediciones_colab = pd.DataFrame(medic, columns=["Nivel", "Motor", "Modelo", "1.ª inferencia (ms, incluye carga)",
                                                "Siguientes (ms/imagen)"])
display(mediciones_colab.round(2))
os.makedirs("mediciones", exist_ok=True)
tabla_rend.to_csv("mediciones/colab_modelos.csv", index=False)
mediciones_colab.to_csv("mediciones/colab_latencia.csv", index=False)

# %% [markdown]
# ### Modelo final para la app y verificación de la exportación
# Se elige el de mayor **F1 macro**. Se verifica que el `.tflite` normal y el cuantizado predicen la misma
# clase que el modelo original en **todo** el conjunto de prueba, y cuánto cambian tamaño, latencia y exactitud.

# %%
nombre_final = max(candidatos, key=lambda k: f1_score(y_pru, candidatos[k][1], average="macro"))
modelo_final, pred_final, archivo_final = candidatos[nombre_final]
ARQ_FINAL = {"CNN base": "base", "CNN mejorada": "mejorada"}.get(nombre_final, "mobilenet")
print("Modelo final:", nombre_final)

exportar(modelo_final, "modelos/modelo.tflite")
exportar(modelo_final, "modelos/modelo_q.tflite", cuantizar=True)
exportar(modelo, "modelos/modelo_base.tflite")
torch.save(red_pt.state_dict(), "modelos/cnn_base.pt")      # la CNN de PyTorch (sección 3)

filas_v = []
for f in ("modelo.tflite", "modelo_q.tflite"):
    p_v, ms_v = evaluar_tflite("modelos/" + f)
    filas_v.append([f, os.path.getsize("modelos/" + f) / 1024, (p_v == pred_final).mean(), (p_v == y_pru).mean(), ms_v])
verif = pd.DataFrame(filas_v, columns=["Archivo", "Tamaño (KB)", "Coincide con el original", "Exactitud", "ms/imagen"])
display(verif.round(4))

exact_f, f1_f = (pred_final == y_pru).mean(), f1_score(y_pru, pred_final, average="macro")
config = {"modelo": "modelo.tflite", "modelos_comparar": ["modelo.tflite", "modelo_q.tflite", "modelo_base.tflite"],
          "nombre": f"{nombre_final} · EuroSAT RGB (10 clases)", "clases": CLASES,
          "clases_es": [CLASES_ES[c] for c in CLASES], "tam_imagen": TAM,
          "media": 0.0, "desviacion": 1.0,   # el modelo normaliza por dentro: recibe píxeles 0–255
          "umbral": UMBRAL,
          "metricas": {"exactitud_prueba": round(float(exact_f), 4), "f1_macro_prueba": round(float(f1_f), 4),
                       **{f"exactitud_{v[2]}": round(float((v[1] == y_pru).mean()), 4) for v in candidatos.values()}}}
json.dump(config, open("modelos/config.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(config["metricas"], indent=2))

# %% [markdown]
# **Interpretación:** *(¿cuánto ganó la transferencia de aprendizaje frente a la CNN base y a qué costo en
# tamaño y latencia? ¿Vale la pena en un teléfono de gama baja? ¿Cuánto cambió la exactitud al cuantizar?)*
