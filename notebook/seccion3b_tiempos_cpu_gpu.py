# -*- coding: utf-8 -*-
# Celdas para pegar en Colab DESPUÉS de la sección 3 (usa construir_cnn_base, con_normalizacion, TiempoPorEpoca,
# ds_ent, CNNBase, aumentar, Xe, ye, red_pt, cnn_base, n_param). Requiere Entorno de ejecución con GPU (T4).
# Fase 3, punto 3: tiempo de entrenamiento por época en CPU y en GPU, y facilidad de implementación.

# %% [markdown]
# ## 3b. Tiempo por época en CPU y GPU (Fase 3)
# Se entrenan 3 épocas de la misma CNN en cada dispositivo y se promedian las épocas 2 y 3 (la primera
# incluye compilar el grafo o calentar la GPU). En CPU es lento: tarda unos minutos.

# %%
EPOCAS_MEDIR = 3


def s_por_epoca_keras(dispositivo):
    with tf.device(dispositivo):
        tf.random.set_seed(SEMILLA)
        m = con_normalizacion(construir_cnn_base())
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        reloj = TiempoPorEpoca()
        m.fit(ds_ent, epochs=EPOCAS_MEDIR, verbose=0, callbacks=[reloj])
    return reloj.tiempos[0], float(np.mean(reloj.tiempos[1:]))


def s_por_epoca_torch(dev):
    torch.manual_seed(SEMILLA)
    red = CNNBase().to(dev)
    opt_m = torch.optim.Adam(red.parameters(), lr=1e-3)
    tiempos = []
    for _ in range(EPOCAS_MEDIR):
        t0 = time.perf_counter(); red.train()
        orden = torch.randperm(len(ye))
        for k in range(0, len(orden), LOTE):
            idx = orden[k:k + LOTE]
            xb, yb = aumentar(Xe[idx]).to(dev), ye[idx].to(dev)
            opt_m.zero_grad(); l = nn.CrossEntropyLoss()(red(xb), yb); l.backward(); opt_m.step()
        if dev == "cuda": torch.cuda.synchronize()
        tiempos.append(time.perf_counter() - t0)
    return tiempos[0], float(np.mean(tiempos[1:]))


hay_gpu = bool(tf.config.list_physical_devices("GPU")) and torch.cuda.is_available()
filas_t = []
for nombre_d, tf_dev, pt_dev in [("CPU", "/CPU:0", "cpu")] + ([("GPU (T4)", "/GPU:0", "cuda")] if hay_gpu else []):
    print("Midiendo en", nombre_d, "…")
    k1, k = s_por_epoca_keras(tf_dev)
    p1, p = s_por_epoca_torch(pt_dev)
    filas_t += [["Keras", nombre_d, k1, k], ["PyTorch", nombre_d, p1, p]]

tabla_tiempos = pd.DataFrame(filas_t, columns=["Framework", "Dispositivo", "1.ª época (s)", "Épocas siguientes (s/época)"])
if hay_gpu:
    for fw in ("Keras", "PyTorch"):
        cpu_ = tabla_tiempos.query("Framework == @fw and Dispositivo == 'CPU'")["Épocas siguientes (s/época)"].item()
        gpu_ = tabla_tiempos.query("Framework == @fw and Dispositivo != 'CPU'")["Épocas siguientes (s/época)"].item()
        print(f"{fw}: la GPU es {cpu_ / gpu_:.1f} veces más rápida que la CPU")
else:
    print("No hay GPU: cambia el entorno de ejecución a T4 para comparar.")
display(tabla_tiempos.round(2))
os.makedirs("mediciones", exist_ok=True)
tabla_tiempos.to_csv("mediciones/colab_tiempo_por_epoca.csv", index=False)

# %% [markdown]
# **Facilidad de implementación** (complétala con tu experiencia):
#
# | Aspecto | Keras | PyTorch |
# |---|---|---|
# | Definir la red | `Sequential` con capas | clase `nn.Module` con `forward` |
# | Ciclo de entrenamiento | `fit()` ya lo trae (épocas, validación, callbacks) | se escribe a mano (≈ 15 líneas) |
# | Formato de las imágenes | (alto, ancho, canales) | (canales, alto, ancho): hay que permutar |
# | Softmax | en la última capa | dentro de `CrossEntropyLoss` (la red da logits) |
# | Exportar al teléfono | `TFLiteConverter` directo | requiere convertir (ONNX o LiteRT Torch) |
# | Control fino | menor | mayor: cada paso es visible |
