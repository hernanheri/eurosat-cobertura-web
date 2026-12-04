# -*- coding: utf-8 -*-
# Celdas para pegar en Colab DESPUÉS de la sección 2 (usa modelo, cnn_base, entrenar_keras, ds_*, X_*, y_*,
# prob_pru, pred_pru, conf, extractor, UMBRAL, nombres). Cada "# %%" es una celda nueva.
# Fase 2, puntos 3 (para qué sirve cada componente), 5 (aciertos y errores con sus mapas),
# 6 (errores de desarrollo) y 7 (criterios de aceptación y pruebas de tolerancia).

# %% [markdown]
# ## 2b. Para qué sirve cada componente (Fase 2, punto 3)
# Se entrena la CNN base cambiando **una sola pieza** a la vez, con los mismos datos, épocas, optimizador y
# semilla. Si una pieza importa, quitarla debe bajar la exactitud o volver el entrenamiento más lento o
# inestable.

# %%
import pandas as pd
from sklearn.metrics import f1_score


def cnn_variante(filtros=(16, 32, 64), pooling=True, dropout=0.3, nombre="variante"):
    """La CNN base con una pieza cambiada (mismo orden de capas que construir_cnn_base)."""
    capas = [layers.Input((TAM, TAM, 3))]
    for f in filtros:
        capas.append(layers.Conv2D(f, (3, 3), activation="relu"))
        if pooling:
            capas.append(layers.MaxPooling2D((2, 2)))
    capas.append(layers.GlobalAveragePooling2D())
    if dropout:
        capas.append(layers.Dropout(dropout))
    capas.append(layers.Dense(N_CLASES, activation="softmax"))
    return keras.Sequential(capas, name=nombre)


# Datos de entrenamiento SIN aumento (mezclados igual, para que solo cambie el aumento)
ds_ent_sin_aumento = (tf.data.Dataset.from_tensor_slices((X_ent, y_ent))
                      .shuffle(len(y_ent), seed=SEMILLA).batch(LOTE).prefetch(tf.data.AUTOTUNE))

experimentos = [
    ("Base (referencia)", "—", None, None),
    ("Sin MaxPooling", "se quitan las 3 MaxPooling2D", cnn_variante(pooling=False, nombre="sin_pool"), None),
    ("Mitad de filtros", "8, 16 y 32 filtros en vez de 16, 32 y 64", cnn_variante(filtros=(8, 16, 32), nombre="mitad"), None),
    ("Sin Dropout", "se quita Dropout(0.3)", cnn_variante(dropout=0, nombre="sin_dropout"), None),
    ("Sin aumento de datos", "sin giros ni rotaciones", cnn_variante(nombre="sin_aumento"), ds_ent_sin_aumento),
]

filas_exp, historias_exp = [], {}
for nombre_e, cambio, cnn_e, datos_e in experimentos:
    if cnn_e is None:                                   # la base ya se entrenó en la sección 2
        m_e, h_e, t_e, n_par = modelo, hist, t_keras, cnn_base.count_params()
    else:
        tf.random.set_seed(SEMILLA)
        print(f"\n=== {nombre_e} ===")
        m_e, h_e, t_e = entrenar_keras(cnn_e, datos_ent=datos_e)
        n_par = cnn_e.count_params()
    p_e = m_e.predict(ds_pru, verbose=0).argmax(1)
    historias_exp[nombre_e] = h_e.history
    brecha = h_e.history["accuracy"][-1] - h_e.history["val_accuracy"][-1]
    filas_exp.append([nombre_e, cambio, n_par, (p_e == y_pru).mean(), f1_score(y_pru, p_e, average="macro"),
                      brecha, np.mean(t_e[1:] if len(t_e) > 1 else t_e), len(h_e.history["loss"])])

tabla_exp = pd.DataFrame(filas_exp, columns=["Experimento", "Cambio", "Parámetros", "Exactitud (prueba)",
                                             "F1 macro", "Brecha ent.−val.", "s/época", "Épocas"])
display(tabla_exp.round(4))

fig, ejes = plt.subplots(1, 2, figsize=(12, 3.8))
for nombre_e, h_e in historias_exp.items():
    ejes[0].plot(h_e["val_loss"], label=nombre_e)
    ejes[1].plot(h_e["val_accuracy"], label=nombre_e)
ejes[0].set_title("Pérdida de validación"); ejes[1].set_title("Exactitud de validación")
for a in ejes: a.set_xlabel("época"); a.grid(alpha=.3)
ejes[1].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Interpretación (escribe la tuya con tus números):**
# - *Sin MaxPooling:* … (pista: los mapas se quedan grandes, cada filtro "ve" una zona más chica y cada
#   época es más lenta).
# - *Mitad de filtros:* … (pista: menos detectores de bordes y texturas; ¿bajó mucho o poco?).
# - *Sin Dropout:* … (pista: mira la brecha entre entrenamiento y validación: sobreajuste).
# - *Sin aumento de datos:* … (pista: la red ve cada imagen siempre en la misma orientación).

# %% [markdown]
# ## Aciertos y errores con sus mapas de características (Fase 2, punto 5)
# Para 3 imágenes bien clasificadas y 3 mal clasificadas se muestra la imagen y el **promedio de los mapas
# de características** de cada bloque (zonas claras = donde los filtros se activaron más).

# %%
bien = np.where(pred_pru == y_pru)[0]
mal = np.where(pred_pru != y_pru)[0]
rng_e = np.random.default_rng(SEMILLA)
elegidas = list(rng_e.choice(bien, 3, replace=False)) + list(rng_e.choice(mal, min(3, len(mal)), replace=False))

fig, ejes = plt.subplots(len(elegidas), 4, figsize=(9, 2.3 * len(elegidas)))
for fila, i in enumerate(elegidas):
    mapas_i = extractor(X_pru[i:i + 1].astype("float32") / 255.0)
    ok = pred_pru[i] == y_pru[i]
    ejes[fila, 0].imshow(X_pru[i])
    ejes[fila, 0].set_title(f"{'ACIERTO' if ok else 'ERROR'}\nreal: {nombres[y_pru[i]]}\n"
                            f"pred: {nombres[pred_pru[i]]} ({prob_pru[i].max():.0%})",
                            fontsize=8, color="green" if ok else "red")
    for b, mp in enumerate(mapas_i):
        ejes[fila, b + 1].imshow(np.asarray(mp[0]).mean(-1), cmap="magma")
        ejes[fila, b + 1].set_title(f"bloque {b + 1} ({mp.shape[1]}×{mp.shape[2]})", fontsize=8)
    for a in ejes[fila]: a.axis("off")
plt.tight_layout(); plt.show()

# Confusiones más frecuentes, para relacionarlas con los errores de arriba
from sklearn.metrics import confusion_matrix
cm_ = confusion_matrix(y_pru, pred_pru); np.fill_diagonal(cm_, 0)
for k in np.argsort(cm_.ravel())[::-1][:5]:
    r_, p_ = divmod(k, N_CLASES); print(f"  {nombres[r_]:20s} → {nombres[p_]:20s} {cm_[r_, p_]}")

# %% [markdown]
# **¿Qué detectó la red en los errores?** *(escribe aquí: por ejemplo, en un pastizal confundido con cultivo
# anual el bloque 2 se activa en franjas que parecen surcos…)*
#
# ## Errores en el desarrollo y la implementación (Fase 2, punto 6)
#
# | Fuente de error | Cómo se detectó | Cómo se corrigió |
# |---|---|---|
# | El servidor de `tfds.load("eurosat")` no respondía | La descarga fallaba | Se usó la publicación oficial en Zenodo (mismos datos) |
# | Preprocesamiento distinto entre entrenamiento y uso | Riesgo de que la app dividiera entre 255 dos veces | `Rescaling(1/255)` dentro del modelo; la app y la API mandan 0–255. `pruebas.py` lo comprueba |
# | BatchNormalization con momentum 0.99 en la CNN mejorada | La validación se quedaba en ~7 % y EarlyStopping cortaba en la época 7 | `momentum=0.9` y `start_from_epoch=5` |
# | Diferencia entre datos públicos y de campo | Una foto desde el suelo no se parece a una imagen de satélite a 10 m/px | La app usa el mapa Sentinel-2 y recorta 640 m, la escala de EuroSAT |
# | Desbalance (2 000 a 3 000 imágenes por clase) | Conteo por clase en la sección 1 | División estratificada y F1 macro |
# | *(agrega los tuyos)* | | |

# %% [markdown]
# ## Ajustes y tolerancias (Fase 2, punto 7)
# **Criterios de aceptación del sistema** (ajústalos y justifícalos):

# %%
CRITERIOS = {
    "exactitud_min_global": 0.85,   # exactitud mínima en prueba
    "exactitud_min_clase": 0.75,    # recall mínimo de cada clase
    "confianza_min": UMBRAL,        # por debajo, "No concluyente"
    "latencia_max_ms": 100,         # por imagen en el teléfono
}


def revisar_criterios(pred, prob, y_real, latencia_ms):
    cm_c = confusion_matrix(y_real, pred, labels=range(N_CLASES))
    recall = cm_c.diagonal() / cm_c.sum(1)
    resp = prob.max(1) >= CRITERIOS["confianza_min"]
    filas = [["Exactitud global", f"{(pred == y_real).mean():.3f}", f"≥ {CRITERIOS['exactitud_min_global']}",
              (pred == y_real).mean() >= CRITERIOS["exactitud_min_global"]],
             ["Peor clase (recall)", f"{nombres[recall.argmin()]}: {recall.min():.3f}",
              f"≥ {CRITERIOS['exactitud_min_clase']}", recall.min() >= CRITERIOS["exactitud_min_clase"]],
             ["Exactitud de las que responde (umbral)", f"{(pred[resp] == y_real[resp]).mean():.3f} "
              f"({resp.mean():.0%} respondidas)", "mayor que la global", (pred[resp] == y_real[resp]).mean() >= (pred == y_real).mean()],
             ["Latencia por imagen", f"{latencia_ms:.1f} ms", f"≤ {CRITERIOS['latencia_max_ms']} ms",
              latencia_ms <= CRITERIOS["latencia_max_ms"]]]
    return pd.DataFrame(filas, columns=["Criterio", "Valor", "Meta", "¿Cumple?"])


x1 = X_pru[:1].astype("float32"); modelo.predict(x1, verbose=0)
t0 = time.perf_counter()
for _ in range(50): modelo.predict(x1, verbose=0)
lat_base = (time.perf_counter() - t0) * 1000 / 50          # en Colab; la del teléfono va en mediciones/
display(revisar_criterios(pred_pru, prob_pru, y_pru, lat_base))

# %% [markdown]
# **Pruebas de tolerancia:** a las imágenes de prueba se les aplica brillo, desenfoque, rotación y ruido en
# varios niveles. Se grafica la exactitud contra la intensidad y se marca la exactitud mínima aceptada.

# %%
from scipy import ndimage

N_TOL = min(2000, len(X_pru))                               # submuestra para que sea rápido
X_tol, y_tol = X_pru[:N_TOL].astype("float32"), y_pru[:N_TOL]

PERTURBACIONES = {
    "Brillo (× factor)": ([0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8],
                          lambda X_, v: np.clip(X_ * v, 0, 255)),
    "Desenfoque (σ en píxeles)": ([0, 0.5, 1, 1.5, 2, 3],
                                  lambda X_, v: X_ if v == 0 else ndimage.gaussian_filter(X_, sigma=(0, v, v, 0))),
    "Rotación (grados)": ([0, 10, 20, 30, 45, 60, 90],
                          lambda X_, v: X_ if v == 0 else ndimage.rotate(X_, v, axes=(1, 2), reshape=False, mode="reflect")),
    "Ruido gaussiano (σ, escala 0–255)": ([0, 5, 10, 20, 30, 45, 60],
                                          lambda X_, v: np.clip(X_ + np.random.default_rng(SEMILLA).normal(0, v, X_.shape), 0, 255)),
}


def pruebas_tolerancia(m, titulo="CNN base"):
    resultados_t = {}
    fig, ejes = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, (nombre_p, (niveles, f)) in zip(ejes, PERTURBACIONES.items()):
        exact_t, resp_t = [], []
        for v in niveles:
            p_t = m.predict(f(X_tol, v).astype("float32"), batch_size=256, verbose=0)
            exact_t.append((p_t.argmax(1) == y_tol).mean()); resp_t.append((p_t.max(1) >= UMBRAL).mean())
        resultados_t[nombre_p] = (niveles, exact_t, resp_t)
        a.plot(niveles, exact_t, "o-", label="exactitud")
        a.plot(niveles, resp_t, "s--", label="respondidas (≥ umbral)", alpha=.7)
        a.axhline(CRITERIOS["exactitud_min_global"], color="red", ls=":", label="mínimo aceptado")
        a.set_title(nombre_p, fontsize=10); a.set_ylim(0, 1); a.grid(alpha=.3)
    ejes[0].legend(fontsize=8); fig.suptitle(f"Tolerancia · {titulo}"); plt.tight_layout(); plt.show()

    filas_t = []
    for nombre_p, (niveles, exact_t, _) in resultados_t.items():
        ok = [v for v, e in zip(niveles, exact_t) if e >= CRITERIOS["exactitud_min_global"]]
        filas_t.append([nombre_p, f"{min(exact_t):.3f}", ", ".join(str(v) for v in ok) or "ninguno"])
    display(pd.DataFrame(filas_t, columns=["Perturbación", "Peor exactitud", "Niveles que cumplen el mínimo"]))
    return resultados_t


# Ejemplo visual de cada perturbación en su nivel más fuerte
fig, ejes = plt.subplots(1, 5, figsize=(12, 2.6))
ejes[0].imshow(X_tol[0].astype("uint8")); ejes[0].set_title("original", fontsize=9)
for a, (nombre_p, (niveles, f)) in zip(ejes[1:], PERTURBACIONES.items()):
    a.imshow(f(X_tol[:1], niveles[-1])[0].astype("uint8")); a.set_title(f"{nombre_p.split(' (')[0]} {niveles[-1]}", fontsize=9)
for a in ejes: a.axis("off")
plt.tight_layout(); plt.show()

tolerancia_base = pruebas_tolerancia(modelo, "CNN base")

# %% [markdown]
# **Hasta qué nivel cumple el modelo** *(escribe aquí: por ejemplo, tolera brillo de 0.8 a 1.2 y ruido hasta
# σ = 10; la rotación de 90° no le afecta porque se entrenó con rotaciones de 90°, pero 45° sí, porque las
# esquinas se rellenan por reflexión…)*. Relación con el campo: las imágenes del mapa Sentinel-2 cloudless
# vienen corregidas de brillo, pero un dron o una cámara fija sí tendrían cambios de iluminación y desenfoque.
