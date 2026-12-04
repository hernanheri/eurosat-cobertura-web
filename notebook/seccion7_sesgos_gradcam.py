# -*- coding: utf-8 -*-
# Celdas para pegar en Colab AL FINAL (después de la 6). Usan modelo, modelo_final, pred_pru, pred_final,
# nombre_final, ds_*, X_*, y_*, entrenar_keras, construir_cnn_base, preparar, aumento, CLASES, CLASES_ES,
# nombres, UMBRAL, CRITERIOS (2b), config (5c).
# Fase 7: sesgos por clase y por condición, mitigación medida antes y después, Grad-CAM y tarjeta del modelo.

# %% [markdown]
# ## 7. Sesgos, mitigación y transparencia (Fase 7)
# ### Imágenes de campo de la región
# 14 recortes Sentinel-2 de la Huasteca de 640 m × 640 m (la misma escala que EuroSAT), tomados del mapa que
# usa la app. Las etiquetas son una propuesta por interpretación visual: verifíquenlas en `etiquetas.csv`.

# %%
import csv, io, zipfile, subprocess
if not os.path.isdir("repo_web"):
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/hernanheri/eurosat-cobertura-web", "repo_web"], check=True)
filas_campo = list(csv.DictReader(open("repo_web/campo/etiquetas.csv", encoding="utf-8")))
X_campo = np.stack([np.asarray(Image.open("repo_web/campo/" + f["archivo"]).convert("RGB").resize((TAM, TAM)))
                    for f in filas_campo])
y_campo = np.array([CLASES.index(f["clase"]) for f in filas_campo])
print(len(y_campo), "imágenes de campo:", dict(zip(*np.unique([CLASES_ES[f["clase"]] for f in filas_campo], return_counts=True))))

fig, ejes = plt.subplots(2, 7, figsize=(14, 4.4))
for a, x_, f in zip(ejes.ravel(), X_campo, filas_campo):
    a.imshow(x_); a.set_title(CLASES_ES[f["clase"]], fontsize=8); a.axis("off")
plt.suptitle("Imágenes de campo (Sentinel-2 cloudless 2025, EOX)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### Desempeño por clase y por condición (público contra campo)

# %%
prob_campo = modelo_final.predict(X_campo.astype("float32"), verbose=0)
pred_campo = prob_campo.argmax(1)
tabla_campo = pd.DataFrame({
    "archivo": [f["archivo"] for f in filas_campo], "lugar": [f["lugar"] for f in filas_campo],
    "real": [nombres[k] for k in y_campo], "predicha": [nombres[k] for k in pred_campo],
    "probabilidad": prob_campo.max(1).round(3),
    "diagnóstico": [nombres[k] if p >= UMBRAL else "No concluyente" for k, p in zip(pred_campo, prob_campo.max(1))],
    "correcta": pred_campo == y_campo})
display(tabla_campo)
tabla_campo.to_csv("mediciones/campo_resultados.csv", index=False)

condicion = pd.DataFrame([
    ["Público (EuroSAT, prueba)", len(y_pru), (pred_final == y_pru).mean(), f1_score(y_pru, pred_final, average="macro"),
     (modelo_final.predict(ds_pru, verbose=0).max(1) >= UMBRAL).mean()],
    ["Campo (Huasteca, mapa de la app)", len(y_campo), (pred_campo == y_campo).mean(),
     f1_score(y_campo, pred_campo, average="macro", labels=np.unique(y_campo)), (prob_campo.max(1) >= UMBRAL).mean()],
], columns=["Condición", "Imágenes", "Exactitud", "F1 macro (clases presentes)", "Respondidas (≥ umbral)"])
display(condicion.round(3))

# Brillo y color: ¿se parecen las imágenes del mapa a las de EuroSAT?
med_eu, med_ca = X_ent.reshape(-1, 3).mean(0), X_campo.reshape(-1, 3).mean(0)
print("Media R, G, B  EuroSAT:", med_eu.round(1), "| campo:", med_ca.round(1))

f1_clase_final = f1_score(y_pru, pred_final, average=None)
orden = np.argsort(f1_clase_final)
plt.figure(figsize=(7, 3.8))
plt.barh([nombres[i] for i in orden], f1_clase_final[orden],
         color=["#E45756" if v < CRITERIOS["exactitud_min_clase"] + .1 else "#4C78A8" for v in f1_clase_final[orden]])
plt.xlim(0, 1); plt.xlabel("F1 en prueba"); plt.title(f"F1 por clase · {nombre_final}"); plt.tight_layout(); plt.show()

# %% [markdown]
# **¿A quién perjudican los errores?** *(escribe aquí: qué clases fallan más, qué pasa con las imágenes de campo
# y qué productores o usos se verían afectados; por ejemplo, confundir caña con maíz, o un potrero con selva.)*
#
# ### Mitigación: aumento de color dirigido, medido antes y después
# El mapa de la app (mosaico EOX, corregido de atmósfera) tiene otros colores que EuroSAT (nivel L1C, con más
# azul por la atmósfera). Estrategia: entrenar la misma CNN con **aumento de brillo, contraste, saturación y
# tono**, para que dependa menos del color exacto y más de la textura. Se compara con la misma CNN sin ese aumento.

# %%
def aumento_color(lote):
    lote = aumento(lote)                                      # giros y rotaciones de siempre
    x = tf.cast(lote, tf.float32) / 255.0
    x = tf.image.random_brightness(x, 0.25)
    x = tf.image.random_contrast(x, 0.6, 1.4)
    x = tf.image.random_saturation(x, 0.5, 1.6)
    x = tf.image.random_hue(x, 0.06)
    # cambio de balance por canal (simula otra corrección atmosférica): sobre todo el azul
    x = x * tf.random.uniform([tf.shape(x)[0], 1, 1, 3], [0.85, 0.85, 0.5], [1.15, 1.15, 1.2])
    return tf.clip_by_value(x, 0, 1) * 255.0


ds_ent_color = (tf.data.Dataset.from_tensor_slices((X_ent, y_ent)).shuffle(len(y_ent), seed=SEMILLA).batch(LOTE)
                .map(lambda a, b: (aumento_color(a), b), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE))
tf.random.set_seed(SEMILLA)
modelo_color, hist_color, _ = entrenar_keras(construir_cnn_base(), datos_ent=ds_ent_color)

filas_m = []
for etiqueta_m, m_ in (("Antes: CNN base", modelo), ("Después: CNN base + aumento de color", modelo_color)):
    p_pub, p_cam = m_.predict(ds_pru, verbose=0).argmax(1), m_.predict(X_campo.astype("float32"), verbose=0).argmax(1)
    filas_m.append([etiqueta_m, (p_pub == y_pru).mean(), f1_score(y_pru, p_pub, average="macro"), (p_cam == y_campo).mean(),
                    *f1_score(y_pru, p_pub, average=None)[orden[:3]]])
mitigacion = pd.DataFrame(filas_m, columns=["Modelo", "Exactitud público", "F1 público", "Exactitud campo",
                                            *[f"F1 {nombres[i]}" for i in orden[:3]]])
display(mitigacion.round(3))
mitigacion.to_csv("mediciones/mitigacion.csv", index=False)

# %% [markdown]
# **Efecto de la mitigación:** *(¿subió la exactitud en campo? ¿cuánto costó en el conjunto público? Con solo
# 14 imágenes de campo, una diferencia de 1 o 2 imágenes no es concluyente: dilo. Si ayuda, aplica el mismo
# aumento al modelo final.)* Otra mitigación ya aplicada: el **umbral** de "No concluyente".
#
# ### Transparencia: Grad-CAM
# Grad-CAM marca qué zonas de la imagen empujaron a la red hacia la clase que eligió (rojo = más influencia),
# usando los gradientes de la última capa convolucional.

# %%
def capas_en_orden(m):
    salida = []
    for capa in m.layers:
        if isinstance(capa, keras.Sequential): salida += capas_en_orden(capa)
        elif not isinstance(capa, keras.layers.InputLayer): salida.append(capa)
    return salida


def gradcam(m, img):
    """Mapa Grad-CAM (64×64, 0–1) y clase predicha. Funciona con la CNN base, la mejorada y MobileNetV2."""
    capas = capas_en_orden(m)
    x = tf.convert_to_tensor(img[None].astype("float32"))
    with tf.GradientTape() as cinta:
        h, A = x, None
        for capa in capas:
            h = capa(h, training=False)
            if len(h.shape) == 4: A = h                       # el último mapa de características antes del pooling
        clase = int(tf.argmax(h[0]))
        puntaje = h[:, clase]
    g = cinta.gradient(puntaje, A)
    pesos = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(A * pesos, -1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return tf.image.resize(cam[..., None], (TAM, TAM)).numpy()[..., 0], clase


def mostrar_gradcam(m, X_, y_, indices, titulo):
    fig, ejes = plt.subplots(2, len(indices), figsize=(2.1 * len(indices), 4.6))
    for c_, i in enumerate(indices):
        cam, k = gradcam(m, X_[i])
        ejes[0, c_].imshow(X_[i].astype("uint8"))
        ejes[0, c_].set_title(f"real: {nombres[y_[i]]}\npred: {nombres[k]}", fontsize=7,
                              color="green" if k == y_[i] else "red")
        ejes[1, c_].imshow(X_[i].astype("uint8")); ejes[1, c_].imshow(cam, cmap="jet", alpha=.45)
        for a in ejes[:, c_]: a.axis("off")
    fig.suptitle(titulo); plt.tight_layout(); plt.show()


bien_f, mal_f = np.where(pred_final == y_pru)[0], np.where(pred_final != y_pru)[0]
rng_g = np.random.default_rng(SEMILLA)
mostrar_gradcam(modelo_final, X_pru, y_pru, list(rng_g.choice(bien_f, 4, replace=False)) +
                list(rng_g.choice(mal_f, min(4, len(mal_f)), replace=False)), f"Grad-CAM · {nombre_final} · aciertos y errores")
mostrar_gradcam(modelo_final, X_campo, y_campo, list(range(min(8, len(y_campo)))), "Grad-CAM · imágenes de campo")

# %% [markdown]
# **Interpretación:** *(¿en los aciertos la red mira la textura correcta, por ejemplo el río o los surcos? ¿En
# los errores se fija en otra cosa, como un camino o el borde?)*
#
# ### Tarjeta del modelo (model card)

# %%
from sklearn.metrics import precision_recall_fscore_support
pr, rc, f1c, sop = precision_recall_fscore_support(y_pru, pred_final, labels=range(N_CLASES))
filas_md = "\n".join(f"| {nombres[i]} | {pr[i]:.3f} | {rc[i]:.3f} | {f1c[i]:.3f} | {sop[i]} |" for i in range(N_CLASES))
tam_tfl = os.path.getsize("modelos/modelo.tflite") / 1024
tam_q = os.path.getsize("modelos/modelo_q.tflite") / 1024
tarjeta = f"""# Tarjeta del modelo · {nombre_final} · EuroSAT RGB

**Responsables:** [nombres de la pareja] · TecNM · Proyecto integrador, agosto–diciembre 2026.
**Versión:** {time.strftime('%Y-%m-%d')} · archivos `modelo.tflite` ({tam_tfl:.0f} KB) y `modelo_q.tflite` ({tam_q:.0f} KB).

## Uso previsto
Estimar la cobertura del suelo que domina en un recuadro de 640 m × 640 m de una imagen Sentinel-2 (10 m/px):
apoyo para mapear parcelas de cultivo, pastizal, bosque y agua en la Huasteca Potosina, con revisión humana.

## Usos no recomendados
- Decidir apoyos, seguros, multas o derechos sobre una parcela sin verificación en campo.
- Fotos tomadas desde el suelo o con dron a baja altura (otra escala).
- Parcelas menores al recuadro de 640 m: el modelo da la cobertura dominante, no la de la parcela.
- Identificar el cultivo específico (maíz, caña, cítricos): las clases son generales.

## Datos
EuroSAT (Helber et al., 2019, licencia MIT): 27 000 imágenes de 34 países europeos, 10 clases, 64 × 64 px.
División estratificada 70/15/15 (semilla 202). Aumento: giros y rotaciones de 90°.

## Arquitectura y entrada
{nombre_final}, {modelo_final.count_params():,} parámetros. Entrada: 64 × 64 × 3, píxeles 0–255 (normaliza por dentro).
Umbral de confianza: {UMBRAL} (por debajo responde "No concluyente").

## Métricas en prueba ({len(y_pru)} imágenes)
Exactitud {(pred_final == y_pru).mean():.3f} · F1 macro {f1_score(y_pru, pred_final, average='macro'):.3f}

| Clase | Precisión | Recall | F1 | Imágenes |
|---|---|---|---|---|
{filas_md}

## Desempeño en campo
{len(y_campo)} imágenes de la Huasteca (mapa Sentinel-2 cloudless de la app): exactitud {(pred_campo == y_campo).mean():.3f};
responde (≥ umbral) en {(prob_campo.max(1) >= UMBRAL).mean():.0%} de ellas.

## Rendimiento
Ver `mediciones/`: latencia en Colab (CPU, GPU, TFLite), en el teléfono y en la app web por la red local.

## Limitaciones y riesgos
- Sesgo geográfico: entrenado con Europa; los cultivos y la vegetación de la Huasteca se ven distintos.
- Diferencia de color entre EuroSAT (L1C) y el mapa de la app (mosaico corregido): baja la exactitud en campo.
- Clases cerradas: algo fuera de las 10 clases se asigna a la más parecida.
- Etiquetas de campo propuestas por interpretación visual, pocas imágenes (resultado orientativo).

## Privacidad
La imagen se clasifica en el teléfono y no se envía. Al servidor solo van el diagnóstico, la parcela escrita por
el usuario y, si se usó el mapa, las coordenadas redondeadas a 4 decimales (~10 m).
"""
open("modelos/TARJETA_MODELO.md", "w", encoding="utf-8").write(tarjeta)
from IPython.display import Markdown
display(Markdown(tarjeta))

# %% [markdown]
# ### Descargar todo

# %%
with zipfile.ZipFile("entrega_colab.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for carpeta in ("modelos", "mediciones"):
        for f in sorted(os.listdir(carpeta)):
            z.write(os.path.join(carpeta, f))
print("entrega_colab.zip:", os.path.getsize("entrega_colab.zip") // 1024, "KB")
try:
    from google.colab import files
    files.download("entrega_colab.zip")
except ImportError:
    pass
