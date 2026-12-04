# -*- coding: utf-8 -*-
"""Carga de EuroSAT RGB, división estratificada 70/15/15 y tf.data con aumento (igual que el notebook)."""
import os
import pathlib
import subprocess

import numpy as np
from PIL import Image

SEMILLA, TAM, LOTE = 202, 64, 64
URL_RGB = "https://zenodo.org/api/records/7711810/files/EuroSAT_RGB.zip/content"
CLASES_ES = {"AnnualCrop": "Cultivo anual", "Forest": "Bosque", "HerbaceousVegetation": "Vegetación herbácea",
             "Highway": "Carretera", "Industrial": "Industrial", "Pasture": "Pastizal",
             "PermanentCrop": "Cultivo permanente", "Residential": "Residencial", "River": "Río", "SeaLake": "Mar o lago"}


def descargar(carpeta="EuroSAT_RGB"):
    """Descarga y descomprime EuroSAT RGB de Zenodo (~95 MB) si no está."""
    if not os.path.isdir(carpeta):
        subprocess.run(["wget", "-q", "-O", "EuroSAT_RGB.zip", URL_RGB], check=True)
        subprocess.run(["unzip", "-q", "EuroSAT_RGB.zip"], check=True)
    return pathlib.Path(carpeta)


def cargar(carpeta="EuroSAT_RGB"):
    """Devuelve X (uint8, N×64×64×3), y (int), la lista de clases y las rutas."""
    carpeta = pathlib.Path(carpeta)
    clases = sorted(p.name for p in carpeta.iterdir() if p.is_dir())
    rutas, y = [], []
    for i, c in enumerate(clases):
        for f in sorted((carpeta / c).glob("*.jpg")):
            rutas.append(f); y.append(i)
    X = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in rutas])
    return X, np.array(y), clases, rutas


def dividir(X, y, semilla=SEMILLA):
    """70 % entrenamiento, 15 % validación, 15 % prueba, estratificado (sin fuga de datos)."""
    from sklearn.model_selection import train_test_split
    X_ent, X_tmp, y_ent, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=semilla)
    X_val, X_pru, y_val, y_pru = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=semilla)
    return (X_ent, y_ent), (X_val, y_val), (X_pru, y_pru)


def aumento(lote):
    """Giros y rotaciones de 90°: una imagen vista desde arriba no tiene 'arriba'."""
    import tensorflow as tf
    lote = tf.image.random_flip_left_right(lote)
    lote = tf.image.random_flip_up_down(lote)
    return tf.image.rot90(lote, k=tf.random.uniform([], 0, 4, dtype=tf.int32))


def preparar(X, y, entrenar=False, lote=LOTE, semilla=SEMILLA):
    """tf.data por lotes; mezcla y aumento solo en entrenamiento."""
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if entrenar:
        ds = ds.shuffle(len(y), seed=semilla)
    ds = ds.batch(lote)
    if entrenar:
        ds = ds.map(lambda a, b: (aumento(a), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
