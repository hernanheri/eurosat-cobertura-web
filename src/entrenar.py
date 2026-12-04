# -*- coding: utf-8 -*-
"""Entrenamiento con Keras (tiempo por época incluido) y exportación a TensorFlow Lite."""
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras


class TiempoPorEpoca(keras.callbacks.Callback):
    def on_train_begin(self, logs=None): self.tiempos = []
    def on_epoch_begin(self, e, logs=None): self.t = time.perf_counter()
    def on_epoch_end(self, e, logs=None): self.tiempos.append(time.perf_counter() - self.t)


def entrenar(modelo, ds_ent, ds_val, epocas=15, lr=1e-3, paciencia=4, desde_epoca=0, reducir_lr=False, class_weight=None):
    """Adam + sparse_categorical_crossentropy + EarlyStopping. Devuelve (historia, segundos por época)."""
    modelo.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    reloj = TiempoPorEpoca()
    cb = [reloj, keras.callbacks.EarlyStopping(monitor="val_loss", patience=paciencia, restore_best_weights=True,
                                               start_from_epoch=desde_epoca)]
    if reducir_lr:
        cb.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5))
    h = modelo.fit(ds_ent, validation_data=ds_val, epochs=epocas, verbose=2, callbacks=cb, class_weight=class_weight)
    return h, reloj.tiempos


def exportar_tflite(modelo, ruta, cuantizar=False):
    """Exporta a .tflite; con cuantizar=True usa tf.lite.Optimize.DEFAULT (pesos en 8 bits)."""
    c = tf.lite.TFLiteConverter.from_keras_model(modelo)
    if cuantizar:
        c.optimizations = [tf.lite.Optimize.DEFAULT]
    with open(ruta, "wb") as f:
        f.write(c.convert())
    return ruta
