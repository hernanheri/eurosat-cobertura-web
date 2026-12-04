# -*- coding: utf-8 -*-
"""Arquitecturas: CNN base (Keras y PyTorch), CNN mejorada y MobileNetV2 con transferencia de aprendizaje.
Todas reciben píxeles 0–255 de 64×64×3 y normalizan por dentro, igual que la app web y el teléfono."""
from tensorflow import keras
from tensorflow.keras import layers

TAM, N_CLASES = 64, 10


def cnn_base(canales=3):
    """3 bloques Conv(3×3)+ReLU+MaxPool (16, 32, 64) → GAP → Dropout 0.3 → softmax. 24 234 parámetros."""
    return keras.Sequential([
        layers.Input((TAM, TAM, canales)),
        layers.Conv2D(16, 3, activation="relu"), layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(2),
        layers.GlobalAveragePooling2D(), layers.Dropout(0.3),
        layers.Dense(N_CLASES, activation="softmax")], name="cnn_base")


def cnn_mejorada(canales=3):
    """2 Conv por bloque (32, 64, 128) + Conv 256, padding same, BatchNorm(momentum 0.9), GAP, Dropout 0.4."""
    def bloque(x, f):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization(momentum=0.9)(x)
            x = layers.ReLU()(x)
        return layers.MaxPooling2D(2)(x)
    ent = layers.Input((TAM, TAM, canales))
    x = ent
    for f in (32, 64, 128):
        x = bloque(x, f)
    x = layers.Conv2D(256, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    return keras.Model(ent, layers.Dense(N_CLASES, activation="softmax")(x), name="cnn_mejorada")


def con_normalizacion(cnn):
    """Agrega Rescaling(1/255) al inicio: el modelo recibe 0–255."""
    return keras.Sequential([layers.Input((TAM, TAM, 3)), layers.Rescaling(1 / 255.0), cnn], name="modelo")


def mobilenet(tam_interno=128, alfa=1.0):
    """MobileNetV2 de ImageNet congelada + cabeza nueva. Devuelve (modelo, base) para el ajuste fino."""
    base = keras.applications.MobileNetV2(input_shape=(tam_interno, tam_interno, 3), include_top=False,
                                          weights="imagenet", alpha=alfa)
    base.trainable = False
    ent = layers.Input((TAM, TAM, 3))
    x = layers.Resizing(tam_interno, tam_interno)(ent)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = layers.Dropout(0.3)(layers.GlobalAveragePooling2D()(x))
    return keras.Model(ent, layers.Dense(N_CLASES, activation="softmax")(x), name="mobilenetv2_eurosat"), base


def cnn_base_pytorch():
    """La misma CNN base en PyTorch (la última capa da logits: CrossEntropyLoss aplica softmax)."""
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(3, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, N_CLASES))
