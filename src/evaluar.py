# -*- coding: utf-8 -*-
"""Métricas, verificación de TFLite contra el original y latencia (primera inferencia y siguientes)."""
import time

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def metricas(y_real, pred, nombres=None):
    return {"exactitud": float((pred == y_real).mean()), "f1_macro": float(f1_score(y_real, pred, average="macro")),
            "f1_por_clase": f1_score(y_real, pred, average=None).tolist(),
            "matriz": confusion_matrix(y_real, pred).tolist(),
            "reporte": classification_report(y_real, pred, target_names=nombres, digits=3)}


def con_umbral(prob, y_real, umbral):
    """Qué porcentaje responde el sistema y con qué exactitud, si debajo del umbral dice 'No concluyente'."""
    resp = prob.max(1) >= umbral
    return {"respondidas": float(resp.mean()),
            "exactitud_respondidas": float((prob.argmax(1)[resp] == y_real[resp]).mean()) if resp.any() else float("nan")}


def predecir_tflite(ruta, X):
    """Predicciones de un .tflite, con la carga + 1.ª inferencia separada del promedio de las siguientes (ms)."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite import Interpreter
    t0 = time.perf_counter()
    it = Interpreter(model_path=ruta); it.allocate_tensors()
    ent, sal = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    salidas, tiempos = [], []
    for i, x in enumerate(X.astype("float32")):
        t1 = time.perf_counter()
        it.set_tensor(ent, x[None]); it.invoke(); salidas.append(it.get_tensor(sal)[0].copy())
        tiempos.append((time.perf_counter() - (t0 if i == 0 else t1)) * 1000)
    return np.array(salidas), {"primera_ms": tiempos[0], "siguientes_ms": float(np.mean(tiempos[1:])) if len(tiempos) > 1 else None}


def verificar_tflite(ruta, X, pred_original, y_real):
    prob, t = predecir_tflite(ruta, X)
    return {"coincide": float((prob.argmax(1) == pred_original).mean()),
            "exactitud": float((prob.argmax(1) == y_real).mean()), **t}
