# Mediciones

Aquí van los CSV que genera Colab (vienen dentro de `entrega_colab.zip`):

| Archivo | Celda | Contenido |
|---|---|---|
| `colab_tiempo_por_epoca.csv` | 3b | segundos por época, CPU vs GPU, Keras y PyTorch |
| `colab_modelos.csv` | 5c | exactitud, F1, parámetros y tamaño de los 3 modelos |
| `colab_latencia.csv` | 5c | latencia Keras CPU/GPU y TFLite normal/cuantizado (1.ª y siguientes) |
| `campo_resultados.csv` | 7 | predicciones sobre las imágenes de `campo/` |
| `mitigacion.csv` | 7 | F1 en imágenes de campo antes y después del aumento de color |

Las mediciones del teléfono (Galaxy S8) se toman en la app: **Ajustes → Rendimiento en este teléfono** y
**Medir tiempos con el servidor**.
