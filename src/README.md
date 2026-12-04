# src/: módulos reutilizables

El notebook de Colab tiene el código paso a paso. Aquí está el mismo código separado en módulos, para
reutilizarlo sin copiar celdas (Fase 3, punto 5):

| Módulo | Qué tiene |
|---|---|
| `datos.py` | descargar y cargar EuroSAT RGB, división estratificada 70/15/15, `tf.data` con aumento |
| `modelo.py` | CNN base (Keras y PyTorch), CNN mejorada, MobileNetV2 con transferencia |
| `entrenar.py` | entrenamiento con EarlyStopping y tiempo por época, exportación a TFLite |
| `evaluar.py` | métricas, umbral, verificación de TFLite contra el original y latencia |

Ejemplo en Colab:

```python
!git clone -q https://github.com/hernanheri/eurosat-cobertura-web repo_web
import sys; sys.path.insert(0, "repo_web")
from src import datos, modelo, entrenar, evaluar
X, y, clases, _ = datos.cargar(datos.descargar())
(Xe, ye), (Xv, yv), (Xp, yp) = datos.dividir(X, y)
m = modelo.con_normalizacion(modelo.cnn_base())
entrenar.entrenar(m, datos.preparar(Xe, ye, True), datos.preparar(Xv, yv))
print(evaluar.metricas(yp, m.predict(Xp).argmax(1), clases)["reporte"])
```
