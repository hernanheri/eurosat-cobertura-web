# App web · Cobertura del suelo con IA (EuroSAT) · contenedor para Render o local
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Primero las dependencias (se reutiliza la capa si solo cambia el código)
COPY requirements.txt .
RUN pip install -r requirements.txt

# Código, interfaz, modelos .tflite y ejemplos
COPY app.py historial.py ./
COPY static ./static
COPY modelos ./modelos
COPY ejemplos ./ejemplos

# Usuario sin privilegios
RUN useradd --create-home app && mkdir -p /app/datos && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/info')" || exit 1

# Render asigna el puerto en la variable PORT
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
