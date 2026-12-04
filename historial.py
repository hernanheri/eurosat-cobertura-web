# -*- coding: utf-8 -*-
"""Historial de diagnósticos que envían los teléfonos (nodo de niebla).

Se guarda en SQLite (un solo archivo, sin servidor de base de datos). Cada diagnóstico trae un `id`
que genera el teléfono: si la app reenvía lo mismo (envío diferido después de estar sin red), no se duplica.
"""
import os
import pathlib
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

CARPETA_DATOS = pathlib.Path(os.environ.get("CARPETA_DATOS", pathlib.Path(__file__).resolve().parent / "datos"))
ARCHIVO = CARPETA_DATOS / "historial.db"

CAMPOS = ["id", "recibido", "fecha", "dispositivo", "parcela", "clase", "clase_es", "probabilidad",
          "concluyente", "modelo", "ms", "origen", "lat", "lon"]

_candado = threading.Lock()


def _conexion() -> sqlite3.Connection:
    CARPETA_DATOS.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(ARCHIVO)
    c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS resultados (
        id TEXT PRIMARY KEY, recibido TEXT NOT NULL, fecha TEXT NOT NULL, dispositivo TEXT, parcela TEXT,
        clase TEXT NOT NULL, clase_es TEXT, probabilidad REAL, concluyente INTEGER, modelo TEXT, ms REAL,
        origen TEXT, lat REAL, lon REAL)""")
    c.execute("CREATE INDEX IF NOT EXISTS i_fecha ON resultados(fecha)")
    return c


def guardar(registros: list[dict]) -> tuple[int, int]:
    """Guarda los diagnósticos; devuelve (nuevos, repetidos). Los repetidos (mismo id) se ignoran."""
    ahora = datetime.now(timezone.utc).isoformat(timespec="seconds")
    nuevos = 0
    with _candado, _conexion() as c:
        for r in registros:
            fila = {k: r.get(k) for k in CAMPOS}
            fila["id"] = str(fila["id"] or uuid.uuid4())
            fila["recibido"] = ahora
            fila["fecha"] = fila["fecha"] or ahora
            fila["concluyente"] = None if fila["concluyente"] is None else int(bool(fila["concluyente"]))
            cur = c.execute(f"INSERT OR IGNORE INTO resultados ({','.join(CAMPOS)}) "
                            f"VALUES ({','.join('?' * len(CAMPOS))})", [fila[k] for k in CAMPOS])
            nuevos += cur.rowcount
    return nuevos, len(registros) - nuevos


def listar(parcela: str | None = None, dispositivo: str | None = None, desde: str | None = None,
           hasta: str | None = None, limite: int = 500) -> list[dict]:
    """Diagnósticos del más reciente al más antiguo, con filtros opcionales (fechas en formato AAAA-MM-DD)."""
    donde, args = [], []
    if parcela:
        donde.append("parcela LIKE ?"); args.append(f"%{parcela}%")
    if dispositivo:
        donde.append("dispositivo = ?"); args.append(dispositivo)
    if desde:
        donde.append("substr(fecha, 1, 10) >= ?"); args.append(desde)
    if hasta:
        donde.append("substr(fecha, 1, 10) <= ?"); args.append(hasta)
    sql = "SELECT * FROM resultados" + (" WHERE " + " AND ".join(donde) if donde else "")
    sql += " ORDER BY fecha DESC LIMIT ?"
    with _candado, _conexion() as c:
        filas = [dict(f) for f in c.execute(sql, args + [limite])]
    for f in filas:
        f["concluyente"] = None if f["concluyente"] is None else bool(f["concluyente"])
    return filas


def borrar_todo() -> int:
    with _candado, _conexion() as c:
        return c.execute("DELETE FROM resultados").rowcount
