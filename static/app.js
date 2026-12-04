"use strict";
// Página de la app web EuroSAT. Sin librerías: solo fetch, canvas y DOM.

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const el = (tag, attrs = {}, ...hijos) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "style") e.style.cssText = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const h of hijos.flat()) if (h != null) e.append(h.nodeType ? h : document.createTextNode(h));
  return e;
};
const pct = (p, d = 1) => (p * 100).toFixed(d) + " %";

let INFO = null;            // /api/info
let archivoActual = null;   // File de la pestaña Clasificar
let ejemplosTodos = [];

// ---------------------------------------------------------------- API
async function api(ruta, datos) {
  const r = await fetch(ruta, datos ? { method: "POST", body: datos } : {});
  const j = await r.json().catch(() => ({ error: `Error ${r.status}` }));
  if (!r.ok) throw new Error(j.error || j.detail || `Error ${r.status}`);
  return j;
}

function aviso(texto, error = false) {
  const a = $("#aviso");
  if (!texto) return a.classList.add("oculto");
  a.textContent = texto;
  a.className = "aviso" + (error ? " error" : "");
}

// ---------------------------------------------------------------- pestañas
$$(".pestanas button").forEach(b => b.addEventListener("click", () => {
  $$(".pestanas button").forEach(x => x.classList.toggle("activa", x === b));
  $$(".pestana").forEach(p => p.classList.toggle("activa", p.id === "p-" + b.dataset.pestana));
  if (b.dataset.pestana === "historial") cargarHistorial();
}));

// ---------------------------------------------------------------- información de los modelos
async function cargarInfo() {
  INFO = await api("/api/info");
  const { rgb, ms } = INFO.perfiles;
  for (const p of [rgb, ms]) {
    const e = $("#estado-" + p.clave);
    e.textContent = p.titulo + (p.listo ? " · listo" : " · sin modelo");
    e.className = "pastilla " + (p.listo ? "ok" : "mal");
    e.title = p.error || p.nombre || "";
  }
  if (!rgb.listo && !ms.listo) {
    aviso("No hay modelos cargados. Copia en la carpeta modelos/ los archivos que genera el notebook " +
          "(config.json, modelo.tflite, modelo_q.tflite y, para el multiespectral, config_ms.json y modelo_ms.tflite) " +
          "y pulsa \"Volver a leer la carpeta modelos/\" en la pestaña Sobre los modelos.", true);
  } else if (!ms.listo) {
    aviso("El modelo multiespectral todavía no está en modelos/ (" + ms.error + "). " +
          "Ejecuta la sección 6 del notebook y copia config_ms.json y modelo_ms.tflite.");
  } else aviso(null);

  const base = rgb.listo ? rgb : ms;
  $("#umbral").value = base.umbral ?? 0.7;
  $("#txt-umbral").textContent = Number($("#umbral").value).toFixed(2);
  pintarModelos();
  llenarSelectLote();
}

function pintarModelos() {
  const caja = $("#datos-modelos"); caja.innerHTML = "";
  for (const p of Object.values(INFO.perfiles)) {
    const dl = el("dl", { class: "datos" });
    const fila = (t, v) => dl.append(el("dt", {}, t), el("dd", {}, v));
    if (p.listo) {
      fila("Nombre", p.nombre || "—");
      fila("Entrada", `${p.tam_imagen}×${p.tam_imagen} · ${p.bandas.join(", ")}${p.ndvi ? ", NDVI" : ""}`);
      fila("Umbral", String(p.umbral));
      fila("Archivos", p.modelos.map(m => `${m.nombre} (${m.kb} KB)`).join(" · "));
      if (p.metricas) for (const [k, v] of Object.entries(p.metricas)) fila(k, typeof v === "number" ? String(v) : JSON.stringify(v));
    } else fila("Estado", p.error);
    caja.append(el("div", { class: "bloque-modelo" },
      el("h4", {}, p.titulo, el("span", { class: "etiqueta " + (p.listo ? "ok" : "mal") }, p.listo ? "cargado" : "falta")), dl));
  }
  const clases = (INFO.perfiles.rgb.clases.length ? INFO.perfiles.rgb : INFO.perfiles.ms).clases;
  $("#leyenda-clases").replaceChildren(...clases.map(c =>
    el("li", {}, el("i", { style: `background:${c.color}` }), c.clase_es)));
}

$("#btn-recargar").addEventListener("click", async () => {
  try { INFO = await api("/api/recargar", new FormData()); await cargarInfo(); }
  catch (e) { aviso(e.message, true); }
});

// ---------------------------------------------------------------- CLASIFICAR
$("#umbral").addEventListener("input", e => {
  $("#txt-umbral").textContent = Number(e.target.value).toFixed(2);
});
$("#umbral").addEventListener("change", () => archivoActual && clasificar(archivoActual));
$("#recortar").addEventListener("change", () => archivoActual && clasificar(archivoActual));

const zona = $("#zona");
$("#archivo").addEventListener("change", e => e.target.files[0] && clasificar(e.target.files[0]));
zona.addEventListener("dragover", e => { e.preventDefault(); zona.classList.add("encima"); });
zona.addEventListener("dragleave", () => zona.classList.remove("encima"));
zona.addEventListener("drop", e => {
  e.preventDefault(); zona.classList.remove("encima");
  if (e.dataTransfer.files[0]) clasificar(e.dataTransfer.files[0]);
});
document.addEventListener("paste", e => {
  const f = [...(e.clipboardData?.files || [])].find(f => f.type.startsWith("image/"));
  if (f && $("#p-clasificar").classList.contains("activa")) clasificar(f);
});

async function cargarEjemplos() {
  ejemplosTodos = await api("/api/ejemplos");
  pintarEjemplos("rgb");
}
function pintarEjemplos(tipo) {
  $$("#filtro-ejemplos button").forEach(b => b.classList.toggle("activo", b.dataset.tipo === tipo));
  const lista = ejemplosTodos.filter(e => e.multiespectral === (tipo === "ms"));
  const clases = Object.fromEntries((INFO?.perfiles.rgb.clases.length ? INFO.perfiles.rgb : INFO.perfiles.ms).clases
    .map(c => [c.clase, c.clase_es]));
  $("#ejemplos").replaceChildren(...lista.map(ej => {
    // Los .tif no se pueden mostrar en el navegador: se usa la vista previa .png con el mismo nombre
    const img = ej.multiespectral ? ej.url.replace(/\.tiff?$/i, ".vista.png") : ej.url;
    return el("button", {
      class: "ejemplo", title: clases[ej.clase] || ej.clase, onclick: async ev => {
        $$(".ejemplo").forEach(b => b.classList.remove("elegido")); ev.currentTarget.classList.add("elegido");
        const blob = await (await fetch(ej.url)).blob();
        clasificar(new File([blob], ej.archivo, { type: blob.type }));
      }
    }, el("img", { src: img, alt: "", loading: "lazy" }), el("span", {}, clases[ej.clase] || ej.clase));
  }));
  if (!lista.length) $("#ejemplos").append(el("p", { class: "nota" }, "No hay ejemplos de este tipo en la carpeta ejemplos/."));
}
$$("#filtro-ejemplos button").forEach(b => b.addEventListener("click", () => pintarEjemplos(b.dataset.tipo)));

async function clasificar(archivo) {
  archivoActual = archivo;
  const fd = new FormData();
  fd.append("archivo", archivo);
  fd.append("umbral", $("#umbral").value);
  fd.append("recortar", $("#recortar").checked);
  const tarjeta = $("#resultado").parentElement;
  tarjeta.classList.add("cargando");
  try {
    const r = await api("/api/clasificar", fd);
    aviso(INFO.perfiles.ms.listo || !INFO.perfiles.rgb.listo ? null : $("#aviso").textContent);
    pintarResultado(r, archivo);
  } catch (e) {
    aviso(e.message, true);
  } finally {
    tarjeta.classList.remove("cargando");
  }
}

function pintarResultado(r, archivo) {
  $("#vacio").classList.add("oculto");
  $("#resultado").classList.remove("oculto");

  // Vistas: la imagen, lo que ve la red y (si es multiespectral) el NDVI
  const vistas = $("#vistas"); vistas.innerHTML = "";
  const src = r.vista || URL.createObjectURL(archivo);
  const img = el("img", { src, alt: "Imagen elegida" });
  vistas.append(el("figure", {}, img, el("figcaption", {}, r.multiespectral ? "Color verdadero (B4, B3, B2)" :
    `Tu imagen (${r.tam_original.join("×")})`)));
  const lienzo = el("canvas", { width: 64, height: 64 });
  vistas.append(el("figure", {}, lienzo, el("figcaption", {}, "Lo que ve la red (64 × 64)")));
  img.onload = () => {
    const c = lienzo.getContext("2d"), w = img.naturalWidth, h = img.naturalHeight;
    const l = $("#recortar").checked ? Math.min(w, h) : null;
    if (l) c.drawImage(img, (w - l) / 2, (h - l) / 2, l, l, 0, 0, 64, 64); else c.drawImage(img, 0, 0, 64, 64);
  };
  if (r.ndvi) vistas.append(el("figure", {}, el("img", { src: r.ndvi, alt: "NDVI" }),
    el("figcaption", {}, `NDVI (B8 − B4) / (B8 + B4) · promedio ${r.ndvi_medio}`)));

  const clases = Object.fromEntries((INFO.perfiles[r.resultados[0].perfil].clases).map(c => [c.clase, c.clase_es]));
  const real = $("#real");
  if (r.clase_real) {
    real.classList.remove("oculto");
    real.replaceChildren("Clase real según el nombre del archivo: ", el("b", {}, clases[r.clase_real] || r.clase_real));
  } else real.classList.add("oculto");

  // Una tarjeta por perfil (RGB y, con GeoTIFF, multiespectral)
  $("#tarjetas-perfil").replaceChildren(...r.resultados.map(res => tarjetaPerfil(res, r.clase_real)));

  const ac = $("#acuerdo");
  if (r.coinciden === null) ac.classList.add("oculto");
  else {
    ac.classList.remove("oculto");
    ac.classList.toggle("distinto", !r.coinciden);
    ac.textContent = r.coinciden ? "Los modelos RGB y multiespectral coinciden en la clase."
      : "Los modelos RGB y multiespectral dan clases distintas: revisa las probabilidades y el NDVI.";
  }

  ultimoRgb = r.resultados.find(x => x.perfil === "rgb") || r.resultados[0];
  ultimoArchivo = archivo.name;
  $("#txt-guardado").textContent = "";
  $("#btn-guardar-historial").disabled = false;

  // Botones para comparar normal contra cuantizado
  const acc = $("#acciones-comparar"); acc.innerHTML = ""; $("#comparacion").innerHTML = "";
  for (const res of r.resultados) {
    const p = INFO.perfiles[res.perfil];
    if (p.modelos.length > 1)
      acc.append(el("button", { class: "secundario", onclick: () => comparar(res.perfil) },
        `Comparar normal y cuantizado (${p.titulo})`));
  }
}

function tarjetaPerfil(res, real) {
  let est;
  if (!res.concluyente) est = el("span", { class: "etiqueta duda" }, "no concluyente");
  else if (real) est = el("span", { class: "etiqueta " + (res.clase === real ? "ok" : "mal") }, res.clase === real ? "acierto" : "error");
  const color = res.concluyente ? res.color : "#C9CEC8";
  const barras = el("ol", { class: "barras" }, res.probabilidades.map(p =>
    el("li", {}, el("span", {}, p.clase_es),
      el("div", { class: "pista" }, el("div", { style: `width:${(p.p * 100).toFixed(1)}%;background:${p.color}` })),
      el("span", { class: "pct" }, pct(p.p)))));
  return el("div", { class: "perfil" + (res.concluyente ? "" : " no-concluyente") },
    el("div", { class: "titulo" }, el("span", {}, res.titulo), el("span", {}, `${res.ms} ms`)),
    el("div", { class: "veredicto" },
      el("span", { class: "chip", style: `background:${color}` }),
      el("div", {},
        el("div", { class: "clase" }, res.concluyente ? res.clase_es : "No concluyente", est),
        el("div", { class: "sub" }, res.concluyente ? `Confianza ${pct(res.confianza)}`
          : `La más probable es ${res.clase_es} (${pct(res.confianza)}), por debajo del umbral ${res.umbral}`))),
    el("div", { class: "medidor" },
      el("div", { class: "relleno", style: `width:${res.confianza * 100}%;background:${color}` }),
      el("div", { class: "marca-umbral", style: `left:${res.umbral * 100}%`, title: `umbral ${res.umbral}` })),
    el("div", { class: "medidor-texto" }, el("span", {}, "0"), el("span", {}, `umbral ${res.umbral}`), el("span", {}, "1")),
    barras);
}

async function comparar(perfil) {
  const fd = new FormData();
  fd.append("archivo", archivoActual); fd.append("perfil", perfil); fd.append("umbral", $("#umbral").value);
  try {
    const r = await api("/api/comparar", fd);
    $("#comparacion").replaceChildren(el("div", { class: "comparacion" },
      el("h3", {}, `Normal contra cuantizado · ${INFO.perfiles[perfil].titulo}`),
      el("table", { class: "tabla" },
        el("thead", {}, el("tr", {}, ["Archivo", "Tamaño", "Clase", "Confianza", "Tiempo"].map((t, i) =>
          el("th", { class: i > 0 && i !== 2 ? "num" : "" }, t)))),
        el("tbody", {}, r.resultados.map(x => el("tr", {},
          el("td", {}, x.modelo), el("td", { class: "num" }, `${x.kb} KB`),
          el("td", {}, el("span", { class: "punto", style: `background:${x.color}` }), x.clase_es),
          el("td", { class: "num" }, pct(x.confianza, 2)), el("td", { class: "num" }, `${x.ms} ms`))))),
      el("p", { class: "nota" }, r.coinciden ? "Los dos modelos predicen la misma clase." :
        "Los modelos predicen clases distintas para esta imagen.")));
  } catch (e) { aviso(e.message, true); }
}

// ---------------------------------------------------------------- EVALUAR
let filasLote = [];
function llenarSelectLote() {
  const p = INFO.perfiles[$("#lote-perfil").value];
  $("#lote-modelo").replaceChildren(...p.modelos.map(m => el("option", { value: m.nombre }, m.nombre)));
  $("#lote-modelo").disabled = !p.modelos.length;
}
$("#lote-perfil").addEventListener("change", llenarSelectLote);
$("#archivos-lote").addEventListener("change", e => evaluarLote([...e.target.files]));
$("#carpeta-lote").addEventListener("change", e => evaluarLote([...e.target.files]));

async function evaluarLote(archivos) {
  const perfil = $("#lote-perfil").value;
  const validos = archivos.filter(f => perfil === "ms" ? /\.tiff?$/i.test(f.name) : /\.(jpe?g|png|webp|tiff?)$/i.test(f.name));
  if (!validos.length) return aviso(perfil === "ms" ? "Elige archivos .tif de 13 bandas (EuroSAT_MS)." : "Elige imágenes JPG o PNG.", true);
  const LOTE = 100;                      // se envían en partes para no saturar el servidor
  filasLote = []; let evals = [];
  const info = $("#info-lote");
  try {
    for (let i = 0; i < validos.length; i += LOTE) {
      info.textContent = `Clasificando ${Math.min(i + LOTE, validos.length)} de ${validos.length}…`;
      const fd = new FormData();
      validos.slice(i, i + LOTE).forEach(f => fd.append("archivos", f, f.webkitRelativePath || f.name));
      fd.append("perfil", perfil); fd.append("umbral", $("#umbral").value);
      if ($("#lote-modelo").value) fd.append("modelo", $("#lote-modelo").value);
      const r = await api("/api/lote", fd);
      filasLote.push(...r.resultados);
      info.textContent = `${filasLote.length} imágenes · ${r.modelo} · ${r.ms_por_imagen} ms por imagen`;
    }
    aviso(null);
  } catch (e) { aviso(e.message, true); info.textContent = ""; }
  pintarLote(perfil);
}

function pintarLote(perfil) {
  const p = INFO.perfiles[perfil];
  const tbody = $("#tabla-lote tbody");
  tbody.replaceChildren(...filasLote.map(f => f.error
    ? el("tr", {}, el("td", {}, f.archivo), el("td", { colspan: 4, class: "nota" }, f.error))
    : el("tr", {},
      el("td", {}, f.archivo), el("td", {}, f.clase_real_es || "—"),
      el("td", {}, el("span", { class: "punto", style: `background:${f.color}` }), f.clase_es),
      el("td", { class: "num" }, pct(f.confianza)),
      el("td", {}, !f.concluyente ? el("span", { class: "etiqueta duda" }, "no concluyente")
        : f.acierto === undefined ? "—" : el("span", { class: "etiqueta " + (f.acierto ? "ok" : "mal") }, f.acierto ? "acierto" : "error")))));
  $("#tabla-lote").classList.toggle("oculto", !filasLote.length);
  $("#titulo-detalle").classList.toggle("oculto", !filasLote.length);
  $("#btn-csv").disabled = !filasLote.length;

  // Evaluación de todo el conjunto (se recalcula en el navegador al juntar las partes)
  const con = filasLote.filter(f => f.clase_real);
  if (!con.length) return $("#eval").classList.add("oculto");
  $("#eval").classList.remove("oculto");
  const clases = p.clases.map(c => c.clase), n = clases.length;
  const cm = Array.from({ length: n }, () => Array(n).fill(0));
  con.forEach(f => cm[clases.indexOf(f.clase_real)][clases.indexOf(f.clase)]++);
  const tot = con.length, aciertos = con.filter(f => f.acierto).length;
  const resp = con.filter(f => f.concluyente), aciertosResp = resp.filter(f => f.acierto).length;
  const filasClase = [];
  let sumaF1 = 0, presentes = 0;
  for (let i = 0; i < n; i++) {
    const fila = cm[i].reduce((a, b) => a + b, 0); if (!fila) continue;
    const colm = cm.reduce((a, r) => a + r[i], 0), tp = cm[i][i];
    const pr = colm ? tp / colm : 0, re = tp / fila, f1 = pr + re ? 2 * pr * re / (pr + re) : 0;
    sumaF1 += f1; presentes++;
    filasClase.push({ c: p.clases[i], fila, pr, re, f1 });
  }
  const kpi = (v, t) => el("div", { class: "kpi" }, el("div", { class: "v" }, v), el("div", { class: "t" }, t));
  $("#kpis").replaceChildren(
    kpi(pct(aciertos / tot), `Exactitud (${aciertos} de ${tot})`),
    kpi((sumaF1 / presentes).toFixed(3), "F1 macro"),
    kpi(pct(resp.length / tot), `Responde con umbral ${$("#umbral").value}`),
    kpi(resp.length ? pct(aciertosResp / resp.length) : "—", "Exactitud en las que responde"));
  $("#tabla-clases").replaceChildren(
    el("thead", {}, el("tr", {}, ["Clase", "n", "Precisión", "Recall", "F1"].map((t, i) => el("th", { class: i ? "num" : "" }, t)))),
    el("tbody", {}, filasClase.sort((a, b) => a.f1 - b.f1).map(x => el("tr", {},
      el("td", {}, el("span", { class: "punto", style: `background:${x.c.color}` }), x.c.clase_es),
      el("td", { class: "num" }, x.fila), el("td", { class: "num" }, x.pr.toFixed(3)),
      el("td", { class: "num" }, x.re.toFixed(3)),
      el("td", { class: "num", style: x.f1 < 0.85 ? "color:var(--rojo);font-weight:600" : "" }, x.f1.toFixed(3))))));
  const maxFuera = Math.max(1, ...cm.flatMap((r, i) => r.filter((_, j) => j !== i)));
  const maxFila = Math.max(1, ...cm.map(r => r.reduce((a, b) => a + b, 0)));
  $("#matriz").replaceChildren(
    el("thead", {}, el("tr", {}, el("th"), p.clases.map(c => el("th", { class: "col" }, c.clase_es)))),
    el("tbody", {}, cm.map((r, i) => el("tr", {}, el("th", { class: "fila" }, p.clases[i].clase_es),
      r.map((v, j) => {
        const a = i === j ? v / maxFila : v / maxFuera;
        const fondo = !v ? "#F6F7F4" : i === j ? `rgba(31,107,58,${0.15 + 0.75 * a})` : `rgba(184,58,58,${0.12 + 0.7 * a})`;
        return el("td", { style: `background:${fondo};color:${a > 0.55 && v ? "#fff" : "inherit"}` }, v || "");
      })))));
}

$("#btn-csv").addEventListener("click", () => {
  const esc = s => `"${String(s ?? "").replace(/"/g, '""')}"`;
  const lineas = [["archivo", "clase_real", "clase_predicha", "clase_predicha_es", "confianza", "concluyente", "acierto"].join(",")];
  filasLote.filter(f => !f.error).forEach(f => lineas.push([esc(f.archivo), f.clase_real || "", f.clase, esc(f.clase_es),
    f.confianza, f.concluyente, f.acierto ?? ""].join(",")));
  const a = el("a", { href: URL.createObjectURL(new Blob(["﻿" + lineas.join("\n")], { type: "text/csv" })),
    download: `evaluacion_${$("#lote-perfil").value}.csv` });
  a.click();
});

// ---------------------------------------------------------------- MOSAICO
let mosaicoArchivo = null, mosaicoImg = null, mosaicoRes = null;
const lienzo = $("#lienzo");
$("#archivo-mosaico").addEventListener("change", async e => {
  const f = e.target.files[0]; if (!f) return;
  mosaicoArchivo = f; mosaicoRes = null; $("#resumen-mosaico").innerHTML = "";
  $("#btn-mosaico").disabled = false;
  if (/\.tiff?$/i.test(f.name)) {           // el navegador no muestra .tif: se clasifica de una vez
    $("#mosaico-perfil").value = INFO.perfiles.ms.listo ? "ms" : "rgb";
    return clasificarMosaico();
  }
  mosaicoImg = await cargarImagen(URL.createObjectURL(f));
  dibujarMosaico();
});
const cargarImagen = src => new Promise((ok, mal) => { const i = new Image(); i.onload = () => ok(i); i.onerror = mal; i.src = src; });

$("#btn-mosaico").addEventListener("click", clasificarMosaico);
["opacidad", "rejilla"].forEach(id => $("#" + id).addEventListener("input", dibujarMosaico));

async function clasificarMosaico() {
  const fd = new FormData();
  fd.append("archivo", mosaicoArchivo); fd.append("tam_celda", $("#tam-celda").value);
  fd.append("perfil", $("#mosaico-perfil").value); fd.append("umbral", $("#umbral").value);
  const b = $("#btn-mosaico"); b.disabled = true; b.textContent = "Clasificando…";
  try {
    mosaicoRes = await api("/api/mosaico", fd);
    if (mosaicoRes.vista) mosaicoImg = await cargarImagen(mosaicoRes.vista);
    aviso(null); dibujarMosaico(); pintarResumenMosaico();
  } catch (e) { aviso(e.message, true); }
  finally { b.disabled = false; b.textContent = "Clasificar celdas"; }
}

function dibujarMosaico() {
  if (!mosaicoImg) return;
  $("#vacio-mosaico").classList.add("oculto");
  const r = mosaicoRes;
  const W = r ? r.ancho : mosaicoImg.naturalWidth, H = r ? r.alto : mosaicoImg.naturalHeight;
  const esc = Math.min(1, 1600 / Math.max(W, H));
  lienzo.width = Math.round(W * esc); lienzo.height = Math.round(H * esc);
  const c = lienzo.getContext("2d");
  c.imageSmoothingEnabled = mosaicoImg.naturalWidth >= W;
  c.drawImage(mosaicoImg, 0, 0, lienzo.width, lienzo.height);
  if (!r) return;
  const colores = INFO.perfiles[r.perfil].clases.map(x => x.color);
  const t = r.tam_celda * esc;
  c.globalAlpha = Number($("#opacidad").value);
  for (let f = 0; f < r.filas; f++) for (let k = 0; k < r.columnas; k++) {
    c.fillStyle = r.confianza[f][k] >= r.umbral ? colores[r.clases[f][k]] : "rgba(255,255,255,0.0)";
    if (r.confianza[f][k] < r.umbral) { c.fillStyle = "#FFFFFF"; c.globalAlpha = Number($("#opacidad").value) * 0.35; }
    c.fillRect(k * t, f * t, t, t);
    c.globalAlpha = Number($("#opacidad").value);
  }
  c.globalAlpha = 1;
  if ($("#rejilla").checked) {
    c.strokeStyle = "rgba(255,255,255,.55)"; c.lineWidth = 1; c.beginPath();
    for (let k = 0; k <= r.columnas; k++) { c.moveTo(k * t + .5, 0); c.lineTo(k * t + .5, r.filas * t); }
    for (let f = 0; f <= r.filas; f++) { c.moveTo(0, f * t + .5); c.lineTo(r.columnas * t, f * t + .5); }
    c.stroke();
  }
}

function pintarResumenMosaico() {
  const r = mosaicoRes;
  $("#resumen-mosaico").replaceChildren(
    el("h3", { style: "margin-top:0" }, `${r.columnas * r.filas} celdas · ${r.columnas}×${r.filas}`),
    ...r.resumen.map(x => el("div", { class: "fila" }, el("i", { style: `background:${x.color}` }), el("span", {}, x.clase_es),
      el("b", {}, `${x.porcentaje} %`))),
    r.no_concluyentes ? el("div", { class: "fila" }, el("i", { style: "background:#fff;border:1px solid #ccc" }),
      el("span", {}, "No concluyente"), el("b", {}, `${r.porcentaje_no_concluyente} %`)) : null,
    el("p", { class: "pie" }, `${INFO.perfiles[r.perfil].titulo} · ${r.modelo} · umbral ${r.umbral} · ${r.ms} ms en total. ` +
      "Pasa el ratón sobre una celda para ver su clase."));
}

lienzo.addEventListener("mousemove", e => {
  const tip = $("#tooltip"), r = mosaicoRes;
  if (!r) return tip.classList.add("oculto");
  const caja = lienzo.getBoundingClientRect();
  const x = (e.clientX - caja.left) / caja.width * r.ancho, y = (e.clientY - caja.top) / caja.height * r.alto;
  const k = Math.floor(x / r.tam_celda), f = Math.floor(y / r.tam_celda);
  if (k >= r.columnas || f >= r.filas) return tip.classList.add("oculto");
  const c = INFO.perfiles[r.perfil].clases[r.clases[f][k]], conf = r.confianza[f][k];
  tip.textContent = `${conf >= r.umbral ? c.clase_es : "No concluyente (" + c.clase_es + ")"} · ${pct(conf)}`;
  tip.style.left = (e.clientX - caja.left) + "px"; tip.style.top = (e.clientY - caja.top) + "px";
  tip.classList.remove("oculto");
});
lienzo.addEventListener("mouseleave", () => $("#tooltip").classList.add("oculto"));

// ---------------------------------------------------------------- historial (POST/GET /resultados)
let ultimoRgb = null, ultimoArchivo = null, filasHistorial = [];

$("#btn-guardar-historial").addEventListener("click", async () => {
  if (!ultimoRgb) return;
  const d = {
    id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now()), fecha: new Date().toISOString(),
    dispositivo: "web", parcela: $("#parcela-web").value.trim() || null, clase: ultimoRgb.clase,
    clase_es: ultimoRgb.clase_es, probabilidad: ultimoRgb.confianza, concluyente: ultimoRgb.concluyente,
    modelo: ultimoRgb.modelo, ms: ultimoRgb.ms, origen: ultimoArchivo,
  };
  try {
    const r = await fetch("/resultados", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(d) });
    if (!r.ok) throw new Error((await r.json()).error || `Error ${r.status}`);
    $("#txt-guardado").textContent = "Guardado en el historial.";
    $("#btn-guardar-historial").disabled = true;
  } catch (e) { aviso(e.message, true); }
});

const fechaLocal = iso => {
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString("es-MX", { dateStyle: "short", timeStyle: "short" });
};

async function cargarHistorial() {
  const q = new URLSearchParams();
  for (const [k, id] of [["parcela", "#h-parcela"], ["dispositivo", "#h-dispositivo"], ["desde", "#h-desde"], ["hasta", "#h-hasta"]])
    if ($(id).value) q.set(k, $(id).value);
  let r;
  try { r = await api("/resultados?" + q); } catch (e) { return aviso(e.message, true); }
  filasHistorial = r.resultados;

  const sel = $("#h-dispositivo"), actual = sel.value;
  const disp = new Set([...[...sel.options].map(o => o.value).filter(Boolean), ...r.dispositivos]);
  sel.replaceChildren(el("option", { value: "" }, "todos"), ...[...disp].sort().map(d => el("option", { value: d }, d)));
  sel.value = actual;

  const dudosos = r.resultados.filter(f => f.concluyente === false).length;
  $("#h-kpis").replaceChildren(
    ...[[r.total, "diagnósticos"], [r.dispositivos.length, "teléfonos"], [r.parcelas.length, "parcelas"],
      [r.total ? pct(dudosos / r.total, 0) : "—", "no concluyentes"]]
      .map(([v, t]) => el("div", { class: "kpi" }, el("div", { class: "v" }, String(v)), el("div", { class: "t" }, t))));

  const colores = Object.fromEntries((INFO?.perfiles.rgb.clases || []).map(c => [c.clase_es, c.color]));
  const res = Object.entries(r.resumen).sort((a, b) => b[1] - a[1]);
  $("#h-resumen").replaceChildren(...res.map(([k, n]) => el("li", {}, el("span", {}, k),
    el("div", { class: "pista" }, el("div", { style: `width:${(n / r.total * 100).toFixed(1)}%;background:${colores[k] || "#C9CEC8"}` })),
    el("span", { class: "pct" }, String(n)))));

  const porParcela = {};
  for (const f of r.resultados) {
    const p = f.parcela || "(sin parcela)", dx = f.concluyente === false ? "No concluyente" : f.clase_es;
    (porParcela[p] ||= {}); porParcela[p][dx] = (porParcela[p][dx] || 0) + 1;
  }
  $("#h-parcelas").replaceChildren(
    el("thead", {}, el("tr", {}, el("th", {}, "Parcela"), el("th", {}, "Diagnóstico más frecuente"), el("th", { class: "num" }, "n"))),
    el("tbody", {}, Object.entries(porParcela).map(([p, c]) => {
      const n = Object.values(c).reduce((a, b) => a + b, 0), top = Object.entries(c).sort((a, b) => b[1] - a[1])[0];
      return el("tr", {}, el("td", {}, p), el("td", {}, `${top[0]} (${top[1]} de ${n})`), el("td", { class: "num" }, String(n)));
    })));

  $("#h-tabla tbody").replaceChildren(...r.resultados.map(f => el("tr", {},
    el("td", {}, fechaLocal(f.fecha)), el("td", {}, f.dispositivo || "—"), el("td", {}, f.parcela || "—"),
    el("td", {}, f.concluyente === false ? el("span", { class: "dudoso" }, `No concluyente (${f.clase_es || f.clase})`)
      : el("span", {}, el("span", { class: "punto", style: `background:${colores[f.clase_es] || "#999"}` }), f.clase_es || f.clase)),
    el("td", { class: "num" }, pct(f.probabilidad)), el("td", {}, f.modelo || "—"),
    el("td", { class: "num" }, f.ms != null ? f.ms.toFixed(1) : "—"), el("td", {}, f.origen || "—"))));
  $("#h-vacio").classList.toggle("oculto", r.total > 0);
  $("#h-csv").disabled = !r.total;
}

$("#h-actualizar").addEventListener("click", cargarHistorial);
for (const id of ["#h-dispositivo", "#h-desde", "#h-hasta"]) $(id).addEventListener("change", cargarHistorial);
$("#h-parcela").addEventListener("input", () => { clearTimeout(cargarHistorial.t); cargarHistorial.t = setTimeout(cargarHistorial, 300); });
setInterval(() => { if ($("#p-historial").classList.contains("activa") && !document.hidden) cargarHistorial(); }, 10000);

$("#h-csv").addEventListener("click", () => {
  const cols = ["fecha", "dispositivo", "parcela", "clase", "clase_es", "probabilidad", "concluyente", "modelo", "ms", "origen", "lat", "lon"];
  const esc = v => v == null ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v);
  const csv = [cols.join(","), ...filasHistorial.map(f => cols.map(c => esc(f[c])).join(","))].join("\n");
  const a = el("a", { href: URL.createObjectURL(new Blob(["\ufeff" + csv], { type: "text/csv" })), download: "historial.csv" });
  a.click();
});

// ---------------------------------------------------------------- inicio
cargarInfo().then(cargarEjemplos).catch(e => aviso("No se pudo conectar con el servidor: " + e.message, true));
