"""API REST (Flask) del asistente de servicios y flota.
Expone el agente inteligente para que la interfaz web (o cualquier otro cliente) lo use."""
import logging, time
from flask import Flask, request, jsonify
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename
import io

logging.basicConfig(filename="api.log", level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Los modelos y la base se cargan UNA vez al iniciar el servidor
from logica_ia import agente, CLASES, servicios, flota

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024          # imágenes de máximo 5 MB
PERMITIDAS = {"jpg", "jpeg", "png"}

# ---------- Métricas en memoria (monitoreo básico) ----------
METRICAS = {"solicitudes": 0, "errores_4xx": 0, "errores_5xx": 0, "latencias_ms": [],
            "acciones": {}, "inicio": time.time()}

def registrar(respuesta, inicio):
    METRICAS["latencias_ms"].append(round((time.time() - inicio) * 1000, 1))
    METRICAS["acciones"][respuesta["accion"]] = METRICAS["acciones"].get(respuesta["accion"], 0) + 1
    logging.info("accion=%s intencion=%s tiempo_ms=%s", respuesta["accion"], respuesta["intencion"],
                 METRICAS["latencias_ms"][-1])

def error(mensaje, codigo):
    METRICAS["errores_4xx" if codigo < 500 else "errores_5xx"] += 1
    logging.warning("error %s: %s", codigo, mensaje)
    return jsonify({"error": mensaje}), codigo

def percentil(valores, p):
    if not valores:
        return None
    ordenados = sorted(valores)
    return ordenados[int(round(p / 100 * (len(ordenados) - 1)))]

@app.before_request
def contar():
    if request.path not in ("/health", "/metrics", "/"):
        METRICAS["solicitudes"] += 1

# ---------- Endpoints ----------
@app.get("/")
def inicio():
    return jsonify({"servicio": "API del asistente de servicios y flota",
                    "endpoints": {"GET /health": "estado del servicio", "GET /metrics": "métricas de monitoreo",
                                  "POST /chat": "pregunta de texto (JSON: mensaje, sesion)",
                                  "POST /predict": "foto de una unidad (archivo 'file', opcional: mensaje, sesion)"}})

@app.get("/health")
def health():
    return jsonify({"estado": "ok", "modelo_visual": "ResNet50 (3 clases)", "clases": CLASES,
                    "servicios": len(servicios), "unidades": len(flota)})

@app.get("/metrics")
def metrics():
    lat = METRICAS["latencias_ms"]
    total = max(METRICAS["solicitudes"], 1)
    fallback = METRICAS["acciones"].get("fallback", 0)
    return jsonify({"solicitudes": METRICAS["solicitudes"], "errores_4xx": METRICAS["errores_4xx"],
                    "errores_5xx": METRICAS["errores_5xx"],
                    "tasa_error": round((METRICAS["errores_4xx"] + METRICAS["errores_5xx"]) / total, 3),
                    "latencia_p50_ms": percentil(lat, 50), "latencia_p95_ms": percentil(lat, 95),
                    "porcentaje_fallback": round(fallback / max(len(lat), 1), 3),
                    "acciones": METRICAS["acciones"], "tiempo_activo_s": round(time.time() - METRICAS["inicio"])})

@app.post("/chat")
def chat():
    inicio_t = time.time()
    datos = request.get_json(silent=True) or {}
    mensaje = str(datos.get("mensaje", "")).strip()
    if not mensaje:
        return error("Falta el campo 'mensaje' o está vacío", 400)
    if len(mensaje) > 500:
        return error("El mensaje es demasiado largo (máximo 500 caracteres)", 400)
    try:
        respuesta = agente.ejecutar(mensaje, sesion=str(datos.get("sesion", "default")))
    except Exception:
        logging.exception("Fallo en /chat")
        return error("Error interno al procesar el mensaje", 500)
    registrar(respuesta, inicio_t)
    return jsonify(respuesta)

@app.post("/predict")
def predict():
    inicio_t = time.time()
    archivo = request.files.get("file")
    if archivo is None or archivo.filename == "":
        return error("No se recibió ninguna imagen (campo 'file')", 400)
    nombre = secure_filename(archivo.filename)
    if "." not in nombre or nombre.rsplit(".", 1)[1].lower() not in PERMITIDAS:
        return error("Formato no permitido: usa JPG, JPEG o PNG", 400)
    imagen_bytes = archivo.read()
    try:
        Image.open(io.BytesIO(imagen_bytes)).verify()          # confirma que de verdad es una imagen
    except (UnidentifiedImageError, OSError):
        return error("El archivo no es una imagen válida", 400)
    mensaje = request.form.get("mensaje", "")
    try:
        respuesta = agente.ejecutar(mensaje, imagen_bytes=imagen_bytes, sesion=request.form.get("sesion", "default"))
    except Exception:
        logging.exception("Fallo en /predict")
        return error("Error interno al analizar la imagen", 500)
    registrar(respuesta, inicio_t)
    return jsonify(respuesta)

@app.errorhandler(413)
def demasiado_grande(_):
    return error("La imagen supera el tamaño máximo de 5 MB", 413)

@app.errorhandler(404)
def no_encontrado(_):
    return error("Ruta no encontrada", 404)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
