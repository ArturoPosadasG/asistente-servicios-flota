"""Interfaz web (Streamlit) del asistente de servicios y flota.
Modo API: usa la API Flask (Streamlit -> Flask -> agente). Modo integrado: si la API no está disponible
(por ejemplo, en Streamlit Community Cloud), carga el agente directamente en la aplicación."""
import os, time, uuid
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:5000")
st.set_page_config(page_title="Asistente de servicios y flota", page_icon="🚌", layout="wide")

# Estado de la sesión (se conserva entre interacciones) 
st.session_state.setdefault("sesion", str(uuid.uuid4())[:8])
st.session_state.setdefault("mensajes", [])
st.session_state.setdefault("tiempos", [])

@st.cache_data(ttl=30)
def api_disponible():
    try:
        return requests.get(f"{API_URL}/health", timeout=3).json()
    except requests.exceptions.RequestException:
        return None

@st.cache_resource(show_spinner="Cargando modelos (solo la primera vez)...")
def cargar_agente_local():
    import logica_ia                      # carga clasificador, ResNet50 y base de servicios una sola vez
    return logica_ia

SALUD = api_disponible()
MODO = "API Flask" if SALUD else "integrado"

def consultar(mensaje, imagen=None):
    """Envía el mensaje (y la foto) al agente y regresa (resultado, error) sin romper la interfaz."""
    try:
        if MODO == "API Flask":
            if imagen is None:
                r = requests.post(f"{API_URL}/chat", json={"mensaje": mensaje, "sesion": st.session_state.sesion}, timeout=30)
            else:
                r = requests.post(f"{API_URL}/predict", files={"file": (imagen.name, imagen.getvalue(), imagen.type)},
                                  data={"mensaje": mensaje, "sesion": st.session_state.sesion}, timeout=60)
            datos = r.json()
            return (datos, None) if r.ok else (None, datos.get("error", "Error desconocido"))
        logica = cargar_agente_local()
        return logica.agente.ejecutar(mensaje, imagen.getvalue() if imagen else None, st.session_state.sesion), None
    except requests.exceptions.RequestException:
        return None, "El servicio de IA no está disponible en este momento. Intenta de nuevo en unos minutos."
    except Exception as e:
        return None, f"No se pudo procesar la solicitud ({type(e).__name__})."

def nivel_confianza(c):
    if c is None:
        return None
    if c >= 0.85:
        return f"🟢 Confianza alta ({c:.0%})"
    if c >= 0.60:
        return f"🟡 Confianza media ({c:.0%})"
    return f"🔴 Confianza baja ({c:.0%}): el asistente no afirma el tipo de unidad"

def agregar_turno(mensaje, imagen=None):
    st.session_state.mensajes.append({"rol": "user", "texto": mensaje or "📷 Foto enviada",
                                      "imagen": imagen.getvalue() if imagen else None})
    inicio = time.time()
    resultado, err = consultar(mensaje, imagen)
    st.session_state.tiempos.append(round((time.time() - inicio) * 1000))
    st.session_state.mensajes.append({"rol": "assistant", "texto": err or resultado["respuesta"],
                                      "detalle": None if err else resultado, "error": bool(err)})

# Barra lateral
with st.sidebar:
    st.header("🚌 Asistente de flota")
    if SALUD:
        st.success(f"Modo {MODO} · en línea")
    else:
        st.info(f"Modo {MODO}: el agente corre dentro de la aplicación")
    st.subheader("Preguntas de ejemplo")
    for ejemplo in ["¿Cuántos servicios tuvo el cliente 101 en septiembre?",
                    "¿Cuántas unidades sin clima tenemos?",
                    "¿Cuál es la división con más unidades?",
                    "¿Cuántos operadores trabajaron el 15/08/2026?"]:
        if st.button(ejemplo, use_container_width=True):
            agregar_turno(ejemplo)
    if st.button("🗑️ Nueva conversación", use_container_width=True):
        st.session_state.mensajes, st.session_state.sesion = [], str(uuid.uuid4())[:8]
        st.rerun()
    st.divider()
    st.caption("🔒 **Privacidad:** los datos están anonimizados (clientes, unidades y operadores aparecen como "
               "códigos). No subas fotos con placas, números económicos o personas visibles.")
    st.caption("Las respuestas se calculan con la base de servicios de abril a septiembre de 2026 (plaza Monterrey).")

st.title("Asistente inteligente de servicios y flota")
st.caption("Consulta servicios, operadores y flota en lenguaje natural, o envía la foto de una unidad para identificarla.")
tab_chat, tab_metricas, tab_info = st.tabs(["💬 Asistente", "📊 Monitoreo", "ℹ️ Acerca de"])

# Pestaña 1: conversación 
with tab_chat:
    with st.expander("📷 Identificar una unidad con una foto"):
        foto = st.file_uploader("Foto JPG o PNG (máx. 5 MB)", type=["jpg", "jpeg", "png"])
        texto_foto = st.text_input("Pregunta opcional sobre la foto", placeholder="¿Qué unidad es esta?")
        if foto is not None and st.button("Enviar foto", type="primary"):
            agregar_turno(texto_foto, foto)

    for m in st.session_state.mensajes:
        with st.chat_message(m["rol"]):
            if m.get("imagen"):
                st.image(m["imagen"], width=220)
            st.write(m["texto"])
            d = m.get("detalle")
            if d:
                if nivel_confianza(d.get("confianza_imagen")):
                    st.caption(nivel_confianza(d["confianza_imagen"]))
                with st.expander("¿Cómo decidió el agente?"):
                    st.write(f"**Acción:** {d['accion']} · **Razón:** {d['razon']}")
                    st.write(f"**Intención:** {d['intencion']} · **Puntaje del texto:** {d['puntaje_texto']} · "
                             f"**Tiempo:** {d['tiempo_ms']} ms")
                    if d.get("probabilidades"):
                        st.bar_chart(d["probabilidades"], horizontal=True)

    pregunta = st.chat_input("Escribe tu pregunta (por ejemplo: ¿cuántas Sprinter tenemos?)")
    if pregunta:
        agregar_turno(pregunta)
        st.rerun()

#  Pestaña 2: monitoreo 
with tab_metricas:
    if MODO == "API Flask":
        try:
            st.json(requests.get(f"{API_URL}/metrics", timeout=5).json())
        except requests.exceptions.RequestException:
            st.warning("No se pudieron obtener las métricas de la API.")
    t = st.session_state.tiempos
    c1, c2, c3 = st.columns(3)
    c1.metric("Consultas en esta sesión", len(t))
    c2.metric("Tiempo promedio", f"{sum(t) / len(t):.0f} ms" if t else "—")
    c3.metric("Errores", sum(m.get("error", False) for m in st.session_state.mensajes))

# Pestaña 3: información 
with tab_info:
    st.markdown("""
**Cómo funciona:** el mensaje llega al **agente inteligente híbrido**, que lo interpreta con el **clasificador de
intenciones** (BoW + SVM lineal), extrae los datos de la pregunta y decide qué hacer: consultar la base de servicios,
analizar la foto con **ResNet50** (transferencia de aprendizaje, entrenada con fotos de la flota), pedir un dato
faltante o indicar que la pregunta está fuera de su alcance.

**Limitaciones:** la base cubre abril a septiembre de 2026 en Monterrey; el modelo visual distingue Sprinter,
camión de personal y otro vehículo, y funciona mejor con fotos de frente y la unidad completa. Si la confianza es
menor a 60%, el asistente no afirma el tipo de unidad.

Proyecto final · Desarrollo de aplicaciones con inteligencia artificial · Universidad Tecmilenio
""")
