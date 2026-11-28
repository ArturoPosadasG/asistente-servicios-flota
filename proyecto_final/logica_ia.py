"""Lógica de IA del asistente de servicios y flota.
Reúne el módulo de NLP, el módulo de visión y el agente inteligente híbrido.
Lo usan la API (api.py) y la interfaz web (app.py)."""
import io, os, re, time, unicodedata
import numpy as np
import pandas as pd
import joblib
import spacy
import tensorflow as tf
from nltk.stem import SnowballStemmer
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

# Archivos del proyecto (se cargan una sola vez) 
CARPETA = os.getenv("CARPETA_MODELOS", os.path.dirname(os.path.abspath(__file__)))
URL_MODELO = os.getenv("URL_MODELO", "https://github.com/ArturoPosadasG/asistente-servicios-flota/releases/download/v1.0/modelo_flota_final.keras")
RUTA_MODELO = os.path.join(CARPETA, "modelo_flota_final.keras")
if not os.path.exists(RUTA_MODELO):          # en la nube: se descarga la primera vez desde GitHub
    import urllib.request
    urllib.request.urlretrieve(URL_MODELO, RUTA_MODELO)
nlp = spacy.load("es_core_news_sm")
stemmer = SnowballStemmer("spanish")
_clf = joblib.load(os.path.join(CARPETA, "clasificador_intenciones.joblib"))
clf_final, METODO, CONSERVAR = _clf["modelo"], _clf["metodo"], set(_clf["conservar"])
modelo = tf.keras.models.load_model(RUTA_MODELO, safe_mode=False,
                                    custom_objects={"preprocess_input": preprocess_input})
CLASES = ["camion_personal", "otro_vehiculo", "sprinter"]
TAM = 224
servicios = pd.read_csv(os.path.join(CARPETA, "servicios_chatbot.csv.gz"))
servicios["Fecha"] = pd.to_datetime(servicios["Fecha inicio"], format="%d/%m/%Y")
servicios["Mes"] = servicios["Fecha"].dt.month
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
servicios["DiaSemana"] = servicios["Fecha"].dt.dayofweek.map(lambda d: DIAS[d])
flota = servicios.drop_duplicates("Unidad")[["Unidad", "Tipo de Unidad", "Modelo", "Aire Acondicionado", "División"]]

# Módulo de NLP: preprocesamiento y clasificador de intenciones 
def quitar_acentos(texto):
    return unicodedata.normalize("NFD", texto).encode("ascii", "ignore").decode("utf-8")

STOPWORDS = {quitar_acentos(p) for p in nlp.Defaults.stop_words} - CONSERVAR

def normalizar(texto):
    texto = texto.lower()
    texto = re.sub(r"\bu-?(\d{4})\b", " unidadcod ", texto)
    texto = re.sub(r"\b\d{1,2}/\d{1,2}/\d{4}\b", " fechacod ", texto)
    texto = re.sub(r"\d+", " numcod ", texto)
    texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()

def preprocesar(texto, metodo=METODO):
    palabras = []
    for token in nlp(normalizar(texto)):
        palabra = quitar_acentos(token.text)
        if palabra in STOPWORDS or len(palabra) < 2:
            continue
        palabras.append(quitar_acentos(token.lemma_.lower()) if metodo == "lema" else stemmer.stem(palabra))
    return " ".join(palabras)

def clasificar_texto(mensaje):
    puntajes = clf_final.decision_function([preprocesar(mensaje)])[0]
    i = int(np.argmax(puntajes))
    return clf_final.classes_[i], float(puntajes[i])

# Extracción de entidades 
MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
         "agosto": 8, "septiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}
TIPOS_TEXTO = {"sprinter": "SPRINTER", "camion": "CAMION", "autobus": "AUTOBUS"}

def normalizar_ent(texto):
    texto = quitar_acentos(texto.lower())
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()

def extraer_entidades(mensaje):
    t = normalizar_ent(mensaje)
    ent = {}
    if m := re.search(r"\bcliente\s+(\d+)\b", t):
        ent["cliente"] = int(m.group(1))
    if m := re.search(r"\bu\s*(\d{4})\b", t):
        ent["unidad"] = "U-" + m.group(1)
    if m := re.search(r"\b(?:division|div)\s+([a-j])\b", t):
        ent["division"] = m.group(1).upper()
    if m := re.search(r"\b(\d{1,2})\s(\d{1,2})\s(\d{4})\b", t):
        ent["fecha"] = pd.Timestamp(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        t = t.replace(m.group(0), " ")
    elif m := re.search(r"\b(\d{1,2})\s+de\s+(" + "|".join(MESES) + r")\b", t):
        ent["fecha"] = pd.Timestamp(2026, MESES[m.group(2)], int(m.group(1)))
    elif m := re.search(r"\b(" + "|".join(MESES) + r")\b", t):
        ent["mes"], ent["nombre_mes"] = MESES[m.group(1)], m.group(1)
    if m := re.search(r"\b(19|20)(\d{2})\b", t):
        anio = int(m.group(1) + m.group(2))
        if re.search(r"mayor|despues|posterior|en adelante|nuev|reciente", t):
            ent["anio"] = (">=", anio + 1 if "mayor" in t else anio)
        elif re.search(r"menor|antes|anterior|viej", t):
            ent["anio"] = ("<=", anio if "o anterior" in t else anio - 1)
        else:
            ent["anio"] = ("==", anio)
    if re.search(r"\b(sin|no tienen?|no traen?) (clima|aire)", t):
        ent["clima"] = "NO"
    elif re.search(r"\bcon (clima|aire)|\btienen? (clima|aire)", t):
        ent["clima"] = "SI"
    for palabra, tipo in TIPOS_TEXTO.items():
        if re.search(rf"\b{palabra}(s|es)?\b", t):
            ent["tipo"] = tipo
    if re.search(r"\bmenos\b", t):
        ent["orden"] = "menos"
    for agrupador in ["division", "cliente", "dia", "mes"]:
        if re.search(rf"\b{agrupador}(es|s)?\b", t):
            ent["agrupar"] = agrupador
            break
    if re.search(r"\bunidades|flota|camiones|sprinters?\b", t):
        ent["medida"] = "unidades"
    return ent

# Herramientas de consulta a la base (Pandas)
TIPOS_NOMBRE = {"CAMION": "camiones", "SPRINTER": "Sprinter", "AUTOBUS": "autobuses", "PERSONAL": "camiones de personal"}
UNO = {"CAMION": "un camión", "SPRINTER": "una Sprinter", "AUTOBUS": "un autobús"}
GRUPO = {"CAMION": ["CAMION"], "SPRINTER": ["SPRINTER"], "AUTOBUS": ["AUTOBUS"], "PERSONAL": ["CAMION", "AUTOBUS"]}

def filtro_mes(datos, ent):
    if "mes" in ent:
        return datos[datos["Mes"] == ent["mes"]], f"en {ent['nombre_mes']}"
    return datos, "de abril a septiembre"

def c_servicios_cliente(ent):
    datos = servicios[servicios["Cliente"] == ent["cliente"]]
    if datos.empty:
        return f"El cliente {ent['cliente']} no aparece en la base."
    datos, periodo = filtro_mes(datos, ent)
    tipos = ", ".join(f"{n:,} en {TIPOS_NOMBRE[t]}" for t, n in datos["Tipo de Unidad"].value_counts().items())
    return f"El cliente {ent['cliente']} tuvo {len(datos):,} servicios {periodo} ({tipos})."

def c_servicios_division(ent):
    datos = servicios[servicios["División"] == ent["division"]]
    if datos.empty:
        return f"La división {ent['division']} no aparece en la base."
    datos, periodo = filtro_mes(datos, ent)
    viajes = ", ".join(f"{t}: {n:,}" for t, n in datos["Tipo de viaje"].value_counts().items())
    return f"La división {ent['division']} realizó {len(datos):,} servicios {periodo}. {viajes}."

def c_servicios_fecha(ent):
    if "fecha" in ent:
        datos = servicios[servicios["Fecha"] == ent["fecha"]]
        if datos.empty:
            return "No hay servicios en esa fecha. La base cubre del 01/04/2026 al 30/09/2026."
        return f"El {ent['fecha']:%d/%m/%Y} ({DIAS[ent['fecha'].dayofweek]}) se realizaron {len(datos):,} servicios."
    datos = servicios[servicios["Mes"] == ent["mes"]]
    if datos.empty:
        return f"No hay servicios en {ent['nombre_mes']}. La base cubre de abril a septiembre de 2026."
    return f"En {ent['nombre_mes']} se realizaron {len(datos):,} servicios."

def c_operadores_dia(ent):
    datos = servicios[servicios["Fecha"] == ent["fecha"]]
    if datos.empty:
        return "No hay servicios en esa fecha. La base cubre del 01/04/2026 al 30/09/2026."
    lugar = ""
    if "division" in ent:
        datos, lugar = datos[datos["División"] == ent["division"]], f" en la división {ent['division']}"
    return f"El {ent['fecha']:%d/%m/%Y} trabajaron {datos['Operador'].nunique():,} operadores{lugar}."

def c_info_unidad(ent):
    u = flota[flota["Unidad"] == ent["unidad"]]
    if u.empty:
        return f"La unidad {ent['unidad']} no aparece en la base."
    u = u.iloc[0]
    clima = "con" if u["Aire Acondicionado"] == "SI" else "sin"
    n = (servicios["Unidad"] == ent["unidad"]).sum()
    return (f"La unidad {ent['unidad']} es {UNO[u['Tipo de Unidad']]} modelo {u['Modelo']}, {clima} aire "
            f"acondicionado, de la división {u['División']}. Realizó {n:,} servicios de abril a septiembre.")

def c_flota_division(ent):
    datos = flota[flota["División"] == ent["division"]]
    if datos.empty:
        return f"La división {ent['division']} no aparece en la base."
    tipos = ", ".join(f"{n} {TIPOS_NOMBRE[t]}" for t, n in datos["Tipo de Unidad"].value_counts().items())
    return f"La división {ent['division']} tiene {len(datos)} unidades: {tipos}."

def c_flota_atributos(ent):
    datos, condiciones = flota, []
    if "tipo" in ent:
        datos = datos[datos["Tipo de Unidad"].isin(GRUPO[ent["tipo"]])]
        condiciones.append(TIPOS_NOMBRE[ent["tipo"]])
    if "clima" in ent:
        datos = datos[datos["Aire Acondicionado"] == ent["clima"]]
        condiciones.append("con aire acondicionado" if ent["clima"] == "SI" else "sin aire acondicionado")
    if "anio" in ent:
        op, anio = ent["anio"]
        datos = datos[datos["Modelo"] >= anio] if op == ">=" else datos[datos["Modelo"] <= anio] if op == "<=" else datos[datos["Modelo"] == anio]
        condiciones.append({">=": f"modelo {anio} o más reciente", "<=": f"modelo {anio} o anterior", "==": f"modelo {anio}"}[op])
    if not condiciones:
        tipos = ", ".join(f"{n} {TIPOS_NOMBRE[t]}" for t, n in flota["Tipo de Unidad"].value_counts().items())
        return f"La flota de Monterrey tiene {len(flota):,} unidades: {tipos}."
    if list(ent.keys() & {"tipo", "clima", "anio"}) == ["tipo"]:
        return f"Hay {len(datos):,} {TIPOS_NOMBRE[ent['tipo']]}, el {len(datos) / len(flota):.1%} de la flota."
    if "tipo" in ent:
        total = flota["Tipo de Unidad"].isin(GRUPO[ent["tipo"]]).sum()
        referencia = f"de los {total:,} {TIPOS_NOMBRE[ent['tipo']]}" if ent["tipo"] != "SPRINTER" else f"de las {total} Sprinter"
    else:
        total, referencia = len(flota), "de la flota"
    return f"Hay {len(datos):,} unidades ({', '.join(condiciones)}), el {len(datos) / total:.1%} {referencia}."

def c_ranking(ent):
    menos = ent.get("orden") == "menos"
    agrupar = ent.get("agrupar", "division")
    columna = {"division": "División", "cliente": "Cliente", "dia": "DiaSemana", "mes": "Mes"}[agrupar]
    if ent.get("medida") == "unidades" and agrupar == "division":
        conteo, que = flota["División"].value_counts(), "unidades"
    else:
        conteo, que = servicios[columna].value_counts(), "servicios"
    conteo = conteo.sort_values(ascending=menos)
    nombre, valor = conteo.index[0], conteo.iloc[0]
    if agrupar == "mes":
        nombre = [k for k, v in MESES.items() if v == nombre][0]
    etiqueta = {"division": "la división", "cliente": "el cliente", "dia": "el día", "mes": "el mes de"}[agrupar]
    top3 = ", ".join(f"{k}: {v:,}" for k, v in conteo.head(3).items())
    return f"El que tiene {'menos' if menos else 'más'} {que} es {etiqueta} {nombre}, con {valor:,}. Primeros 3 → {top3}."

CONSULTAS = {   # intención: (dato obligatorio, herramienta). None = no requiere dato
    "servicios_cliente": ("cliente", c_servicios_cliente),
    "servicios_division": ("division", c_servicios_division),
    "servicios_fecha": (("fecha", "mes"), c_servicios_fecha),
    "operadores_dia": ("fecha", c_operadores_dia),
    "info_unidad": ("unidad", c_info_unidad),
    "flota_division": ("division", c_flota_division),
    "flota_atributos": (None, c_flota_atributos),
    "ranking": (None, c_ranking),
}

#Módulo de visión: ResNet50 con transferencia de aprendizaje
UMBRAL_IMAGEN = 0.60
TIPO_DE_CLASE = {"sprinter": "SPRINTER", "camion_personal": "PERSONAL"}

def preparar_imagen(imagen_bytes):
    """Bytes de JPG/PNG -> arreglo 224x224 sin deformar (igual que en el entrenamiento)."""
    img = np.array(Image.open(io.BytesIO(imagen_bytes)).convert("RGB"), dtype="float32")
    return tf.image.resize_with_pad(img, TAM, TAM).numpy()

def clasificar_imagen(imagen_bytes):
    prob = modelo.predict(preparar_imagen(imagen_bytes)[np.newaxis], verbose=0)[0]
    return CLASES[int(np.argmax(prob))], float(np.max(prob)), {c: round(float(p), 4) for c, p in zip(CLASES, prob)}

def analizar_imagen(imagen_bytes):
    """Herramienta visual del agente: clasifica la foto y conecta el resultado con la base de la flota."""
    clase, confianza, probabilidades = clasificar_imagen(imagen_bytes)
    if confianza < UMBRAL_IMAGEN:
        texto = (f"No estoy seguro del tipo de unidad (confianza de {confianza:.0%}). "
                 "¿Puedes enviar una foto más clara, con la unidad completa y de frente?")
        return texto, None, confianza, probabilidades
    if clase == "otro_vehiculo":
        texto = (f"La imagen no parece una unidad de la flota (otro vehículo, {confianza:.0%} de confianza). "
                 "Envía la foto de un camión de personal o de una Sprinter.")
        return texto, clase, confianza, probabilidades
    tipo = TIPO_DE_CLASE[clase]
    unidades = flota[flota["Tipo de Unidad"].isin(GRUPO[tipo])]
    n_serv = servicios["Tipo de Unidad"].isin(GRUPO[tipo]).sum()
    nombre = "una Sprinter" if tipo == "SPRINTER" else "un camión de personal"
    extra = " (camiones y autobuses)" if tipo == "PERSONAL" else ""
    texto = (f"Identifiqué {nombre} ({confianza:.0%} de confianza). La flota de Monterrey tiene "
             f"{len(unidades):,} {TIPOS_NOMBRE[tipo]}{extra}, que realizaron {n_serv:,} servicios de abril a "
             "septiembre. ¿Quieres saber cuántas tienen aire acondicionado o de qué modelo son?")
    return texto, clase, confianza, probabilidades

# Agente inteligente híbrido
RESPUESTAS = {
    "saludo": "Hola, soy el asistente de servicios y flota. Puedo responder preguntas sobre servicios por "
              "cliente, división o fecha, operadores, unidades y flota, y también identificar el tipo de "
              "unidad en una foto.",
    "despedida": "Con gusto. ¡Que tengas un excelente día!",
    "fuera_alcance": "Esa información está fuera de mi alcance (por ejemplo, costos, tarifas, personal, rutas o "
                     "ubicación en tiempo real). Puedo ayudarte con servicios, operadores, unidades, flota o con "
                     "la foto de una unidad.",
}
PEDIR = {"cliente": "¿De qué cliente? Escribe, por ejemplo: cliente 101.",
         "division": "¿De qué división? Escribe, por ejemplo: división D.",
         "fecha": "¿De qué fecha? Escríbela así: 15/08/2026 o 15 de agosto.",
         ("fecha", "mes"): "¿De qué fecha o mes? Por ejemplo: 15 de agosto o julio.",
         "unidad": "¿De qué unidad? Escribe su código, por ejemplo: U-0153."}
FALLBACK = ("No estoy seguro de haber entendido. Puedes preguntarme por servicios de un cliente, división o "
            "fecha, operadores por día, datos de una unidad, la flota, o enviarme la foto de una unidad.")
UMBRAL_TEXTO = -0.20

def tiene_dato(requerido, ent):
    if requerido is None:
        return True
    if isinstance(requerido, tuple):
        return any(r in ent for r in requerido)
    return requerido in ent


class AgenteFlota:
    """Agente HÍBRIDO: capa reactiva (reglas inmediatas) + capa deliberativa (memoria del diálogo).
    Mantiene una memoria separada por sesión, para que varios usuarios lo usen a la vez."""

    def __init__(self):
        self.sesiones = {}

    def memoria(self, sesion):
        return self.sesiones.setdefault(sesion, {"pendiente": None, "tipo": None})

    def reiniciar(self, sesion):
        self.sesiones[sesion] = {"pendiente": None, "tipo": None}

    # 1. PERCIBIR
    def percibir(self, mensaje, imagen_bytes=None):
        intencion, puntaje = clasificar_texto(mensaje) if mensaje.strip() else ("analizar_imagen", 1.0)
        return {"mensaje": mensaje, "imagen": imagen_bytes, "intencion": intencion,
                "puntaje": puntaje, "entidades": extraer_entidades(mensaje)}

    # 2. DECIDIR
    def decidir(self, p, mem):
        intencion, ent = p["intencion"], p["entidades"]
        if mem["pendiente"] and mem["pendiente"] in CONSULTAS and tiene_dato(CONSULTAS[mem["pendiente"]][0], ent):
            return {"accion": "consultar", "intencion": mem["pendiente"], "razon": "completa la consulta pendiente"}
        if p["imagen"] is not None and intencion not in CONSULTAS:
            return {"accion": "analizar_imagen", "intencion": "analizar_imagen", "razon": "hay una foto adjunta"}
        if intencion == "analizar_imagen":
            if "unidad" in ent:
                return {"accion": "consultar", "intencion": "info_unidad", "razon": "trae un código de unidad y no hay foto"}
            return {"accion": "pedir_imagen", "intencion": "analizar_imagen", "razon": "falta la foto"}
        if mem["tipo"] and ("clima" in ent or "anio" in ent) and "unidad" not in ent and "division" not in ent:
            return {"accion": "consultar", "intencion": "flota_atributos", "razon": "pregunta de seguimiento sobre la unidad de la foto"}
        if p["puntaje"] < UMBRAL_TEXTO:
            return {"accion": "fallback", "intencion": "fallback", "razon": f"puntaje bajo ({p['puntaje']:.2f})"}
        if intencion in CONSULTAS:
            if tiene_dato(CONSULTAS[intencion][0], ent):
                return {"accion": "consultar", "intencion": intencion, "razon": "tiene los datos necesarios"}
            return {"accion": "pedir_dato", "intencion": intencion, "razon": "falta un dato obligatorio"}
        return {"accion": "responder", "intencion": intencion, "razon": "respuesta fija"}

    # 3. ACTUAR
    def actuar(self, d, p, mem):
        ent, confianza, probabilidades = dict(p["entidades"]), None, None
        if d["accion"] == "analizar_imagen":
            respuesta, clase, confianza, probabilidades = analizar_imagen(p["imagen"])
            mem["tipo"], mem["pendiente"] = TIPO_DE_CLASE.get(clase), None
        elif d["accion"] == "consultar":
            if d["intencion"] == "flota_atributos" and "tipo" not in ent and mem["tipo"]:
                ent["tipo"] = mem["tipo"]
            respuesta = CONSULTAS[d["intencion"]][1](ent) + " ¿Te ayudo con otra consulta?"
            mem["pendiente"] = None
        elif d["accion"] == "pedir_dato":
            respuesta = PEDIR[CONSULTAS[d["intencion"]][0]]
            mem["pendiente"] = d["intencion"]
        elif d["accion"] == "pedir_imagen":
            respuesta = "Claro, envíame la foto de la unidad y te digo qué tipo es."
        elif d["accion"] == "responder":
            respuesta = RESPUESTAS[d["intencion"]]
        else:
            respuesta = FALLBACK
        return respuesta, confianza, probabilidades

    def ejecutar(self, mensaje, imagen_bytes=None, sesion="default"):
        inicio = time.time()
        mem = self.memoria(sesion)
        p = self.percibir(mensaje, imagen_bytes)
        d = self.decidir(p, mem)
        respuesta, confianza, probabilidades = self.actuar(d, p, mem)
        return {"respuesta": respuesta, "intencion": d["intencion"], "accion": d["accion"], "razon": d["razon"],
                "puntaje_texto": round(p["puntaje"], 2),
                "confianza_imagen": None if confianza is None else round(confianza, 4),
                "probabilidades": probabilidades, "tiempo_ms": round((time.time() - inicio) * 1000, 1)}


agente = AgenteFlota()
