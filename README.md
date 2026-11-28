# Asistente inteligente de servicios y flota

Proyecto del curso **Desarrollo de aplicaciones con inteligencia artificial** (Universidad Tecmilenio).

Aplicación web inteligente que permite a las áreas de Comercial, Operaciones, Logística, Servicio y Mantenimiento consultar en lenguaje natural la información de servicios y flota de la plaza Monterrey (abril a septiembre de 2026), e identificar el tipo de unidad a partir de una fotografía. Un agente inteligente coordina el procesamiento de lenguaje natural y la visión por computadora.

**Alumno:** Arturo Alejandro Posadas Garza · **Matrícula:** 07303063

## 🌐 Aplicación desplegada

**https://asistente-servicios-flota.streamlit.app**

> La versión gratuita de Streamlit Community Cloud suspende las aplicaciones que no se usan por un tiempo. Si aparece el mensaje de que la app está dormida, presiona el botón para reactivarla y espera uno o dos minutos mientras carga los modelos.

## Etapas del proyecto

| Etapa | Carpeta | Qué incluye |
|---|---|---|
| **Avance 1 · Chatbot basado en reglas** | [`avance1_chatbot_reglas`](avance1_chatbot_reglas) | Chatbot con NLTK: preprocesamiento, intenciones por coincidencia de raíces, extracción de entidades y consultas con Pandas |
| **Avance 2 · Asistente multimodal** | [`avance2_asistente_multimodal`](avance2_asistente_multimodal) | Clasificador de intenciones (TF-IDF + SVM), clasificador de imágenes con ResNet50 e integración de ambos |
| **Proyecto final · Aplicación web inteligente** | [`proyecto_final`](proyecto_final) | NLP reforzado, ResNet50 reentrenada con fotos propias, agente inteligente híbrido, API REST con Flask, interfaz con Streamlit y despliegue en la nube |

## Estructura del repositorio

```
asistente-servicios-flota/
├── README.md
├── datos/
│   └── servicios_chatbot.csv.gz              # base de servicios anonimizada (685,681 registros)
├── avance1_chatbot_reglas/                   # Avance 1
├── avance2_asistente_multimodal/             # Avance 2
└── proyecto_final/                           # Proyecto final
    ├── README.md
    ├── proyecto_final_asistente.ipynb        # notebook completo: entrenamiento, agente, API, pruebas
    ├── app.py                                # interfaz web (Streamlit)
    ├── api.py                                # API REST (Flask)
    ├── logica_ia.py                          # NLP, visión y agente inteligente
    ├── requirements.txt
    ├── clasificador_intenciones.joblib       # clasificador de texto entrenado
    ├── servicios_chatbot.csv.gz
    ├── dataset_intenciones_final.csv         # 372 frases en 12 intenciones
    ├── Flota.zip                             # 70 fotografías propias anonimizadas
    ├── pruebas_funcionales.csv               # evidencia de pruebas de la API
    └── prueba_carga.csv                      # latencia con 1, 5 y 10 usuarios
```

El modelo visual entrenado (`modelo_flota_final.keras`, 201 MB) se publica como archivo de la versión [v1.0](../../releases/tag/v1.0), porque supera el tamaño permitido para el repositorio; la aplicación lo descarga automáticamente al iniciar.

## Tecnologías

Python · Google Colab · Pandas · NLTK · spaCy · scikit-learn · TensorFlow/Keras (ResNet50) · FiftyOne (Open Images V7) · Flask · Streamlit · Cloudflare Tunnel · Streamlit Community Cloud

## Nota sobre los datos

Los datos provienen de la operación real y están **anonimizados**: clientes, unidades y operadores aparecen como códigos. En las fotografías se difuminaron placas, números económicos, logotipos y personas, y se eliminaron los metadatos de ubicación. La tabla de equivalencias con los datos reales no forma parte del repositorio.
