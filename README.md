# Asistente de consulta de servicios y flota

Proyecto del curso **Desarrollo de aplicaciones con inteligencia artificial** (Universidad Tecmilenio).

Asistente inteligente que permite a las áreas de Comercial, Operaciones, Logística, Servicio y Mantenimiento consultar en lenguaje natural la información de servicios y flota de la plaza Monterrey (abril a septiembre de 2026), y que además identifica el tipo de unidad a partir de una fotografía.

**Alumno:** Arturo Alejandro Posadas Garza · **Matrícula:** 07303063

## Avances del proyecto

| Avance | Carpeta | Qué incluye |
|---|---|---|
| **1. Chatbot basado en reglas** | [`avance1_chatbot_reglas`](avance1_chatbot_reglas) | Chatbot con NLTK: preprocesamiento, detección de intenciones por coincidencia de raíces, extracción de entidades y consultas a la base con Pandas |
| **2. Asistente multimodal** | [`avance2_asistente_multimodal`](avance2_asistente_multimodal) | Clasificador de intenciones (TF-IDF + SVM), clasificador de imágenes con transferencia de aprendizaje (ResNet50) e integración de ambos en un solo asistente |

## Estructura del repositorio

```
asistente-servicios-flota/
├── README.md
├── datos/
│   └── servicios_chatbot.csv.gz        # base de servicios anonimizada (685,681 registros)
├── avance1_chatbot_reglas/
│   ├── README.md
│   ├── chatbot_reglas_avance1.ipynb
│   └── resultados_pruebas.csv
└── avance2_asistente_multimodal/
    ├── README.md
    ├── asistente_multimodal_avance2.ipynb
    ├── dataset_intenciones.csv         # 325 frases etiquetadas en 12 intenciones
    └── fotos_aprobadas_lote1.zip       # 23 fotografías propias anonimizadas (prueba real)
```

## Tecnologías

Python · Google Colab · Pandas · NLTK · spaCy · scikit-learn · TensorFlow/Keras · FiftyOne (Open Images V7)

## Nota sobre los datos

Los datos provienen de la operación real y están **anonimizados**: clientes, unidades y operadores aparecen como códigos. En las fotografías se difuminaron placas, números económicos, logotipos y personas, y se eliminaron los metadatos de ubicación. La tabla de equivalencias con los datos reales no forma parte del repositorio.
