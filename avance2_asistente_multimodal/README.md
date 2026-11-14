# Avance 2 · Asistente multimodal

Ampliación del chatbot del Avance 1 con **procesamiento de lenguaje natural** y **visión por computadora**: el asistente entiende preguntas escritas con un clasificador entrenado y, cuando el usuario envía una foto, identifica el tipo de unidad y responde con datos de la flota.

## Archivos

| Archivo | Descripción |
|---|---|
| `asistente_multimodal_avance2.ipynb` | Notebook de Google Colab con las tres partes y sus resultados de ejecución |
| `dataset_intenciones.csv` | 325 frases etiquetadas en 12 intenciones (incluye 8 preguntas reales de las áreas) |
| `fotos_aprobadas_lote1.zip` | 23 fotografías propias anonimizadas de unidades de la flota, usadas solo como prueba real |
| `../datos/servicios_chatbot.csv.gz` | Base de servicios (carpeta `datos` del repositorio) |

## Contenido del notebook

| Parte | Qué hace |
|---|---|
| **A. Texto** | Preprocesamiento (normalización, tokenización, stopwords personalizadas, lematización y stemming), representación BoW y TF-IDF, y comparación de Naive Bayes y SVM lineal con validación cruzada |
| **B. Imágenes** | Dataset de Open Images V7 (descargado con FiftyOne), división sin fuga de datos, aumento de datos, ResNet50 con base congelada y fine-tuning, métricas, prueba con fotografías propias y Grad-CAM |
| **C. Integración** | Asistente que decide con el texto cuándo usar la visión, valida con reglas, consulta la base de servicios y recuerda el contexto de la conversación |

## Cómo ejecutarlo

1. Abrir `asistente_multimodal_avance2.ipynb` en Google Colab y activar la GPU (**Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4**). La GPU solo es necesaria para entrenar ResNet50.
2. Ejecutar las celdas en orden. El notebook pedirá subir tres archivos:
   - `dataset_intenciones.csv` (Parte A)
   - `fotos_aprobadas_lote1.zip` (Parte B, sin descomprimir)
   - `servicios_chatbot.csv.gz` (Parte C, de la carpeta `datos`)
3. Las imágenes de entrenamiento se descargan automáticamente de Open Images en la Parte B (unos 10 a 15 minutos).

**Nota:** el modelo entrenado (`modelo_vehiculos.keras`, unos 95 MB) no se incluye en el repositorio por su tamaño; se genera al ejecutar la Parte B.

## Resultados principales

| Componente | Resultado |
|---|---|
| Clasificador de intenciones (TF-IDF + SVM lineal) | F1 macro de 0.861 en validación cruzada · accuracy de 0.80 en prueba |
| Clasificador visual (ResNet50) | Accuracy de 0.861 en prueba (Open Images) · 0.39 con fotografías propias |
| Asistente integrado | Intención correcta en 23 de 23 turnos de prueba |

La diferencia entre el desempeño con Open Images y con las fotografías propias muestra que el modelo visual debe reentrenarse con fotografías de la flota real; es la principal mejora prevista para la versión final.
