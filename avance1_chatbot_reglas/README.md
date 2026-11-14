# Avance 1 · Chatbot basado en reglas

Chatbot basado en reglas (Python y NLTK) que responde preguntas sobre los servicios realizados y la flota de Monterrey.

## Archivos

| Archivo | Descripción |
|---|---|
| `chatbot_reglas_avance1.ipynb` | Notebook de Google Colab con el chatbot y sus resultados de ejecución |
| `resultados_pruebas.csv` | Resultados de las 10 conversaciones de prueba |
| `../datos/servicios_chatbot.csv.gz` | Base de servicios (carpeta `datos` del repositorio) |

## Cómo ejecutarlo

1. Abrir `chatbot_reglas_avance1.ipynb` en Google Colab.
2. Ejecutar las celdas en orden. En la celda de carga, subir `servicios_chatbot.csv.gz` (de la carpeta `datos`), sin descomprimirlo.
3. Para conversar con el chatbot, quitar el `#` de la línea `#chat()` y ejecutar la celda. Escribir `salir` para terminar.

## Estructura del chatbot

1. `preprocesar()`: normaliza, tokeniza, quita stopwords y aplica stemming.
2. `detectar_intencion()`: elige la intención con más raíces en común; si ninguna coincide, usa el fallback.
3. `extraer_entidades()`: obtiene cliente, unidad, división, fecha y mes con diccionarios y expresiones regulares.
4. `responder()`: decide con reglas `if / elif`; si falta un dato lo pide, y si lo tiene consulta la base con Pandas.

## Resultados

- 8 intenciones · 21 turnos evaluados en 10 conversaciones
- Precisión de intención: 90% · Tasa de fallback: 5%
