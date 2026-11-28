# Proyecto final · Aplicación web inteligente

Aplicación web que integra **procesamiento de lenguaje natural**, **visión por computadora** y un **agente inteligente híbrido** para consultar la información de servicios y flota, desplegada en la nube.

🌐 **Aplicación:** https://asistente-servicios-flota.streamlit.app

## Arquitectura

```
Usuario ──► Streamlit (app.py) ──► API REST Flask (api.py) ──► Agente inteligente (logica_ia.py)
                 │                                                   ├── Clasificador de intenciones (BoW + SVM lineal)
                 │  (modo integrado, sin API)                         ├── Extracción de entidades (regex y diccionarios)
                 └──────────────────────────────────────────────────►├── ResNet50 con transferencia de aprendizaje
                                                                     └── Consultas a la base de servicios (Pandas)
```

- **Modo API:** en Colab, Streamlit se comunica con la API Flask, publicada con Cloudflare Tunnel.
- **Modo integrado:** en Streamlit Community Cloud, la app carga el agente directamente.

## Componentes

| Archivo | Función |
|---|---|
| `logica_ia.py` | Carga los modelos y la base una sola vez; contiene el preprocesamiento, el clasificador de intenciones, la extracción de entidades, las consultas, el análisis de imágenes y la clase `AgenteFlota` (percibir → decidir → actuar, con memoria por sesión) |
| `api.py` | API REST con Flask: `GET /health`, `GET /metrics`, `POST /chat`, `POST /predict`; valida formato y tamaño de las imágenes (JPG/PNG, máx. 5 MB), registra una bitácora (`api.log`) y mide latencia p50/p95, errores 4xx/5xx y % de fallback |
| `app.py` | Interfaz con Streamlit: chat con historial, carga de fotos, nivel de confianza, explicación de cada decisión del agente, preguntas de ejemplo, aviso de privacidad y pestaña de monitoreo |
| `proyecto_final_asistente.ipynb` | Notebook completo: entrenamiento de los modelos, agente, generación de los archivos, pruebas funcionales, pruebas de carga y despliegue |

## Resultados principales

| Componente | Resultado |
|---|---|
| Clasificador de intenciones (BoW + SVM lineal) | F1 macro de 0.898 en validación cruzada · accuracy de 0.87 en prueba · F1 de fuera_alcance de 0.53 (Avance 2) a 0.87 |
| Clasificador visual (ResNet50 + fotos propias) | Accuracy con fotografías de la flota: de 0.50 (Avance 2) a **0.94** · 0.848 con Open Images |
| Agente inteligente | 24 de 24 intenciones correctas en las conversaciones de prueba · 8% de fallback |
| API REST | 15 de 15 pruebas funcionales · 0 errores con 10 usuarios simultáneos |

## Cómo ejecutarlo

**En la nube:** abrir la URL de la aplicación.

**En Google Colab:** abrir `proyecto_final_asistente.ipynb`, subir `Flota.zip` a una carpeta `ProyectoFinal_Asistente` en Google Drive y ejecutar las celdas en orden. La GPU solo es necesaria para entrenar ResNet50.

**En una computadora local:**

```bash
pip install -r requirements.txt
python api.py                 # API en http://localhost:5000 (opcional)
streamlit run app.py          # interfaz en http://localhost:8501
```

Si `modelo_flota_final.keras` no está en la carpeta, `logica_ia.py` lo descarga de la versión v1.0 del repositorio.
