
# EFT - Caso 2: Chatbot Telco (Andesnet)

## 1. Descripción del proyecto

Proyecto desarrollado para la Evaluación Final Transversal (EFT) de la asignatura ITY1102 - Arquitectura de Sistemas de Inteligencia Artificial.

La solución implementa un chatbot de atención al cliente para Andesnet Telecomunicaciones, utilizando un modelo predictivo de clasificación de intenciones y un modelo generativo mediante la API de NVIDIA.

El sistema integra procesamiento de lenguaje natural, inferencia en Amazon SageMaker, generación asíncrona de respuestas, persistencia de datos, observabilidad y despliegue automático mediante CI/CD.

## 2. Estado del proyecto

- Entrenamiento local implementado.
- Modelo predictivo desplegado en Amazon SageMaker.
- API REST implementada con FastAPI.
- Procesamiento asíncrono mediante RabbitMQ.
- Generación de respuestas mediante NVIDIA.
- Persistencia mediante PostgreSQL.
- Respaldo automático mediante modelo local.
- Dashboard de métricas implementado.
- Despliegue en Amazon EC2 realizado.
- Acceso público mediante HTTPS validado.
- Métricas y registros de CloudWatch verificados.
- 28 pruebas automatizadas aprobadas.
- Pruebas de carga locales y en AWS realizadas.
- Pipeline de construcción, pruebas y despliegue automático validado.

## 3. Arquitectura

La solución utiliza los siguientes componentes:

- Amazon EC2 t3.medium: 2 vCPU y 4 GiB de memoria RAM.
- Amazon SageMaker Serverless Inference.
- Amazon API Gateway HTTP API.
- Elastic IP.
- Caddy y Let's Encrypt.
- FastAPI.
- PostgreSQL.
- RabbitMQ.
- Worker asíncrono para NVIDIA.
- Prometheus.
- Grafana.
- Amazon CloudWatch.
- Docker y Docker Compose.
- GitHub Actions.
- GitHub Container Registry.

El acceso público utiliza API Gateway como alternativa a CloudFront debido a las restricciones de AWS Academy Learner Lab.

Caddy actúa como servidor de origen HTTPS.

El navegador no se comunica directamente con NVIDIA. Las solicitudes son procesadas por la API y enviadas mediante RabbitMQ al worker encargado de generar las respuestas.

## 4. Modelo predictivo

El clasificador utiliza:

- TF-IDF.
- N-gramas de uno y dos términos.
- Regresión logística.
- Balanceo de clases.
- División estratificada de entrenamiento y prueba.

### Intenciones clasificadas

- anulacion
- cambio_plan
- consulta_general
- consulta_saldo
- estado_visita
- falla_conexion
- portabilidad

### Distribución de datos

| Conjunto | Cantidad |
|---|---:|
| Total | 4680 |
| Entrenamiento | 3744 |
| Prueba | 936 |

### Métricas del modelo local

| Métrica | Resultado |
|---|---:|
| Accuracy | 83,23 % |
| Precision macro | 82,59 % |
| Recall macro | 80,50 % |
| F1-score macro | 81,31 % |

Estos resultados corresponden a la evaluación del modelo local y no deben confundirse con las métricas operacionales de SageMaker.

## 5. Entrenamiento local

Desde la carpeta raíz del proyecto, en CMD de Windows:

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python -m training.prepare
python -m training.train_local
python -m pytest tests -v
```

El proceso de preparación requiere disponer de los datos originales del caso.

Los archivos originales con información identificable no deben publicarse en repositorios públicos ni incorporarse a las imágenes Docker.

## 6. Configuración del entorno

Copiar el archivo de ejemplo:

```cmd
copy .env.example .env
```

Configurar las variables correspondientes:

- API_KEY
- CUSTOMER_AUTH_TOKEN
- POSTGRES_PASSWORD
- RABBITMQ_PASSWORD
- GRAFANA_PASSWORD
- NVIDIA_API_KEY
- NVIDIA_MODEL
- NVIDIA_BASE_URL
- AWS_REGION
- SAGEMAKER_ENDPOINT_NAME
- MODEL_VERSION
- LOCAL_MODEL_VERSION
- MODEL_TRAINING_DATE
- MODEL_ARTIFACT_DATE
- ALLOW_LOCAL_MODEL
- LOCAL_MODEL_PATH
- IMAGE_NAME
- SITE_ADDRESS

El archivo .env contiene información privada y no debe incluirse en GitHub ni en los archivos públicos de entrega.

## 7. Ejecución local

Iniciar los servicios mediante Docker Compose:

```cmd
docker compose -f docker-compose.yml -f compose.local.yaml up --build -d
```

Consultar el estado de los contenedores:

```cmd
docker compose -f docker-compose.yml -f compose.local.yaml ps
```

### Accesos locales

- Chatbot: http://localhost:8080
- Swagger: http://localhost:8080/docs
- Dashboard: http://localhost:8080/dashboard
- Estado: http://localhost:8080/api/health
- Métricas: http://localhost:8080/metricas

## 8. Endpoints de la API

| Método | Ruta | Función |
|---|---|---|
| GET | /api/health | Estado de los componentes |
| POST | /api/predict | Clasificación de intenciones |
| POST | /api/conversacion | Clasificación y generación de respuestas |
| GET | /api/predicciones/{id} | Consulta de predicciones |
| GET | /api/dashboard | Indicadores del chatbot |
| GET | /api/metricas | Métricas operacionales |
| GET | /docs | Documentación interactiva |

Las operaciones protegidas requieren la cabecera X-API-Key.

El endpoint /api/predict ejecuta únicamente la clasificación predictiva.

El endpoint /api/conversacion incorpora la generación asíncrona de respuestas mediante el worker LLM.

## 9. Infraestructura AWS

### Región

us-east-1 - Norte de Virginia.

### Amazon EC2

- Tipo de instancia: t3.medium.
- Sistema operativo: Ubuntu.
- Despliegue mediante Docker Compose.
- Rol de instancia: LabRole.
- Dirección IP elástica.

### Amazon SageMaker

- Modalidad: Serverless Inference.
- Endpoint: chatbot-telco-ep3.
- Memoria: 2048 MB.
- Concurrencia máxima: 1.
- Clasificador: TF-IDF y Logistic Regression.

El nombre histórico del endpoint se conserva para mantener la compatibilidad con los recursos existentes.

### Acceso público

https://mq7a17a8hb.execute-api.us-east-1.amazonaws.com

Rutas principales:

- /docs
- /dashboard
- /metricas
- /api/health

La disponibilidad depende del estado de los recursos y de las restricciones de AWS Academy Learner Lab.

## 10. Resiliencia y seguridad

El sistema incorpora:

- Autenticación mediante API Key.
- Comunicación HTTPS.
- Anonimización de información.
- Limitación de solicitudes.
- Persistencia de predicciones.
- Derivación a atención humana.
- Manejo de errores del LLM.
- Procesamiento asíncrono mediante RabbitMQ.
- Respaldo mediante un modelo predictivo local cuando SageMaker no está disponible.
- Identificación del origen y versión del modelo utilizado.

Las credenciales de AWS se gestionan mediante el rol de instancia, evitando almacenar claves de acceso permanentes en el proyecto.

## 11. Observabilidad

La solución utiliza:

- Prometheus para métricas de aplicación.
- Grafana para visualización operacional.
- CloudWatch para métricas y registros de SageMaker.
- Dashboard de negocio.
- Endpoint protegido /api/metricas.

Entre los indicadores disponibles se incluyen:

- Cantidad de predicciones.
- Disponibilidad de componentes.
- Latencia p50 y p95.
- Tasa de errores.
- Estado degradado.
- Versión y fecha de entrenamiento del modelo.
- Conversaciones y derivaciones.

En CloudWatch se verificaron las métricas Invocations y ModelLatency, además de registros de inferencias exitosas con código HTTP 200.

## 12. Pruebas automatizadas

Ejecutar:

```cmd
python -m pytest tests -v
```

Resultado validado durante el desarrollo:

28 pruebas aprobadas.

Las pruebas incluyen autenticación, predicciones, validación de datos, limitación de solicitudes, persistencia, respaldo local, métricas y metadatos del modelo.

## 13. Pruebas de carga

### Clasificación predictiva

```cmd
set "API_KEY=TU_CLAVE"
python -m locust -f locustfile.py --host https://mq7a17a8hb.execute-api.us-east-1.amazonaws.com
```

### Conversación completa con LLM

```cmd
python -m locust -f locust_llm.py --host https://mq7a17a8hb.execute-api.us-east-1.amazonaws.com --stop-timeout 75
```

La prueba de conversación mide el tiempo transcurrido desde el envío del mensaje hasta la recepción de la respuesta generada por el LLM.

### Resultados en AWS

Prueba predictiva de tres minutos:

| Indicador | Resultado |
|---|---:|
| Solicitudes | 236 |
| Solicitudes exitosas | 180 |
| Respuestas HTTP 429 | 56 |
| Latencia p50 | 210 ms |
| Latencia p95 | 370 ms |
| Latencia p99 | 2100 ms |
| RPS | 1,3 |
| Tasa de errores | 23,73 % |

Las respuestas HTTP 429 corresponden a la activación del mecanismo de limitación de solicitudes.

### Optimización de conversación con LLM

Se ajustó el intervalo mínimo entre solicitudes al proveedor NVIDIA.

| Indicador | Antes | Después |
|---|---:|---:|
| Latencia p50 | 1500 ms | 1500 ms |
| Latencia p95 | 3800 ms | 2700 ms |
| Latencia p99 | 4300 ms | 9800 ms |
| Tasa de errores | 0 % | 0 % |

La latencia p95 disminuyó aproximadamente un 28,95 %, alcanzando el objetivo inferior a tres segundos durante la prueba optimizada.

La latencia p99 aumentó, por lo que se mantiene como una oportunidad de mejora.

Estos resultados corresponden a las condiciones específicas de las pruebas realizadas y no constituyen una garantía de rendimiento bajo cualquier nivel de carga.

## 14. Integración y despliegue continuo

El pipeline de GitHub Actions se encuentra en:

.github/workflows/ci.yml

El flujo de trabajo incorpora tres etapas:

1. Test: entrenamiento y pruebas automatizadas.
2. Build: construcción, validación y publicación de la imagen Docker.
3. Deploy: despliegue automático en Amazon EC2.

El despliegue utiliza un runner autohospedado en EC2 y el script:

scripts/deploy_ec2.sh

El script verifica la disponibilidad de los servicios y contempla un mecanismo de reversión ante fallos del despliegue.

El despliegue automático fue validado correctamente. El mecanismo de reversión no fue probado mediante un fallo provocado del despliegue.

### Repositorio

https://github.com/haloblack/chatbot-telco-eft

### Registro de imágenes

ghcr.io/haloblack/chatbot-telco-eft

### Versionamiento

- main: rama principal.
- dev: rama de integración.
- feat/*: ramas de desarrollo.
- sha-COMMIT: imágenes identificadas por commit.
- eft: etiqueta prevista para la versión final de entrega.

## 15. Consideraciones de costos

La infraestructura utiliza los recursos existentes de AWS Academy Learner Lab.

Se prioriza:

- Inferencia serverless.
- Reutilización de infraestructura.
- Limitación de solicitudes.
- Control de consumo de créditos.
- Evitar recursos adicionales innecesarios.

La disponibilidad de los servicios está condicionada por la duración del laboratorio y sus políticas.

## 16. Entrega EFT

La entrega contempla:

- Código fuente.
- Modelo predictivo.
- Configuración de contenedores.
- Pipeline CI/CD.
- Pruebas automatizadas.
- Pruebas de rendimiento.
- Evidencias de funcionamiento local y en AWS.
- Informe técnico.
- Diagramas de arquitectura y procesos.
- Presentación final.

El informe y la presentación se complementan con las evidencias reales obtenidas durante el desarrollo y despliegue del sistema.

Proyecto académico - ITY1102.
Evaluación Final Transversal - 2026.