import json, time, uuid, re
from collections import defaultdict, deque
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException, Request, Depends
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from app.config import API_KEY, CONFIDENCE_THRESHOLD, MODEL_VERSION, FAQ_PATH, RATE_LIMIT_PER_MINUTE
from app.inference import predict_intent
from app.privacy import anonymize
from app.queue import publish
from app import db

app=FastAPI(title='Andesnet Telco - Examen Transversal',version='1.0.0',description='Clasificación de intención con SageMaker y respuesta LLM asíncrona por RabbitMQ/NVIDIA.')
REQUESTS=Counter('telco_requests_total','Solicitudes procesadas',['route','status'])
LATENCY=Histogram('telco_request_seconds','Latencia de solicitudes',['route'])
_rate=defaultdict(deque)

class PredictRequest(BaseModel):
    message: str = Field(min_length=2,max_length=2000)
    conversation_id: str|None = None

class ConversationRequest(PredictRequest):
    channel: str = Field(default='web',pattern='^(web|whatsapp|app)$')

class FeedbackRequest(BaseModel):
    prediction_id: str
    rating: int = Field(ge=1,le=5)
    comment: str|None = Field(default=None,max_length=500)

def require_key(x_api_key: str|None=Header(default=None)):
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(status_code=401,detail='API key inválida o ausente')

def rate_limit(request: Request):
    ip=request.client.host if request.client else 'unknown'; now=time.time(); q=_rate[ip]
    while q and now-q[0]>60: q.popleft()
    if len(q)>=RATE_LIMIT_PER_MINUTE: raise HTTPException(status_code=429,detail='Límite de solicitudes excedido')
    q.append(now)

def load_faq(intent: str, limit=4):
    p=Path(FAQ_PATH)
    if not p.exists(): return []
    try: data=json.loads(p.read_text(encoding='utf-8'))
    except Exception: return []
    selected=[x for x in data if x.get('intent')==intent]
    if not selected: selected=[x for x in data if x.get('intent')=='consulta_general']
    return [{'id':x.get('articulo_id'),'question':x.get('pregunta'),'answer':x.get('respuesta')} for x in selected[:limit]]

HANDOFF_PHRASES=['quiero hablar con una persona','hablar con un ejecutivo','necesito un humano','hablar con alguien','quiero un ejecutivo']
ANGER_WORDS=['estafa','ladrones','pésimo','pesimo','harto','indignado','furioso','enojado','molesto','reclamo urgente','voy a denunciar']
def handoff_rule(message,intent,failed_attempts):
    low=message.lower()
    if any(x in low for x in HANDOFF_PHRASES): return True,'solicitud_explicita_humano'
    if intent=='anulacion': return True,'intencion_anulacion'
    if any(x in low for x in ANGER_WORDS): return True,'molestia_detectada'
    if failed_attempts>=3: return True,'tres_intentos_fallidos'
    return False,None

def _predict(body: PredictRequest, channel='api', customer_token: str|None=None, enqueue_llm: bool=False):
    start=time.perf_counter()
    try: result=predict_intent(body.message)
    except Exception as e:
        REQUESTS.labels(channel,'503').inc()
        raise HTTPException(status_code=503,detail=f'No fue posible consultar SageMaker: {type(e).__name__}')
    intent=result.get('intent','desconocida'); confidence=float(result.get('confidence',0)); version=result.get('model_version',MODEL_VERSION)
    if confidence<CONFIDENCE_THRESHOLD: intent='desconocida'
    conversation_id=body.conversation_id or str(uuid.uuid4())
    sanitized=anonymize(body.message)
    attempts=db.record_attempt(conversation_id,intent=='desconocida')
    handoff,reason=handoff_rule(body.message,intent,attempts)
    # Account data is not returned without customer authentication.
    import os
    configured_customer_token=os.getenv('CUSTOMER_AUTH_TOKEN','')
    customer_authenticated=bool(configured_customer_token and customer_token and customer_token==configured_customer_token)
    needs_auth=intent=='consulta_saldo'
    if needs_auth and not customer_authenticated:
        response_text='Para consultar información de tu cuenta, primero debes autenticarte.'
    elif handoff:
        response_text='Voy a derivarte con un ejecutivo. No necesitas repetir lo que ya nos contaste.'
    elif intent=='desconocida':
        response_text='No estoy seguro de haber entendido. ¿Puedes reformular tu consulta?'
    else: response_text='Estoy preparando una respuesta con la base de conocimiento.'
    pid=str(uuid.uuid4()); articles=load_faq(intent)
    db.append_message(conversation_id,sanitized,intent)
    row={'id':pid,'conversation_id':conversation_id,'message':sanitized,'intent':intent,'confidence':confidence,
         'model_version':version,'handoff':int(handoff),'handoff_reason':reason,'llm_status':'pending' if enqueue_llm and not handoff and not needs_auth and intent!='desconocida' else 'not_requested','llm_response':None}
    row["model_source"] = result.get("model_source")
    row["fallback"] = (
        int(result["fallback"])
        if result.get("fallback") is not None
        else None
    )
    db.save_prediction(row)
    queued=False
    if enqueue_llm and not handoff and not needs_auth and intent!='desconocida':
        queued=publish({'prediction_id':pid,'message':sanitized,'intent':intent,'faq':articles})
        if not queued:
            db.update_llm(pid,'degraded',None); row['llm_status']='degraded'
    elapsed=time.perf_counter()-start
    LATENCY.labels(channel).observe(elapsed); REQUESTS.labels(channel,'200').inc()
    return {'prediction_id':pid,'conversation_id':conversation_id,'failed_attempts':attempts,'intent':intent,'probability':round(confidence,6),'model_version':version,
            'handoff':handoff,'handoff_reason':reason,'authentication_required':needs_auth and not customer_authenticated,
            'llm_status':row['llm_status'],'message':response_text,'llm_poll_url':f'/api/predicciones/{pid}'}

@app.middleware('http')
async def timing_middleware(request, call_next):
    from time import perf_counter
    from logging import getLogger
    from starlette.concurrency import run_in_threadpool
    from app.db import init_metrics_db, record_api_metric

    monitored_routes = {
        "/api/predict",
        "/api/conversacion"
    }

    if request.url.path not in monitored_routes:
        return await call_next(request)

    if request.method != "POST":
        return await call_next(request)

    start = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        latency_ms = (perf_counter() - start) * 1000

        try:
            await run_in_threadpool(init_metrics_db)
            await run_in_threadpool(
                record_api_metric,
                request.url.path,
                status_code,
                latency_ms
            )
        except Exception:
            getLogger(__name__).exception(
                "No fue posible registrar la metrica"
            )


@app.get('/api/health')
def health():
    from app.config import SAGEMAKER_ENDPOINT_NAME, AWS_REGION
    checks={'database':'unknown','sagemaker':'not_configured','rabbitmq':'unknown',
            'llm':'configured' if __import__('os').getenv('NVIDIA_API_KEY') and not __import__('os').getenv('NVIDIA_MODEL','').startswith('REPLACE_') else 'not_configured'}
    if SAGEMAKER_ENDPOINT_NAME:
        try:
            import boto3
            status=boto3.client('sagemaker',region_name=AWS_REGION).describe_endpoint(EndpointName=SAGEMAKER_ENDPOINT_NAME)['EndpointStatus']
            checks['sagemaker']=status
        except Exception: checks['sagemaker']='error'
    try: db.engine().connect().close(); checks['database']='ok'
    except Exception: checks['database']='error'
    try:
        import pika
        from app.config import RABBITMQ_URL
        c=pika.BlockingConnection(pika.URLParameters(RABBITMQ_URL)); c.close(); checks['rabbitmq']='ok'
    except Exception: checks['rabbitmq']='error'
    return {'status':'ok' if checks['database']=='ok' else 'degraded','components':checks}

@app.post('/api/predict',dependencies=[Depends(require_key),Depends(rate_limit)])
def predict(body: PredictRequest, x_customer_token: str|None=Header(default=None)): return _predict(body,customer_token=x_customer_token)

@app.post('/api/conversacion',dependencies=[Depends(require_key),Depends(rate_limit)])
def conversacion(body: ConversationRequest, x_customer_token: str|None=Header(default=None)): return _predict(body,'conversacion',x_customer_token,True)

@app.get('/api/predicciones/{prediction_id}',dependencies=[Depends(require_key)])
def get_prediction(prediction_id:str):
    row=db.get_prediction(prediction_id)
    if not row: raise HTTPException(status_code=404,detail='Predicción no encontrada')
    return row

@app.get('/api/dashboard',dependencies=[Depends(require_key)])
def dashboard(): return db.dashboard_data()

@app.get('/api/derivaciones/{conversation_id}',dependencies=[Depends(require_key)])
def handoff_history(conversation_id:str):
    history=db.get_history(conversation_id)
    if not history: raise HTTPException(status_code=404,detail='Conversación no encontrada')
    return {'conversation_id':conversation_id,'history':history}

@app.post('/api/feedback',dependencies=[Depends(require_key)])
def feedback(body:FeedbackRequest):
    row=db.get_prediction(body.prediction_id)
    if not row: raise HTTPException(status_code=404,detail='Predicción no encontrada')
    return {'status':'received','prediction_id':body.prediction_id,'rating':body.rating}


@app.get('/', response_class=HTMLResponse)
def frontend():
    from app.config import SAGEMAKER_ENDPOINT_NAME, ALLOW_LOCAL_MODEL

    mode = (
        "Amazon SageMaker" if SAGEMAKER_ENDPOINT_NAME
        else "Modelo local" if ALLOW_LOCAL_MODEL
        else "Modelo no configurado"
    )

    html = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Andesnet Chatbot</title>
<style>
body {
    font: 16px system-ui;
    background: #eef2f7;
    color: #152238;
    margin: 0;
}
.box {
    max-width: 760px;
    margin: 40px auto;
    background: white;
    padding: 26px;
    border-radius: 16px;
    box-shadow: 0 4px 24px #0001;
}
input, textarea, button {
    font: inherit;
    padding: 12px;
    border: 1px solid #ccd4df;
    border-radius: 8px;
    box-sizing: border-box;
}
input, textarea {
    width: 100%;
}
textarea {
    min-height: 90px;
}
button {
    background: #123d69;
    color: white;
    cursor: pointer;
    margin: 8px 0;
}
button:disabled {
    opacity: 0.6;
    cursor: wait;
}
.msg {
    padding: 14px;
    background: #f3f6fa;
    border-radius: 9px;
    margin-top: 12px;
    white-space: pre-wrap;
}
.small {
    color: #526174;
    font-size: 13px;
}
</style>
</head>
<body>
<div class="box">
    <h1>Andesnet · Atención digital</h1>
    <p>Asistente de consultas de telecomunicaciones</p>
    <label>Clave API de demostración</label>
    <input id="key" type="password" placeholder="X-API-Key">
    <p>
        <textarea id="message"
        placeholder="Ej.: No tengo internet en casa"></textarea>
    </p>
    <button id="sendButton" onclick="send()">Enviar consulta</button>
    <div id="result" aria-live="polite"></div>
    <p class="small">Entorno de inferencia configurado: __MODEL_MODE__.</p>
    <p class="small">
        La respuesta generativa se procesa de forma asíncrona
        mediante RabbitMQ y NVIDIA.
    </p>
    <a href="/dashboard">Dashboard operativo</a>
    &nbsp; | &nbsp;
    <a href="/metricas">Panel de metricas EFT</a>
</div>

<script>
let conversationId = null;

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function send() {
    const out = document.getElementById('result');
    const button = document.getElementById('sendButton');
    const key = document.getElementById('key').value.trim();
    const message = document.getElementById('message').value.trim();

    if (!key || message.length < 2) {
        out.textContent = 'Introduce la clave API y una consulta válida.';
        return;
    }

    button.disabled = true;
    out.textContent = 'Procesando consulta...';

    try {
        const r = await fetch('/api/conversacion', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-API-Key': key
            },
            body: JSON.stringify({
                message: message,
                channel: 'web',
                conversation_id: conversationId
            })
        });

        const d = await r.json();

        if (!r.ok) {
            out.textContent = JSON.stringify(d);
            return;
        }

        conversationId = d.conversation_id;

        const box = document.createElement('div');
        box.className = 'msg';
        out.replaceChildren(box);

        function addField(label, value) {
            const line = document.createElement('div');
            const title = document.createElement('strong');
            const content = document.createElement('span');

            title.textContent = label + ': ';
            content.textContent = value;

            line.append(title, content);
            box.appendChild(line);

            return content;
        }

        addField('Intención', d.intent);
        addField('Probabilidad', (d.probability * 100).toFixed(1) + '%');
        addField('Derivación', String(d.handoff));
        addField('Versión del modelo', d.model_version);

        const status = addField('Estado LLM', d.llm_status);
        const answer = addField('Respuesta', d.message);

        const fallback = 'Respuesta generativa no disponible; '
            + 'se conserva la predicción del modelo.';

        if (d.llm_status === 'not_requested') {
            return;
        }

        if (d.llm_status === 'degraded') {
            answer.textContent = fallback;
            return;
        }

        if (d.llm_status === 'pending' && d.llm_poll_url) {
            for (let n = 0; n < 60; n++) {
                await sleep(1000);

                const q = await fetch(d.llm_poll_url, {
                    headers: {'X-API-Key': key},
                    cache: 'no-store'
                });

                if (!q.ok) {
                    answer.textContent =
                        'No fue posible consultar el estado del LLM.';
                    return;
                }

                const v = await q.json();
                status.textContent = v.llm_status;

                if (v.llm_status === 'completed') {
                    answer.textContent = v.llm_response || fallback;
                    return;
                }

                if (['degraded', 'failed'].includes(v.llm_status)) {
                    answer.textContent = fallback;
                    return;
                }

                if (v.llm_status === 'not_requested') {
                    answer.textContent = d.message;
                    return;
                }
            }

            answer.textContent =
                'Se alcanzó el tiempo de espera. '
                + 'La predicción sigue disponible.';
        }

    } catch (error) {
        const notice = document.createElement('p');
        notice.textContent = 'Error de comunicación con el servicio.';
        out.appendChild(notice);
    } finally {
        button.disabled = false;
    }
}
</script>
</body>
</html>"""

    return HTMLResponse(html.replace("__MODEL_MODE__", mode))

@app.get('/dashboard',response_class=HTMLResponse)
def dashboard_page():
    return HTMLResponse('''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Andesnet · Dashboard</title><style>body{font:16px system-ui;background:#f3f5f9;margin:0;color:#182230}.wrap{max-width:1000px;margin:35px auto;padding:20px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}.card{background:white;padding:22px;border-radius:12px;box-shadow:0 2px 10px #0001}.n{font-size:32px;font-weight:700}input{padding:10px;width:260px}button{padding:10px 15px}li{padding:5px}</style><div class="wrap"><h1>Andesnet · Chatbot Telco</h1><p>Dashboard operativo · Examen Transversal</p><p><input id="key" placeholder="X-API-Key"><button onclick="load()">Actualizar</button></p><div class="grid" id="cards"></div><div class="card"><h2>Intenciones detectadas</h2><ul id="intents"></ul></div></div><script>async function load(){let k=document.getElementById('key').value;let r=await fetch('/api/dashboard',{headers:{'X-API-Key':k}});if(!r.ok){alert('No se pudo cargar: '+r.status);return}let d=await r.json();document.getElementById('cards').innerHTML=[['Conversaciones',d.conversaciones],['Derivaciones',d.derivaciones],['Tasa derivación',(d.tasa_derivacion*100).toFixed(1)+'%'],['Modo degradado',d.modo_degradado],['Tasa degradado',(d.tasa_degradado*100).toFixed(1)+'%']].map(x=>`<div class="card"><div>${x[0]}</div><div class="n">${x[1]}</div></div>`).join('');document.getElementById('intents').innerHTML=d.intenciones.map(x=>`<li>${x.intent}: ${x.n}</li>`).join('')} </script></html>''')

@app.get('/metrics')
def metrics(): return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)
@app.get('/api/metricas')
def api_metricas(_=Depends(require_key)):
    from app.db import (
        init_metrics_db,
        get_api_metrics,
        get_hourly_predictions,
        dashboard_data
    )
    from app.config import (
        MODEL_VERSION,
        MODEL_TRAINING_DATE,
        MODEL_ARTIFACT_DATE,
        SAGEMAKER_ENDPOINT_NAME
    )

    init_metrics_db()

    return {
        "disponibilidad": health(),
        "uso": {
            "periodo_horas": 24,
            "zona_horaria": "UTC",
            "predicciones_por_hora": get_hourly_predictions()
        },
        "rendimiento": get_api_metrics(),
        "modelo": {
            "version": MODEL_VERSION,
            "fecha_entrenamiento": MODEL_TRAINING_DATE or None,
            "fecha_artefacto": MODEL_ARTIFACT_DATE,
            "entorno": (
                "Amazon SageMaker"
                if SAGEMAKER_ENDPOINT_NAME
                else "Local"
            )
        },
        "indicadores_chatbot": dashboard_data()
    }



@app.get('/metricas', response_class=HTMLResponse)
def metrics_page():
    return HTMLResponse("""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Andesnet - Metricas EFT</title>

<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: #eef2f7;
    color: #152238;
    font: 16px system-ui;
}

header {
    background: #123d69;
    color: white;
    padding: 24px;
}

header h1 {
    margin: 0 0 8px;
}

header p {
    margin: 0;
}

.wrap {
    max-width: 1150px;
    margin: auto;
    padding: 24px;
}

.panel {
    background: white;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 20px;
    box-shadow: 0 3px 12px #0001;
}

.grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 14px;
}

.metric {
    background: #f3f6fa;
    padding: 18px;
    border-radius: 10px;
    border-left: 4px solid #123d69;
    overflow-wrap: anywhere;
}

.value {
    font-size: 24px;
    font-weight: 700;
    margin-top: 8px;
}

input, button {
    font: inherit;
    padding: 12px;
    border: 1px solid #ccd4df;
    border-radius: 8px;
}

input {
    width: 280px;
    max-width: 100%;
}

button {
    background: #123d69;
    color: white;
    cursor: pointer;
}

button:disabled {
    opacity: 0.6;
    cursor: wait;
}

a {
    color: #123d69;
}

.ok {
    color: #15803d;
}

.warning {
    color: #a16207;
}

.error {
    color: #b91c1c;
}

.small {
    font-size: 13px;
    color: #526174;
}

.chart {
    display: flex;
    align-items: flex-end;
    gap: 5px;
    height: 230px;
    overflow-x: auto;
    padding: 12px 0;
}

.bar-item {
    flex: 1;
    min-width: 25px;
    text-align: center;
    font-size: 10px;
}

.bar {
    background: #2878b8;
    border-radius: 4px 4px 0 0;
    margin: 5px auto;
    width: 80%;
}

.bar-label {
    color: #526174;
}

table {
    width: 100%;
    border-collapse: collapse;
}

th, td {
    padding: 12px;
    text-align: left;
    border-bottom: 1px solid #dde4ec;
}

h2 {
    margin-top: 0;
}
</style>
</head>

<body>

<header>
    <h1>Andesnet | Examen Transversal</h1>
    <p>Panel de m&eacute;tricas y monitoreo del Chatbot Telco</p>
</header>

<main class="wrap">

    <div class="panel">
        <a href="/">Volver al chatbot</a>
        &nbsp; | &nbsp;
        <a href="/dashboard">Dashboard operativo</a>
        &nbsp; | &nbsp;
        <a href="/docs">Documentaci&oacute;n API</a>

        <p>
            <label for="key">Clave API</label>
        </p>

        <input id="key" type="password"
               placeholder="X-API-Key"
               autocomplete="off">

        <button id="refresh" onclick="loadMetrics()">
            Actualizar
        </button>

        <p id="notice" aria-live="polite">
            Introduce la clave API para consultar las m&eacute;tricas.
        </p>
    </div>

    <div id="content" hidden>

        <section class="panel">
            <h2>Disponibilidad de servicios</h2>
            <p id="system-status"></p>
            <div class="grid" id="services"></div>
        </section>

        <section class="panel">
            <h2>Rendimiento de la API</h2>
            <div class="grid" id="performance"></div>

            <p class="small">
                Periodo: ultimas 24 horas.
                Las latencias corresponden a solicitudes exitosas
                de POST /api/predict.
                La tasa de errores incluye /api/predict
                y /api/conversacion.
            </p>
        </section>

        <section class="panel">
            <h2>Predicciones por hora</h2>
            <p id="usage-total"></p>
            <div class="chart" id="usage-chart"></div>
            <p class="small">
                Ultimas 24 horas. Horario UTC.
                Los intervalos extremos pueden ser parciales.
            </p>
        </section>

        <section class="panel">
            <h2>Informaci&oacute;n del modelo</h2>
            <div class="grid" id="model"></div>
        </section>

        <section class="panel">
            <h2>Indicadores del chatbot</h2>
            <div class="grid" id="chatbot"></div>
            <p class="small">
                Indicadores historicos registrados en la base de datos.
            </p>
        </section>

        <section class="panel">
            <h2>Intenciones detectadas</h2>
            <table>
                <thead>
                    <tr>
                        <th>Intencion</th>
                        <th>Predicciones</th>
                    </tr>
                </thead>
                <tbody id="intents"></tbody>
            </table>
        </section>

    </div>

</main>

<script>
function showValue(value) {
    return value === null || value === undefined || value === ''
        ? 'Sin datos'
        : String(value);
}

function percentage(value) {
    return value === null || value === undefined
        ? 'Sin datos'
        : (Number(value) * 100).toFixed(2) + '%';
}

function milliseconds(value) {
    return value === null || value === undefined
        ? 'Sin datos'
        : Number(value).toFixed(2) + ' ms';
}

function metric(container, label, value, css = '') {
    const card = document.createElement('div');
    card.className = 'metric';

    const name = document.createElement('div');
    name.textContent = label;

    const number = document.createElement('div');
    number.className = 'value ' + css;
    number.textContent = showValue(value);

    card.append(name, number);
    container.appendChild(card);
}

function clear(id) {
    const element = document.getElementById(id);
    element.replaceChildren();
    return element;
}

function serviceStatus(status) {
    const names = {
        ok: 'Operativo',
        InService: 'Operativo',
        configured: 'Configurado',
        not_configured: 'No configurado',
        error: 'Error',
        unknown: 'Desconocido',
        degraded: 'Degradado'
    };

    return names[status] || status;
}

function statusClass(status) {
    if (['ok', 'InService'].includes(status)) {
        return 'ok';
    }

    if (['error', 'degraded', 'Failed'].includes(status)) {
        return 'error';
    }

    return 'warning';
}

async function loadMetrics() {
    const key = document.getElementById('key').value.trim();
    const notice = document.getElementById('notice');
    const button = document.getElementById('refresh');
    const content = document.getElementById('content');

    if (!key) {
        content.hidden = true;
        notice.textContent = 'Introduce la clave API.';
        return;
    }

    button.disabled = true;
    content.hidden = true;
    notice.textContent = 'Consultando metricas...';

    try {
        const response = await fetch('/api/metricas', {
            headers: {'X-API-Key': key},
            cache: 'no-store'
        });

        if (!response.ok) {
            notice.textContent = response.status === 401
                ? 'Clave API incorrecta o ausente.'
                : 'Error HTTP: ' + response.status;
            return;
        }

        const data = await response.json();

        const availability = data.disponibilidad;
        const services = clear('services');

        document.getElementById('system-status').textContent =
            'Estado general informado por la API: '
            + serviceStatus(availability.status);

        const serviceNames = {
            database: 'PostgreSQL',
            rabbitmq: 'RabbitMQ',
            sagemaker: 'Amazon SageMaker',
            llm: 'NVIDIA LLM'
        };

        for (const [name, status] of
             Object.entries(availability.components)) {
            metric(
                services,
                serviceNames[name] || name,
                serviceStatus(status),
                statusClass(status)
            );
        }

        const p = data.rendimiento;
        const performance = clear('performance');

        metric(performance, 'Latencia p50',
               milliseconds(p.p50_ms));

        metric(performance, 'Latencia p95',
               milliseconds(p.p95_ms));

        metric(performance, 'Tasa de errores',
               percentage(p.error_rate));

        metric(performance, 'Solicitudes registradas',
               p.total_requests);

        metric(performance, 'Errores registrados',
               p.total_errors);

        metric(performance, 'Muestras de latencia',
               p.latency_samples);

        const usage = data.uso.predicciones_por_hora;
        const chart = clear('usage-chart');

        const maximum = Math.max(
            1, ...usage.map(x => Number(x.predictions))
        );

        const total = usage.reduce(
            (sum, x) => sum + Number(x.predictions), 0
        );

        document.getElementById('usage-total').textContent =
            'Total de predicciones: ' + total;

        for (const item of usage) {
            const wrapper = document.createElement('div');
            wrapper.className = 'bar-item';

            const count = document.createElement('div');
            count.textContent = item.predictions;

            const bar = document.createElement('div');
            bar.className = 'bar';

            bar.style.height =
                (Number(item.predictions) / maximum * 160) + 'px';

            wrapper.title =
                item.hour + ' UTC: ' + item.predictions;

            const label = document.createElement('div');
            label.className = 'bar-label';
            label.textContent = item.hour.slice(11, 13) + 'h';

            wrapper.append(count, bar, label);
            chart.appendChild(wrapper);
        }

        const m = data.modelo;
        const model = clear('model');

        metric(model, 'Version', m.version);
        metric(model, 'Entorno configurado', m.entorno);

        metric(model, 'Fecha de entrenamiento',
               m.fecha_entrenamiento || 'Sin confirmar');

        metric(model, 'Fecha del artefacto',
               m.fecha_artefacto || 'Sin confirmar');

        const c = data.indicadores_chatbot;
        const chatbot = clear('chatbot');

        metric(chatbot, 'Predicciones registradas',
               c.predicciones);

	metric(chatbot, 'Conversaciones unicas',
               c.conversaciones);

        metric(chatbot, 'Conversaciones derivadas',
               c.derivaciones);

        metric(chatbot, 'Tasa de derivacion',
               percentage(c.tasa_derivacion));

        metric(chatbot, 'Modo degradado LLM',
               c.modo_degradado);

        metric(chatbot, 'Tasa de modo degradado LLM',
               percentage(c.tasa_degradado));

        metric(chatbot, 'Predicciones SageMaker',
               c.predicciones_sagemaker);

        metric(chatbot, 'Predicciones modelo local',
               c.predicciones_locales);

        metric(chatbot, 'Activaciones del respaldo automatico',
               c.predicciones_respaldo);

        metric(chatbot, 'Predicciones evaluadas para respaldo',
               c.predicciones_evaluadas_fallback);

        metric(chatbot, 'Tasa de respaldo automatico',
               c.tasa_fallback == null
                   ? 'Sin datos'
                   : percentage(c.tasa_fallback));

        metric(chatbot, 'Predicciones de origen desconocido',
               c.predicciones_origen_desconocido);

        const intents = clear('intents');

        for (const item of c.intenciones) {
            const row = document.createElement('tr');
            const name = document.createElement('td');
            const count = document.createElement('td');

            name.textContent = item.intent;
            count.textContent = item.n;

            row.append(name, count);
            intents.appendChild(row);
        }

        content.hidden = false;

        notice.textContent = 'Ultima actualizacion: '
            + new Date().toLocaleString('es-CL');

    } catch (error) {
        notice.textContent =
            'No fue posible cargar las metricas.';
    } finally {
        button.disabled = false;
    }
}
</script>

</body>
</html>""")
