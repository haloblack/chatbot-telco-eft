"""Medicion de rendimiento del endpoint SageMaker."""

import argparse
import time
import json
import statistics
import boto3

p = argparse.ArgumentParser()
p.add_argument("--endpoint", required=True)
p.add_argument("--region", default="us-east-1")
p.add_argument("--idle-seconds", type=int, default=600)
p.add_argument("--requests", type=int, default=10)
a = p.parse_args()

if a.requests < 2 or a.idle_seconds < 0:
    p.error("Se requieren al menos 2 consultas y espera no negativa")

runtime = boto3.client(
    "sagemaker-runtime",
    region_name=a.region
)

def invoke(label):
    start = time.perf_counter()

    response = runtime.invoke_endpoint(
        EndpointName=a.endpoint,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps({
            "text": "No tengo internet en mi casa"
        })
    )

    body = response["Body"].read().decode()
    elapsed = (time.perf_counter() - start) * 1000

    result = {
        "label": label,
        "latency_ms": round(elapsed, 2),
        "prediction": json.loads(body)
    }

    print(
        json.dumps(result, ensure_ascii=False),
        flush=True
    )

    return elapsed

print("=== INVOCACION INICIAL ===", flush=True)
initial = invoke("invocacion_inicial")

print("\n=== INVOCACIONES EN CALIENTE ===", flush=True)
warm = []

for i in range(a.requests):
    warm.append(invoke(f"warm_{i + 1}"))
    time.sleep(1)

print(
    f"\nEsperando {a.idle_seconds} segundos sin invocar...",
    flush=True
)

time.sleep(a.idle_seconds)

print("\n=== INVOCACION TRAS INACTIVIDAD ===", flush=True)
after_idle = invoke("despues_de_inactividad")

percentiles = statistics.quantiles(
    warm,
    n=100,
    method="inclusive"
)

summary = {
    "endpoint": a.endpoint,
    "region": a.region,
    "invocaciones_totales": a.requests + 2,
    "invocacion_inicial_ms": round(initial, 2),
    "consultas_en_caliente": len(warm),
    "promedio_warm_ms": round(statistics.mean(warm), 2),
    "p50_warm_ms": round(statistics.median(warm), 2),
    "p95_warm_ms": round(percentiles[94], 2),
    "p99_warm_ms": round(percentiles[98], 2),
    "minimo_warm_ms": round(min(warm), 2),
    "maximo_warm_ms": round(max(warm), 2),
    "inactividad_segundos": a.idle_seconds,
    "latencia_tras_inactividad_ms": round(after_idle, 2),
    "diferencia_ms": round(
        after_idle - statistics.mean(warm), 2
    )
}

print("\n=== RESUMEN SAGEMAKER ===")
print(json.dumps(summary, indent=4))