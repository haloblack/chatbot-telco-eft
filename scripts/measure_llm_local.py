import os
import time
import json
import statistics
import httpx

BASE_URL = os.getenv(
    "MEASURE_BASE_URL", "http://127.0.0.1:8000"
)
API_KEY = os.getenv("API_KEY", "")
TOTAL = 10
TIMEOUT = 60

headers = {"X-API-Key": API_KEY}
results = []

if not API_KEY:
    raise RuntimeError("API_KEY no configurada")

with httpx.Client(timeout=15) as client:
    for i in range(1, TOTAL + 1):
        start = time.perf_counter()
        status = "error"

        try:
            response = client.post(
                f"{BASE_URL}/api/conversacion",
                headers=headers,
                json={
                    "message": "No tengo internet en mi casa.",
                    "channel": "web"
                }
            )
            response.raise_for_status()
            data = response.json()

            prediction_id = data["prediction_id"]
            status = data.get("llm_status", "pending")

            while status == "pending":
                if time.perf_counter() - start >= TIMEOUT:
                    status = "timeout"
                    break

                time.sleep(0.25)

                response = client.get(
                    f"{BASE_URL}/api/predicciones/{prediction_id}",
                    headers=headers
                )
                response.raise_for_status()
                data = response.json()
                status = data.get("llm_status", "pending")

        except Exception as exc:
            status = "error"
            print(f"Error: {type(exc).__name__}")

        elapsed = (time.perf_counter() - start) * 1000

        results.append({
            "consulta": i,
            "estado": status,
            "latencia_ms": round(elapsed, 2)
        })

        print(
            f"Consulta {i}/{TOTAL}: "
            f"{status} - {elapsed:.2f} ms",
            flush=True
        )

        if i < TOTAL:
            time.sleep(3)

successful = [
    r["latencia_ms"]
    for r in results
    if r["estado"] == "completed"
]

summary = {
    "consultas_totales": TOTAL,
    "consultas_exitosas": len(successful),
    "consultas_no_completadas": TOTAL - len(successful),
    "tasa_exito": round(len(successful) / TOTAL * 100, 2),
    "promedio_ms": None,
    "p50_ms": None,
    "p95_ms": None,
    "p99_ms": None,
    "minimo_ms": None,
    "maximo_ms": None
}

if successful:
    summary.update({
        "promedio_ms": round(statistics.mean(successful), 2),
        "p50_ms": round(statistics.median(successful), 2),
        "minimo_ms": min(successful),
        "maximo_ms": max(successful)
    })

    if len(successful) > 1:
        percentiles = statistics.quantiles(
            successful, n=100, method="inclusive"
        )
        summary["p95_ms"] = round(percentiles[94], 2)
        summary["p99_ms"] = round(percentiles[98], 2)

print("\n=== RESULTADOS LLM ===")
print(json.dumps(summary, indent=4))

print("\n=== DETALLE DE CONSULTAS ===")
print(json.dumps(results, indent=4))