
import os
import time
import gevent
from greenlet import GreenletExit
from locust import HttpUser, task, between


class TelcoLLMUser(HttpUser):
    wait_time = between(5, 7)

    @task
    def conversation(self):
        start = time.perf_counter()
        error = None
        size = 0

        headers = {
            "X-API-Key": os.environ["API_KEY"]
        }

        try:
            response = self.client.post(
                "/api/conversacion",
                json={
                    "message": "No tengo internet en mi casa",
                    "channel": "web"
                },
                headers=headers,
                timeout=15
            )

            response.raise_for_status()
            data = response.json()

            if data.get("llm_status") != "pending":
                raise RuntimeError(
                    str(data.get("llm_status"))
                )

            poll_url = data["llm_poll_url"]

            for _ in range(60):
                gevent.sleep(1)

                result = self.client.get(
                    poll_url,
                    headers=headers,
                    name="/api/predicciones/[id]",
                    timeout=10
                )

                result.raise_for_status()
                payload = result.json()
                status = payload.get("llm_status")

                if status == "completed":
                    answer = payload.get("llm_response")

                    if not answer:
                        raise RuntimeError("Respuesta vacia")

                    size = len(answer.encode("utf-8"))
                    break

                if status != "pending":
                    raise RuntimeError(str(status))

            else:
                raise RuntimeError("Timeout LLM")

        except GreenletExit:
            raise

        except Exception as exc:
            error = exc

        self.environment.events.request.fire(
            request_type="E2E",
            name="Conversacion completa LLM",
            response_time=(
                time.perf_counter() - start
            ) * 1000,
            response_length=size,
            exception=error,
            context={}
        )
