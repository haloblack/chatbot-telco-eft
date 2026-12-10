
import os
from locust import HttpUser, task, between

class TelcoPredictUser(HttpUser):
    wait_time = between(3, 4)

    @task
    def predict(self):
        api_key = os.getenv("API_KEY", "")

        with self.client.post(
            "/api/predict",
            json={"message": "No tengo internet en mi casa"},
            headers={"X-API-Key": api_key},
            name="/api/predict",
            catch_response=True
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}: {response.text[:200]}"
                )
                return

            try:
                data = response.json()
                if not data:
                    response.failure("Respuesta JSON vacía")
                else:
                    response.success()
            except ValueError:
                response.failure("Respuesta no es JSON válido")
