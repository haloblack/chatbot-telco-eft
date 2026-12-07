"""Eliminacion controlada de un endpoint SageMaker."""

import argparse
import boto3
from botocore.exceptions import ClientError

p = argparse.ArgumentParser()
p.add_argument("--endpoint", required=True)
p.add_argument("--region", default="us-east-1")
p.add_argument("--confirm", action="store_true")
a = p.parse_args()

if not a.confirm:
    p.error("Debes utilizar --confirm para autorizar la eliminacion")

sm = boto3.client(
    "sagemaker",
    region_name=a.region
)

try:
    endpoint = sm.describe_endpoint(
        EndpointName=a.endpoint
    )

except ClientError as exc:
    error = exc.response.get("Error", {})
    message = error.get("Message", "").lower()

    if (
        error.get("Code") == "ValidationException"
        and "could not find" in message
    ):
        print("El endpoint ya no existe:", a.endpoint)
        raise SystemExit(0)

    raise

print("Endpoint:", a.endpoint)
print("Region:", a.region)
print("Estado:", endpoint["EndpointStatus"])
print("Configuracion:", endpoint["EndpointConfigName"])

if endpoint["EndpointStatus"] != "Deleting":
    sm.delete_endpoint(
        EndpointName=a.endpoint
    )

    print("Solicitud de eliminacion enviada.")

print("Esperando confirmacion de AWS...")

waiter = sm.get_waiter("endpoint_deleted")

waiter.wait(
    EndpointName=a.endpoint,
    WaiterConfig={
        "Delay": 15,
        "MaxAttempts": 80
    }
)

print("Endpoint eliminado correctamente:", a.endpoint)
print("Eliminacion confirmada por AWS.")