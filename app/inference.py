import json
import logging
import boto3
import joblib

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.config import (
    AWS_REGION,
    SAGEMAKER_ENDPOINT_NAME,
    MODEL_VERSION,
    LOCAL_MODEL_VERSION,
    ALLOW_LOCAL_MODEL,
    LOCAL_MODEL_PATH
)

logger = logging.getLogger(__name__)

_client = None
_local = None


def predict_local(message: str, fallback=False):
    global _local

    if _local is None:
        _local = joblib.load(LOCAL_MODEL_PATH)

    probs = _local.predict_proba([message])[0]
    idx = int(probs.argmax())

    return {
        "intent": str(_local.classes_[idx]),
        "confidence": float(probs[idx]),
	"model_version": LOCAL_MODEL_VERSION,
        "model_source": "local",
        "fallback": fallback
    }


def predict_intent(message: str):
    global _client

    if SAGEMAKER_ENDPOINT_NAME:
        try:
            if _client is None:
                _client = boto3.client(
                    "sagemaker-runtime",
                    region_name=AWS_REGION,
                    config=Config(
                        connect_timeout=3,
                        read_timeout=60,
                        retries={"total_max_attempts": 1}
                    )
                )

            response = _client.invoke_endpoint(
                EndpointName=SAGEMAKER_ENDPOINT_NAME,
                ContentType="application/json",
                Accept="application/json",
                Body=json.dumps(
                    {"text": message},
                    ensure_ascii=False
                )
            )

            result = json.loads(
                response["Body"].read().decode()
            )

            result["model_version"] = result.get(
                "model_version", MODEL_VERSION
            )

            result["model_source"] = "sagemaker"
            result["fallback"] = False

            return result

        except (BotoCoreError, ClientError) as exc:
            logger.warning(
                "SageMaker no disponible: %s",
                type(exc).__name__
            )

            if not ALLOW_LOCAL_MODEL:
                raise

            logger.warning(
                "Activando modelo predictivo local de respaldo"
            )

            return predict_local(
                message,
                fallback=True
            )

    if ALLOW_LOCAL_MODEL:
        return predict_local(
            message,
            fallback=False
        )

    raise RuntimeError(
        "SageMaker no configurado y respaldo local deshabilitado."
    )