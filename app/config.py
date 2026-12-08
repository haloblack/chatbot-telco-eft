
import os
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv('API_KEY', 'local-test-key')
AWS_REGION = os.getenv('AWS_REGION', 'us-east-1')
SAGEMAKER_ENDPOINT_NAME = os.getenv('SAGEMAKER_ENDPOINT_NAME', '')
MODEL_VERSION = os.getenv('MODEL_VERSION', 'telco-intent-v1')
LOCAL_MODEL_VERSION = os.getenv('LOCAL_MODEL_VERSION', 'telco-intent-v1')
CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', '0.45'))
DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:////tmp/telco_ep3_test.db')
RABBITMQ_URL = os.getenv('RABBITMQ_URL', 'amqp://guest:guest@localhost:5672/%2F')
FAQ_PATH = os.getenv('FAQ_PATH', 'data/processed/faq.json')
LOCAL_MODEL_PATH = os.getenv('LOCAL_MODEL_PATH', 'data/processed/intent_model.joblib')
ALLOW_LOCAL_MODEL = os.getenv('ALLOW_LOCAL_MODEL', 'false').lower() == 'true'
RATE_LIMIT_PER_MINUTE = int(os.getenv('RATE_LIMIT_PER_MINUTE', '60'))


def load_model_metadata():
    metrics_path = Path(LOCAL_MODEL_PATH).with_name('metrics.json')

    try:
        metadata = json.loads(
            metrics_path.read_text(encoding='utf-8')
        )
        return metadata if isinstance(metadata, dict) else {}
    except (OSError, ValueError):
        return {}


MODEL_METADATA = load_model_metadata()

if SAGEMAKER_ENDPOINT_NAME:
    MODEL_TRAINING_DATE = os.getenv('MODEL_TRAINING_DATE', '')
    MODEL_ARTIFACT_DATE = os.getenv('MODEL_ARTIFACT_DATE', '')
else:
    MODEL_TRAINING_DATE = (
        os.getenv('MODEL_TRAINING_DATE')
        or MODEL_METADATA.get('trained_at')
        or ''
    )

    MODEL_ARTIFACT_DATE = (
        os.getenv('MODEL_ARTIFACT_DATE')
        or MODEL_METADATA.get('artifact_created_at')
        or ''
    )
