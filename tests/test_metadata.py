
import json
import os
import subprocess
import sys


def read_metadata(model_path, endpoint='', trained='', artifact=''):
    env = os.environ.copy()

    env.update({
        'LOCAL_MODEL_PATH': str(model_path),
        'SAGEMAKER_ENDPOINT_NAME': endpoint,
        'MODEL_TRAINING_DATE': trained,
        'MODEL_ARTIFACT_DATE': artifact
    })

    code = (
        "import json; "
        "from app.config import "
        "MODEL_TRAINING_DATE, MODEL_ARTIFACT_DATE; "
        "print(json.dumps(["
        "MODEL_TRAINING_DATE, MODEL_ARTIFACT_DATE]))"
    )

    result = subprocess.check_output(
        [sys.executable, '-c', code],
        env=env,
        text=True
    )

    return json.loads(result)


def create_metadata(tmp_path):
    metadata = {
        'trained_at': '2026-12-08T10:00:00+00:00',
        'artifact_created_at': '2026-12-08T10:01:00+00:00'
    }

    (tmp_path / 'metrics.json').write_text(
        json.dumps(metadata),
        encoding='utf-8'
    )

    return tmp_path / 'intent_model.joblib'


def test_local_model_metadata(tmp_path):
    model = create_metadata(tmp_path)

    assert read_metadata(model) == [
        '2026-12-08T10:00:00+00:00',
        '2026-12-08T10:01:00+00:00'
    ]


def test_sagemaker_does_not_use_local_dates(tmp_path):
    model = create_metadata(tmp_path)

    assert read_metadata(
        model,
        endpoint='endpoint-prueba'
    ) == ['', '']


def test_sagemaker_explicit_metadata(tmp_path):
    model = create_metadata(tmp_path)

    assert read_metadata(
        model,
        endpoint='endpoint-prueba',
        trained='2026-12-09T10:00:00+00:00',
        artifact='2026-12-09T10:01:00+00:00'
    ) == [
        '2026-12-09T10:00:00+00:00',
        '2026-12-09T10:01:00+00:00'
    ]


def test_missing_metadata(tmp_path):
    model = tmp_path / 'intent_model.joblib'

    assert read_metadata(model) == ['', '']


def test_invalid_metadata(tmp_path):
    model = tmp_path / 'intent_model.joblib'

    (tmp_path / 'metrics.json').write_text(
        'invalid json',
        encoding='utf-8'
    )

    assert read_metadata(model) == ['', '']


def test_local_explicit_metadata_override(tmp_path):
    model = create_metadata(tmp_path)

    assert read_metadata(
        model,
        trained='2026-12-10T10:00:00+00:00',
        artifact='2026-12-10T10:01:00+00:00'
    ) == [
        '2026-12-10T10:00:00+00:00',
        '2026-12-10T10:01:00+00:00'
    ]
