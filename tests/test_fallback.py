from unittest.mock import Mock

import pytest
from botocore.exceptions import EndpointConnectionError

import app.inference as inference


def test_sagemaker_fallback_local(monkeypatch):
    client = Mock()

    client.invoke_endpoint.side_effect = EndpointConnectionError(
        endpoint_url="https://simulado"
    )

    monkeypatch.setattr(inference, "_client", client)
    monkeypatch.setattr(
        inference, "SAGEMAKER_ENDPOINT_NAME", "simulacion-eft"
    )
    monkeypatch.setattr(inference, "ALLOW_LOCAL_MODEL", True)

    result = inference.predict_intent(
        "No tengo internet en mi casa."
    )

    assert result["fallback"] is True
    assert result["model_source"] == "local"
    assert result["intent"] == "falla_conexion"


def test_sagemaker_fallback_disabled(monkeypatch):
    client = Mock()

    client.invoke_endpoint.side_effect = EndpointConnectionError(
        endpoint_url="https://simulado"
    )

    monkeypatch.setattr(inference, "_client", client)
    monkeypatch.setattr(
        inference, "SAGEMAKER_ENDPOINT_NAME", "simulacion-eft"
    )
    monkeypatch.setattr(inference, "ALLOW_LOCAL_MODEL", False)

    with pytest.raises(EndpointConnectionError):
        inference.predict_intent(
            "No tengo internet en mi casa."
        )


def test_local_model_without_sagemaker(monkeypatch):
    monkeypatch.setattr(
        inference, "SAGEMAKER_ENDPOINT_NAME", ""
    )
    monkeypatch.setattr(inference, "ALLOW_LOCAL_MODEL", True)

    result = inference.predict_intent(
        "No tengo internet en mi casa."
    )

    assert result["model_source"] == "local"
    assert result["fallback"] is False
    assert result["intent"] == "falla_conexion"