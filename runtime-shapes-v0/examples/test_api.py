from fastapi.testclient import TestClient

from runtime_shapes import example_kwargs

from .api import app
from .pydantic_dataset import WeightedDataset

client = TestClient(app)


def test_route_with_generated_request_and_shape_mismatch():
    model = WeightedDataset(**example_kwargs(WeightedDataset, sizes={"Features": 2}))
    payload = model.model_dump(mode="json")
    response = client.post("/summary", json=payload)
    assert response.status_code == 200
    assert len(response.json()) == 2

    payload["weights"].pop()
    response = client.post("/summary", json=payload)
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "weights"]
    assert error["type"] == "shape_mismatch"
    assert error["input"] == {"shape": [len(payload["weights"])], "dtype": "float64"}
    assert "dimension Samples" in error["msg"]


def test_openapi_exposes_array_fields():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()["components"]["schemas"]["WeightedDataset"]
    assert schema["properties"]["samples"]["type"] == "array"
    assert schema["properties"]["weights"]["type"] == "array"
