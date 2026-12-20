from app import app


def test_health_endpoint():
    response = app.test_client().get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_api_requires_image():
    response = app.test_client().post("/api/predict")
    assert response.status_code == 400
