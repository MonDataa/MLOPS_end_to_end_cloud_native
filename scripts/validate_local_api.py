"""Exercise the running FastAPI service through its public HTTP contract."""

from __future__ import annotations

import json
import os
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


BASE_URL = os.environ.get("LOCAL_API_URL", "http://127.0.0.1:18080")


def get_json(path: str) -> dict:
    with urlopen(BASE_URL + path, timeout=20) as response:
        return json.load(response)


def post_json(path: str, payload: dict) -> dict:
    request = Request(
        BASE_URL + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def main() -> int:
    deadline = time.monotonic() + 60
    while True:
        try:
            health = get_json("/healthz")
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)
    assert health["model_loaded"] is True, health
    schema = get_json("/openapi.json")
    assert all(path in schema["paths"] for path in ("/predict", "/explain", "/fairness", "/metrics"))
    prediction = post_json("/predict", {"customer_id": 1001})
    assert 0 <= prediction["default_probability"] <= 1, prediction
    assert prediction["top_reason_codes"], prediction
    explanation = post_json("/explain", {"customer_id": 1001})
    assert explanation["top_reason_codes"] == prediction["top_reason_codes"]
    assert get_json("/fairness")
    with urlopen(BASE_URL + "/metrics", timeout=20) as response:
        assert b"mlops_prediction_requests_total" in response.read()
    try:
        post_json("/predict", {})
    except HTTPError as exc:
        assert exc.code == 422, exc.code
    else:
        raise AssertionError("Missing customer_id should return HTTP 422")
    print(json.dumps({"health": health, "prediction": prediction}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
