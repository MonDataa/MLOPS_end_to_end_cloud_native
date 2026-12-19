"""Check that Prometheus scrapes the pipeline and Grafana is healthy."""

from __future__ import annotations

import json
import time
from urllib.request import urlopen

from validate_pipeline import port_forward_service


def read_json(url: str) -> dict:
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def main() -> int:
    expected = {"mlops-serving", "mlops-pipeline-jobs", "prometheus"}
    with port_forward_service("mlops-prometheus", 19090, 9090, "/-/healthy"):
        deadline = time.time() + 75
        while True:
            payload = read_json("http://127.0.0.1:19090/api/v1/targets")
            targets = {item["labels"]["job"]: item["health"] for item in payload["data"]["activeTargets"]}
            if all(targets.get(job) == "up" for job in expected):
                print(f"Prometheus targets: {targets}")
                break
            if time.time() >= deadline:
                raise RuntimeError(f"Prometheus targets not healthy: {targets}")
            time.sleep(2)

    with port_forward_service("mlops-grafana", 13000, 3000, "/api/health"):
        health = read_json("http://127.0.0.1:13000/api/health")
        if health.get("database") != "ok":
            raise RuntimeError(f"Grafana health check failed: {health}")
        print(f"Grafana health: {health}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
