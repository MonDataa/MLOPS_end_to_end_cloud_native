"""Assert that the latest training metric survives a Pushgateway restart."""

from __future__ import annotations

from urllib.request import urlopen

from validate_pipeline import port_forward_service


def main() -> int:
    with port_forward_service("mlops-pushgateway", 19091, 9091, "/metrics"):
        with urlopen("http://127.0.0.1:19091/metrics", timeout=10) as response:
            metrics = response.read().decode()
    matches = [line for line in metrics.splitlines()
               if line.startswith("mlops_job_last_run_success{") and 'job="training"' in line]
    if not matches or float(matches[0].split()[-1]) != 1.0:
        raise RuntimeError(f"Training success metric did not survive Pushgateway restart: {matches}")
    print("Pushgateway retained the training success metric")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
