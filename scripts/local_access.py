"""Keep localhost tunnels to the local MLOps services open until interrupted."""

import os
import signal
import subprocess
import threading


SERVICES = {
    "mlops-serving": 8080,
    "mlops-prometheus": 9090,
    "mlops-grafana": 3000,
    "mlops-pushgateway": 9091,
}


def main():
    namespace = os.environ.get("KUBE_NAMESPACE", "mlops")
    stopped = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())

    def forward(service, port):
        while not stopped.is_set():
            process = subprocess.Popen([
                "kubectl", "-n", namespace, "port-forward", "--address=127.0.0.1",
                f"service/{service}", f"{port}:{port}",
            ])
            try:
                while process.poll() is None and not stopped.wait(1):
                    pass
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            if not stopped.is_set():
                print(f"{service}: tunnel closed; retrying in 5 seconds", flush=True)
                stopped.wait(5)

    threads = [threading.Thread(target=forward, args=item) for item in SERVICES.items()]
    for thread in threads:
        thread.start()
    print("Local access running. Keep this terminal open; Ctrl+C stops all tunnels.", flush=True)
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
