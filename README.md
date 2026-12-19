# mlops-shared-volume

## Architecture

This repository orchestrates a local Kubernetes MLOps blueprint on Minikube. The current use case is credit-default risk scoring from repository-local CSV source files, Delta Lake tables, Feast/Redis online features, MLflow model registry, and Prometheus/Grafana monitoring. Pipeline artifacts are stored on a Kubernetes PVC.

The flow is:

1. **Ingestion** loads real CSV source files from `data/raw/` into Delta Lake bronze tables under `/shared/lake/bronze`.
2. **Feature engineering** joins customers, loan applications, credit bureau data, and repayment history into silver and gold Delta tables, then exports `/shared/lake/exports/feast/credit_risk_features.parquet` for Feast.
3. **Feast** applies the `credit_risk_features` feature view and materializes online features into Redis, which writes an AOF to the shared PVC.
4. **Training** uses a PyTorch linear classifier with scikit-learn preprocessing, logs the complete model as an MLflow PyFunc artifact, and registers the production version.
5. **Fairness and explainability** write `/shared/model_reports/fairness_report.json`, `/shared/model_reports/model_card.json`, `/shared/model_reports/feature_defaults.json`, and `/shared/model_reports/feature_attributions.csv`.
6. **Serving** exposes a FastAPI API with OpenAPI at `/docs`, reads online features from Feast/Redis, and returns default probability, risk band, reason codes, and Prometheus metrics.
7. **Monitoring** uses Pushgateway for short-lived jobs, Prometheus for scraping, and a provisioned Grafana `MLOps Overview` dashboard.

## Prerequisites

- Docker and Minikube configured with the Docker driver.
- Helm 3, kubectl, and OpenSSL for generating the Grafana password.
- WSL/Linux shell for the Makefile workflow.

## Commands

```sh
make up
make verify
make verify-k8s verify-gitops
make api-url
make ingest
make features
make train
make serve
make drift-manual
```

`make up` builds the pipeline, training, and serving images, starts Minikube, loads the images, creates a random Grafana password Secret if missing, and installs the services. The three pipeline Jobs are then created in order by the following targets; each target waits for completion. Use `make build-images` independently if the cluster is stopped, then `make load-images` after starting it. `make verify-k8s` checks the rendered chart against a running Kubernetes API without applying resources.

Image loading streams `docker image save` into the Minikube container's Docker
runtime to avoid buffering large PyTorch images in the Minikube CLI. These targets
require the Docker driver and Docker container runtime used by this project.

If DNS inside the Docker build network fails intermittently, retry with `make build-images DOCKER_BUILD_FLAGS=--network=host`. The default build preserves Docker's cache and has resolved Docker Hub successfully in this environment.

For an isolated end-to-end check, use `make audit-deploy`, `make audit-pipeline`, `make audit-smoke`, `make audit-monitoring`, and `make audit-drift`. These targets use the `mlops-audit` namespace and the three local images. Run `make audit-clean` to remove the test namespace when finished.

`make audit-deploy` runs a one-time maintenance Job that changes ownership of lake, Feast, MLflow, and report data on an existing audit PVC to UID 10001; it leaves the Redis directory alone. For an existing non-audit PVC created by older root-running pods, run `make storage-permissions STORAGE_NAMESPACE=<namespace>` once before restarting the application. New application pods run as UID 10001.

Useful checks:

```sh
kubectl -n mlops get pods,job,deploy,svc
kubectl -n mlops logs job/mlops-ingest
kubectl -n mlops logs job/mlops-features
kubectl -n mlops logs job/mlops-training
```

Serving:

Run `make access` in a dedicated WSL terminal to keep the API (8080), Prometheus
(9090), Grafana (3000), and Pushgateway (9091) reachable on localhost. Keep that
terminal open; Ctrl+C closes all tunnels. The tunnels reconnect after pod restarts.
Use `make verify-access` in another terminal to exercise the FastAPI endpoints.
After shutting down WSL or stopping Minikube, run `make cluster-start` before
reopening the tunnels. If the services have not been installed, run the deployment
and pipeline commands above first.

```sh
kubectl -n mlops port-forward service/mlops-serving 8080:8080
curl http://localhost:8080/healthz
curl http://localhost:8080/openapi.json
curl -X POST http://localhost:8080/predict -H 'Content-Type: application/json' -d '{"customer_id":1001}'
curl -X POST http://localhost:8080/explain -H 'Content-Type: application/json' -d '{"customer_id":1001}'
curl http://localhost:8080/fairness
curl http://localhost:8080/metrics
```

Monitoring:

```sh
kubectl -n mlops port-forward service/mlops-prometheus 9090:9090
kubectl -n mlops port-forward service/mlops-grafana 3000:3000
kubectl -n mlops port-forward service/mlops-pushgateway 9091:9091
```

Grafana is available at `http://localhost:3000` with user `admin`. Retrieve the generated password with `kubectl -n mlops get secret mlops-grafana-admin -o jsonpath='{.data.password}' | base64 -d`.

## Data Model

Raw files:

- `data/raw/customers.csv`
- `data/raw/loan_applications.csv`
- `data/raw/credit_bureau.csv`
- `data/raw/repayment_history.csv`

Lakehouse paths:

- Bronze: `/shared/lake/bronze/{customers,loan_applications,credit_bureau,repayment_history}`
- Silver: `/shared/lake/silver/credit_risk_customer_profile`
- Gold: `/shared/lake/gold/credit_risk_features`
- Feast export: `/shared/lake/exports/feast/credit_risk_features.parquet`

## Governance

The training job excludes sensitive attributes from model features but evaluates group behavior for:

- `gender`
- `age_group`

Logged metrics include ROC AUC, average precision, accuracy, precision, recall, demographic parity difference, and equal opportunity difference. Reason codes are local contributions to the PyTorch classifier's logit relative to the training baseline.

## Debug

```sh
minikube status
kubectl -n mlops describe job mlops-features
kubectl -n mlops logs deploy/mlops-serving --tail=100
kubectl -n mlops exec deploy/mlops-serving -- python -c "from deltalake import DeltaTable; print(DeltaTable('/shared/lake/gold/credit_risk_features').version())"
```

GitOps is bootstrapped by `argo/application.yaml` (root Application) and `gitops/apps/mlops-shared-volume/application.yaml` (Helm child Application). Before first sync, run `make bootstrap-secrets` in the target cluster. After committing and pushing chart changes to the configured repository, CI tests and publishes three GHCR images tagged with the source commit SHA, then updates `values-gitops.yaml` to pin those tags. `make argo-apply` applies the root Application; `make argo-get` shows status; `make argo-health` waits for Synced and Healthy. GHCR images must be readable by the cluster.

For a multi-node cluster, layer `helm/shared-volume/values-production.example.yaml` over `values-gitops.yaml`. Supply a real RWX storage class, an MLflow server backed by PostgreSQL, an S3-compatible artifact bucket, a Secret named by `mlflow.extraEnvFromSecret` containing the needed MLflow and object-store credentials, and an ingress TLS Secret. If GHCR packages are private, create the `ghcr-pull` image pull Secret named in the example; remove `images.pullSecrets` for public packages. Keep passwords and tokens out of committed values files. Back up the MLflow database, artifact bucket, and monitoring claims.

Pushgateway metrics:

```sh
kubectl -n mlops exec deploy/mlops-serving -- python -c "import urllib.request; print(urllib.request.urlopen('http://mlops-pushgateway:9091/metrics').read().decode()[:2000])"
```

## Limitations

- The bundled credit-risk dataset is small and repository-local, so it is suitable for an end-to-end MLOps demo, not production model quality.
- Delta Lake is local-PVC backed. The Minikube storage class is suitable for this single-node demo; for multi-node durable storage, move the table paths to S3-compatible object storage such as MinIO.
- Prometheus, Grafana, and Pushgateway use separate persistent claims. The default MLflow SQLite database and local artifacts use the shared claim and suit a single-node demo. For a multi-node deployment, configure `mlflow.trackingUri` to a managed MLflow server backed by PostgreSQL and `mlflow.artifactRoot` to durable object storage, then migrate the existing database and artifacts before switching.
- Pod resources and non-root security contexts are configured, but requests/limits, storage classes, backups, network policies, and ingress TLS must be tailored to the target cluster. The Minikube API uses NodePort; GitOps defaults to ClusterIP and supports `serving.ingress.enabled` with an ingress controller.
- The API has no application-level authentication; enforce authentication and rate limits at the ingress or API gateway before public exposure.
- Feast's local file offline store consumes an exported Parquet snapshot; a Delta-aware offline store is the next production migration step.
- Fairness reporting is observational. Real credit decisions need policy review, legal validation, model calibration, and approval workflow.
