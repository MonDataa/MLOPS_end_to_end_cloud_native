IMAGE_OWNER?=mondataa
IMAGE_TAG?=dev
DOCKER_BUILD_FLAGS?=
SECRET_NAMESPACE?=mlops
STORAGE_NAMESPACE?=mlops
LOCAL_SHARED_PATH?=

HELM_RELEASE=mlops-shared-volume
CHART_DIR=helm/shared-volume
HELM_SET=
MINIKUBE_MEMORY?=6000mb
MINIKUBE_CPUS?=2
MINIKUBE_CONTAINER?=minikube
SKIP_BUILD?=0
AUDIT_NAMESPACE?=mlops-audit

ARGO_APP=argo/application.yaml
ARGO_NAMESPACE=argocd
ARGO_APP_NAME=mlops-shared-volume

.PHONY: up sync-config ingest features train serve drift pipeline-cron canary down images build-images reset-minikube
.PHONY: drift-manual argo-check argo-apply argo-sync argo-get argo-health argo-delete
.PHONY: verify verify-chart verify-python verify-images verify-local-api verify-local-drift verify-sources verify-k8s verify-gitops cluster-start cluster-stop audit-deploy audit-status audit-pipeline audit-materialize audit-redis-restart audit-pushgateway-restart audit-smoke audit-monitoring audit-drift audit-clean
.PHONY: bootstrap-secrets api-url load-images load-model-images audit-permissions storage-permissions
.PHONY: access verify-access

access:
	python3 scripts/local_access.py

verify-access:
	LOCAL_API_URL=http://127.0.0.1:8080 python3 scripts/validate_local_api.py

verify: verify-chart verify-python verify-images verify-sources

verify-chart:
	helm lint $(CHART_DIR)
	helm template $(HELM_RELEASE) $(CHART_DIR) --namespace mlops $(HELM_SET) >/dev/null
	helm lint $(CHART_DIR) -f $(CHART_DIR)/values-gitops.yaml
	helm template $(HELM_RELEASE) $(CHART_DIR) --namespace mlops -f $(CHART_DIR)/values-gitops.yaml >/dev/null
	helm lint $(CHART_DIR) -f $(CHART_DIR)/values-production.example.yaml
	helm template $(HELM_RELEASE) $(CHART_DIR) --namespace mlops -f $(CHART_DIR)/values-production.example.yaml >/dev/null

verify-k8s:
	helm template $(HELM_RELEASE) $(CHART_DIR) --namespace mlops $(HELM_SET) | kubectl -n mlops apply --dry-run=server -f -

verify-gitops:
	kubectl -n $(ARGO_NAMESPACE) apply --dry-run=server -f $(ARGO_APP)
	kubectl -n $(ARGO_NAMESPACE) apply --dry-run=server -f gitops/apps/mlops-shared-volume/application.yaml

verify-python:
	docker run --rm --mount type=bind,source="$(CURDIR)",target=/src,readonly -w /src -e PYTHONDONTWRITEBYTECODE=1 mlops-training:latest python -m unittest discover -s tests -p 'test_*.py'
	python3 -m compileall -q apps scripts

verify-images:
	docker run --rm mlops-pipeline:latest python -c 'import feast, deltalake; print("pipeline imports OK")'
	docker run --rm mlops-training:latest python -c 'import torch, mlflow; from apps.training.train import train_network; print("training imports OK", torch.__version__)'
	docker run --rm mlops-serving:latest python -c 'import fastapi, feast, torch; from apps.serving.app import app; print("serving routes OK", len(app.routes))'

verify-local-api:
	python3 scripts/validate_local_api.py

verify-local-drift:
	@test -n "$(LOCAL_SHARED_PATH)" || (echo 'Set LOCAL_SHARED_PATH to a writable copy of the shared PVC.' && exit 1)
	docker run --rm --mount type=bind,source="$(LOCAL_SHARED_PATH)",target=/shared -e PUSHGATEWAY_URL=http://127.0.0.1:9 -e GIT_PYTHON_REFRESH=quiet mlops-training:latest python -m apps.monitoring.drift

verify-sources:
	python3 scripts/check_chart_sources.py

cluster-start:
	minikube start --driver=docker --addons metrics-server --memory=$(MINIKUBE_MEMORY) --cpus=$(MINIKUBE_CPUS)

cluster-stop:
	minikube stop

audit-deploy:
	kubectl create namespace $(AUDIT_NAMESPACE) --dry-run=client -o yaml | kubectl apply -f -
	$(MAKE) bootstrap-secrets SECRET_NAMESPACE=$(AUDIT_NAMESPACE)
	helm upgrade --install mlops-audit $(CHART_DIR) --namespace $(AUDIT_NAMESPACE) --set pipelineJobs.enabled=false --set serving.canaryReplicas=0
	$(MAKE) audit-permissions

audit-status:
	kubectl -n $(AUDIT_NAMESPACE) get pods,jobs,cronjobs,deployments,services,pvc

audit-permissions:
	$(MAKE) storage-permissions STORAGE_NAMESPACE=$(AUDIT_NAMESPACE)

storage-permissions:
	kubectl -n $(STORAGE_NAMESPACE) delete job mlops-storage-permissions --ignore-not-found
	helm template $(HELM_RELEASE) $(CHART_DIR) --namespace $(STORAGE_NAMESPACE) --set maintenance.chownSharedVolume=true --show-only templates/storage-permissions-job.yaml | kubectl -n $(STORAGE_NAMESPACE) create -f -
	kubectl -n $(STORAGE_NAMESPACE) wait --for=condition=complete job/mlops-storage-permissions --timeout=300s

audit-pipeline:
	kubectl -n $(AUDIT_NAMESPACE) delete job mlops-ingest mlops-features mlops-training --ignore-not-found
	helm template mlops-audit $(CHART_DIR) --namespace $(AUDIT_NAMESPACE) --show-only templates/ingestion-job.yaml | kubectl -n $(AUDIT_NAMESPACE) create -f -
	kubectl -n $(AUDIT_NAMESPACE) wait --for=condition=complete job/mlops-ingest --timeout=600s
	helm template mlops-audit $(CHART_DIR) --namespace $(AUDIT_NAMESPACE) --show-only templates/feature-job.yaml | kubectl -n $(AUDIT_NAMESPACE) create -f -
	kubectl -n $(AUDIT_NAMESPACE) wait --for=condition=complete job/mlops-features --timeout=600s
	helm template mlops-audit $(CHART_DIR) --namespace $(AUDIT_NAMESPACE) --show-only templates/training-job.yaml | kubectl -n $(AUDIT_NAMESPACE) create -f -
	kubectl -n $(AUDIT_NAMESPACE) wait --for=condition=complete job/mlops-training --timeout=600s
	kubectl -n $(AUDIT_NAMESPACE) rollout restart deployment/mlops-serving deployment/mlops-serving-canary
	kubectl -n $(AUDIT_NAMESPACE) rollout status deployment/mlops-serving --timeout=300s

audit-materialize:
	kubectl -n $(AUDIT_NAMESPACE) delete job mlops-features --ignore-not-found
	helm template mlops-audit $(CHART_DIR) --namespace $(AUDIT_NAMESPACE) --show-only templates/feature-job.yaml | kubectl -n $(AUDIT_NAMESPACE) create -f -
	kubectl -n $(AUDIT_NAMESPACE) wait --for=condition=complete job/mlops-features --timeout=600s

audit-redis-restart:
	kubectl -n $(AUDIT_NAMESPACE) rollout restart deployment/mlops-redis
	kubectl -n $(AUDIT_NAMESPACE) rollout status deployment/mlops-redis --timeout=120s
	KUBE_NAMESPACE=$(AUDIT_NAMESPACE) python3 scripts/validate_pipeline.py

audit-pushgateway-restart:
	kubectl -n $(AUDIT_NAMESPACE) rollout restart deployment/mlops-pushgateway
	kubectl -n $(AUDIT_NAMESPACE) rollout status deployment/mlops-pushgateway --timeout=120s
	KUBE_NAMESPACE=$(AUDIT_NAMESPACE) python3 scripts/validate_pushgateway.py

audit-smoke:
	KUBE_NAMESPACE=$(AUDIT_NAMESPACE) python3 scripts/validate_pipeline.py

audit-monitoring:
	KUBE_NAMESPACE=$(AUDIT_NAMESPACE) python3 scripts/validate_monitoring.py

audit-drift:
	kubectl -n $(AUDIT_NAMESPACE) delete job drift-monitor-manual --ignore-not-found
	kubectl -n $(AUDIT_NAMESPACE) create job --from=cronjob/mlops-drift-monitor drift-monitor-manual
	kubectl -n $(AUDIT_NAMESPACE) wait --for=condition=complete job/drift-monitor-manual --timeout=300s
	kubectl -n $(AUDIT_NAMESPACE) logs job/drift-monitor-manual --tail=80

audit-clean:
	helm -n $(AUDIT_NAMESPACE) uninstall mlops-audit
	kubectl delete namespace $(AUDIT_NAMESPACE)

up:
	@if [ "$(SKIP_BUILD)" != "1" ]; then $(MAKE) build-images; fi
	$(MAKE) cluster-start
	$(MAKE) load-images
	$(MAKE) bootstrap-secrets
	helm upgrade --install $(HELM_RELEASE) $(CHART_DIR) --create-namespace --namespace mlops $(HELM_SET) --set pipelineJobs.enabled=false
	$(MAKE) storage-permissions STORAGE_NAMESPACE=mlops

bootstrap-secrets:
	kubectl create namespace $(SECRET_NAMESPACE) --dry-run=client -o yaml | kubectl apply -f -
	@kubectl -n $(SECRET_NAMESPACE) get secret mlops-grafana-admin >/dev/null 2>&1 || { password=$$(openssl rand -hex 24); kubectl -n $(SECRET_NAMESPACE) create secret generic mlops-grafana-admin --from-literal=password="$$password" >/dev/null; echo 'Created Grafana admin Secret in $(SECRET_NAMESPACE)'; }

api-url:
	minikube service mlops-serving --url -n mlops

images: build-images

build-images:
	docker build $(DOCKER_BUILD_FLAGS) -t mlops-pipeline:latest -t ghcr.io/$(IMAGE_OWNER)/mlops-pipeline:$(IMAGE_TAG) -f apps/pipeline/Dockerfile .
	docker build $(DOCKER_BUILD_FLAGS) -t mlops-training:latest -t ghcr.io/$(IMAGE_OWNER)/mlops-training:$(IMAGE_TAG) -f apps/training/Dockerfile .
	docker build $(DOCKER_BUILD_FLAGS) -t mlops-serving:latest -t ghcr.io/$(IMAGE_OWNER)/mlops-serving:$(IMAGE_TAG) -f apps/serving/Dockerfile .

load-images:
	bash -o pipefail -c 'docker image save mlops-pipeline:latest mlops-training:latest mlops-serving:latest | docker exec -i $(MINIKUBE_CONTAINER) docker image load'

load-model-images:
	bash -o pipefail -c 'docker image save mlops-training:latest mlops-serving:latest | docker exec -i $(MINIKUBE_CONTAINER) docker image load'

sync-config:
	@echo 'Application sources are packaged in versioned images.'

ingest:
	$(MAKE) sync-config
	kubectl -n mlops delete job mlops-ingest --ignore-not-found
	helm template mlops-shared-volume $(CHART_DIR) --namespace mlops $(HELM_SET) --show-only templates/ingestion-job.yaml | kubectl -n mlops create -f -
	kubectl -n mlops wait --for=condition=complete job/mlops-ingest --timeout=600s

features:
	$(MAKE) sync-config
	kubectl -n mlops delete job mlops-features --ignore-not-found
	helm template mlops-shared-volume $(CHART_DIR) --namespace mlops $(HELM_SET) --show-only templates/feature-job.yaml | kubectl -n mlops create -f -
	kubectl -n mlops wait --for=condition=complete job/mlops-features --timeout=600s

train:
	@if [ "$(SKIP_BUILD)" != "1" ]; then $(MAKE) images; fi
	$(MAKE) load-images
	$(MAKE) sync-config
	kubectl -n mlops delete job mlops-training --ignore-not-found
	helm template mlops-shared-volume $(CHART_DIR) --namespace mlops $(HELM_SET) --show-only templates/training-job.yaml | kubectl -n mlops create -f -
	kubectl -n mlops wait --for=condition=complete job/mlops-training --timeout=600s

serve:
	@if [ "$(SKIP_BUILD)" != "1" ]; then $(MAKE) images; fi
	$(MAKE) load-images
	$(MAKE) sync-config
	helm template mlops-shared-volume $(CHART_DIR) --namespace mlops $(HELM_SET) --show-only templates/prometheus-config.yaml | kubectl -n mlops apply -f -
	helm template mlops-shared-volume $(CHART_DIR) --namespace mlops $(HELM_SET) --show-only templates/serving-deployment.yaml --show-only templates/serving-service.yaml | kubectl -n mlops apply -f -
	kubectl -n mlops rollout restart deployment/mlops-serving
	kubectl -n mlops rollout restart deployment/mlops-prometheus

drift:
	$(MAKE) sync-config
	helm template mlops-shared-volume $(CHART_DIR) --namespace mlops $(HELM_SET) --show-only templates/drift-cronjob.yaml | kubectl -n mlops apply -f -

drift-manual:
	@if [ "$(SKIP_BUILD)" != "1" ]; then $(MAKE) images; fi
	$(MAKE) load-images
	$(MAKE) sync-config
	helm template mlops-shared-volume $(CHART_DIR) --namespace mlops $(HELM_SET) --show-only templates/drift-cronjob.yaml | kubectl -n mlops apply -f -
	kubectl -n mlops delete job drift-monitor-manual --ignore-not-found
	kubectl -n mlops create job --from=cronjob/mlops-drift-monitor drift-monitor-manual
	kubectl -n mlops wait --for=condition=complete job/drift-monitor-manual --timeout=300s
	kubectl -n mlops logs job/drift-monitor-manual --tail=120

pipeline-cron:
	$(MAKE) sync-config
	helm template mlops-shared-volume $(CHART_DIR) --namespace mlops $(HELM_SET) --show-only templates/pipeline-cronjob.yaml | kubectl -n mlops apply -f -

canary:
	$(MAKE) sync-config
	helm template mlops-shared-volume $(CHART_DIR) --namespace mlops $(HELM_SET) --show-only templates/serving-canary-deployment.yaml --show-only templates/serving-canary-service.yaml | kubectl -n mlops apply -f -
	kubectl -n mlops rollout restart deployment/mlops-serving-canary

down:
	helm -n mlops uninstall $(HELM_RELEASE)
	minikube stop

reset-minikube:
	minikube delete
	minikube start --driver=docker --addons metrics-server --memory=$(MINIKUBE_MEMORY) --cpus=$(MINIKUBE_CPUS)
	$(MAKE) argo-install

ARGOCD_INSTALL_URL=https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml

argo-install:
	kubectl create namespace $(ARGO_NAMESPACE) --dry-run=client -o yaml | kubectl apply -f -
	kubectl apply -n $(ARGO_NAMESPACE) -f $(ARGOCD_INSTALL_URL)
	kubectl -n $(ARGO_NAMESPACE) wait --for=condition=available --timeout=300s deployment/argocd-server

argo-apply:
	$(MAKE) argo-check
	kubectl apply -n $(ARGO_NAMESPACE) -f $(ARGO_APP)

argo-delete:
	$(MAKE) argo-check
	kubectl delete -n $(ARGO_NAMESPACE) -f $(ARGO_APP)

argo-sync:
	$(MAKE) argo-check
	argocd app sync $(ARGO_APP_NAME)

argo-get:
	$(MAKE) argo-check
	kubectl -n $(ARGO_NAMESPACE) get application $(ARGO_APP_NAME)
	kubectl -n $(ARGO_NAMESPACE) describe application $(ARGO_APP_NAME)

argo-health:
	$(MAKE) argo-check
	kubectl -n $(ARGO_NAMESPACE) wait application/$(ARGO_APP_NAME) --for=jsonpath='{.status.sync.status}'=Synced --timeout=600s
	kubectl -n $(ARGO_NAMESPACE) wait application/$(ARGO_APP_NAME) --for=jsonpath='{.status.health.status}'=Healthy --timeout=600s

argo-check:
	@kubectl get --raw=/readyz >/dev/null 2>&1 || (echo 'Kubernetes API is unreachable. Start Minikube before checking Argo CD.' && exit 1)
	@kubectl api-resources 2>/dev/null | grep -qi '^applications[[:space:]].*argoproj.io' || (echo 'ArgoCD CRDs are not installed in this cluster. Install ArgoCD before running argo-apply/argo-sync/argo-get.' && exit 1)
	@kubectl get namespace $(ARGO_NAMESPACE) >/dev/null 2>&1 || (echo 'Namespace $(ARGO_NAMESPACE) is missing. Install ArgoCD or create the namespace first.' && exit 1)
	@command -v argocd >/dev/null 2>&1 || echo 'Warning: argocd CLI not found in PATH. argo-sync and argo-get will fail unless the CLI is installed and pointed at a running ArgoCD server.'
