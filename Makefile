.PHONY: help mock dry-run preflight models gpu-build setup quality deduplicate pipeline balance app export sync-reviews bundle release fix-perms docs clean lint test test-integration smoke verify studio-verify studio studio-backend-up studio-backend-down

-include .env

#################################################################################
# GLOBALS                                                                       #
#################################################################################
DOCKER_CMD = docker compose run --rm fiftyone uv run --no-sync
FIFTYONE_PORT ?= 5151
STUDIO_PORT ?= 8321
WORKERS ?= $(shell cpus=$$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4); awk -v cpus="$$cpus" 'BEGIN {w=cpus-2; print (w>1?w:1)}')
DATASET ?= agrivision-dataset
RAW_DIR ?= /datasets/raw
METHOD ?= exact
PROFILE ?= quality-first
POLICY ?= configs/quality-first.yaml
OUTPUT_FORMATS ?= coco,yolo,classification
CLEANLAB_MODE ?= auto
EXPORT_DIR ?= /datasets/processed
REPORT_DIR ?= reports/pipeline
CACHE_DIR ?= /datasets/cache
ONTOLOGY ?=
MAX_PHASE_DROP ?= 0.40
MAX_TOTAL_DROP ?= 0.65
REQUIRE_GPU ?= 0
ENABLE_OCR ?=
RESUME ?= 1
SKIP_QUALITY ?= 0
SKIP_DUPLICATES ?= 0
SKIP_LABELS ?= 0
BALANCE_CLASSES ?= 0
BALANCE_TARGET ?= median
ALLOW_UNRESOLVED ?= 1
MOCK_DIR ?= data/mock
BENCHMARK_DIR ?= /datasets/cache/augmentation-benchmark
BENCHMARK_ARGS ?=
BENCHMARK_MANIFEST ?=
VERSION ?= 1.0
DATE ?=
LAYOUT ?=
HOST_UID ?= $(shell id -u)
HOST_GID ?= $(shell id -g)

# Normaliza RAW_DIR para traducir rutas relativas de host (data/raw/...) al montaje
# de solo lectura dentro del contenedor (/datasets/raw/...)
CONTAINER_RAW_DIR := $(shell echo '$(RAW_DIR)' | sed -e 's|^\./data/raw|/datasets/raw|' -e 's|^data/raw|/datasets/raw|')

#################################################################################
# COMMANDS                                                                      #
#################################################################################

## Inicializa la Base de Datos e ingesta las imágenes crudas (Fase 0)
setup:
	@echo "Levantando base de datos y ejecutando ingesta..."
	docker compose up -d mongo
	$(DOCKER_CMD) agrivision-ingest --dataset-name $(DATASET) --raw-dir $(CONTAINER_RAW_DIR)

## Genera un dataset diminuto COCO/YOLO/VOC para pruebas locales rápidas
mock:
	docker compose run --rm --no-deps fiftyone uv run --no-sync agrivision-mock --output-dir $(MOCK_DIR)

## Valida y simula el pipeline sin MongoDB, modelos ni exportaciones
dry-run:
	docker compose run --rm --no-deps fiftyone uv run --no-sync agrivision-pipeline \
		--dataset $(DATASET) \
		--raw-dir $(CONTAINER_RAW_DIR) \
		--policy $(POLICY) \
		--output-formats $(OUTPUT_FORMATS) \
		--report-dir $(REPORT_DIR) \
		--dry-run

## Comprueba almacenamiento, rendimiento, disco, MongoDB y GPU opcional
preflight:
	$(DOCKER_CMD) agrivision-preflight \
		--raw-dir $(CONTAINER_RAW_DIR) \
		--output-dir $(EXPORT_DIR) \
		--cache-dir $(CACHE_DIR) \
		--database-uri mongodb://mongo:27017/ \
		--require-read-only \
		$(if $(filter 1 true yes,$(REQUIRE_GPU)),--require-gpu) \
		--report reports/preflight.json

## Descarga y conserva el modelo de embeddings antes de un pipeline real
models:
	docker compose run --rm --no-deps fiftyone uv run --no-sync python -c "from agrivision_khaos.deduplication import SIMILARITY_MODEL; import fiftyone.zoo as foz; print(f'Descargando {SIMILARITY_MODEL}'); foz.load_zoo_model(SIMILARITY_MODEL)"

## Construye la imagen CUDA; úsala después con el override GPU documentado
gpu-build:
	TORCH_EXTRA=cu130 docker compose -f docker-compose.yml -f docker-compose.gpu.yml build fiftyone

## Ejecuta la batería de métricas de calidad (OCR, Blur, Smearing) (Fase 1)
quality:
	@echo "Ejecutando métricas de calidad..."
	$(DOCKER_CMD) agrivision-quality --dataset $(DATASET) --workers $(WORKERS) --policy $(POLICY) \
		$(if $(filter 0 false no,$(ENABLE_OCR)),--disable-ocr) \
		$(if $(filter 1 true yes,$(ENABLE_OCR)),--enable-ocr)

## Ejecuta el motor de deduplicación de imágenes (Fase 2)
deduplicate:
	@echo "Ejecutando motor de deduplicación..."
	$(DOCKER_CMD) agrivision-deduplicate --dataset $(DATASET) --method $(METHOD) --policy $(POLICY) --inspect

## Recalcula y persiste candidatos de duplicidad para su revisión
deduplicate-detect:
	$(DOCKER_CMD) agrivision-deduplicate --dataset $(DATASET) --method $(METHOD) --policy $(POLICY)

## Aplica la política a parejas persistidas, conservando archivos y registros originales
deduplicate-apply:
	$(DOCKER_CMD) agrivision-deduplicate --dataset $(DATASET) --method $(METHOD) --policy $(POLICY) --apply

## Evalúa familias sintéticas o un manifiesto de parejas/familias revisadas, sin MongoDB
augmentation-benchmark:
	docker compose run --rm --no-deps fiftyone uv run --no-sync python -m agrivision_khaos.augmentation_benchmark \
		--output-dir "$(BENCHMARK_DIR)" --policy "$(POLICY)" $(BENCHMARK_ARGS) \
		$(if $(BENCHMARK_MANIFEST),--manifest "$(BENCHMARK_MANIFEST)")

## Equilibra clases minoritarias mediante aumentación de datos sintéticos
balance:
	@echo "Equilibrando clases con aumentación sintética..."
	$(DOCKER_CMD) agrivision-balance --dataset $(DATASET) --strategy $(BALANCE_TARGET)

## Ejecuta todo el flujo desatendido y genera un reporte HTML
pipeline:
	@echo "Lanzando pipeline desatendido quality-first..."
	$(DOCKER_CMD) agrivision-pipeline \
		--dataset $(DATASET) \
		--raw-dir $(CONTAINER_RAW_DIR) \
		--profile $(PROFILE) \
		--policy $(POLICY) \
		--workers $(WORKERS) \
		--output-formats $(OUTPUT_FORMATS) \
		--cleanlab-mode $(CLEANLAB_MODE) \
		--export-dir $(EXPORT_DIR) \
		--report-dir $(REPORT_DIR) \
		--cache-dir $(CACHE_DIR) \
		--require-read-only \
		$(if $(filter 0 false no,$(RESUME)),--no-resume) \
		$(if $(filter 1 true yes,$(REQUIRE_GPU)),--require-gpu) \
		$(if $(filter 1 true yes,$(SKIP_QUALITY)),--skip-quality) \
		$(if $(filter 1 true yes,$(SKIP_DUPLICATES)),--skip-duplicates) \
		$(if $(filter 1 true yes,$(SKIP_LABELS)),--skip-labels) \
		$(if $(filter 0 false no,$(ENABLE_OCR)),--no-enable-ocr) \
		$(if $(filter 1 true yes,$(ENABLE_OCR)),--enable-ocr) \
		$(if $(filter 1 true yes,$(BALANCE_CLASSES)),--balance-classes) \
		$(if $(BALANCE_TARGET),--balance-target $(BALANCE_TARGET)) \
		$(if $(ONTOLOGY),--ontology-map $(ONTOLOGY)) \
		--max-phase-drop $(MAX_PHASE_DROP) \
		--max-total-drop $(MAX_TOTAL_DROP)
	@$(MAKE) fix-perms

## Transfiere la propiedad de los archivos generados del contenedor root al usuario actual
fix-perms:
	@echo "Ajustando permisos de archivos generados..."
	@docker compose run --rm --entrypoint /bin/sh fiftyone -c 'for path in /datasets/processed /workspace/reports /datasets/cache/runs /datasets/cache/locks; do [ ! -e "$$path" ] || chown -R $(HOST_UID):$(HOST_GID) "$$path"; done'

## Levanta la aplicación FiftyOne para explorar los datos
app:
	@echo "Levantando FiftyOne App para el dataset $(DATASET)..."
	DATASET_NAME=$(DATASET) docker compose up -d --force-recreate fiftyone
	@echo "FiftyOne App disponible en: http://localhost:$(FIFTYONE_PORT)"

## Exporta el dataset manualmente tras revisión (HitL) en la UI de FiftyOne
export:
	@echo "Exportando dataset validado manualmente (HitL)..."
	$(DOCKER_CMD) agrivision-export --dataset $(DATASET) --output-formats $(OUTPUT_FORMATS) --export-dir $(EXPORT_DIR) --cache-dir $(CACHE_DIR) --policy $(POLICY) $(if $(filter 1 true yes,$(ALLOW_UNRESOLVED)),--allow-unresolved)
	@$(MAKE) fix-perms

## Sincroniza las decisiones manuales (tags kept/removed) tomadas en FiftyOne sin re-exportar
sync-reviews:
	@echo "Sincronizando decisiones manuales tomadas en FiftyOne..."
	$(DOCKER_CMD) agrivision-export --dataset $(DATASET) --cache-dir $(CACHE_DIR) --allow-unresolved --sync-only
	@$(MAKE) fix-perms

## Empaqueta el dataset curado en un bundle Open Data estándar (.zip, README, reporte, sumas SHA256)
bundle:
	@echo "Generando paquete de distribución Open Data..."
	$(DOCKER_CMD) python -m agrivision_khaos.bundle --dataset $(DATASET) --export-dir $(EXPORT_DIR) --report-dir $(REPORT_DIR) $(if $(VERSION),--version $(VERSION)) $(if $(DATE),--date $(DATE)) $(if $(ARCHIVE),--archive $(ARCHIVE)) $(if $(LAYOUT),--layout $(LAYOUT)) $(if $(METADATA),--metadata $(METADATA)) $(if $(SOURCES),--sources $(SOURCES))
	@$(MAKE) fix-perms

## Alias para bundle (publicación de release)
release: bundle


## Levanta la documentación de Zensical
docs:
	@echo "Levantando servidor de documentación..."
	docker compose up -d docs
	@echo "Documentación disponible en: http://localhost:8080"

## Destruye los contenedores y volúmenes (Peligro: Borra la BD local)
clean:
	@echo "Limpiando infraestructura Docker (volúmenes de BD incluidos)..."
	docker compose down -v
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

## Lint local (ruff) sobre la librería Python
lint:
	uv run ruff check --select E4,E7,E9,F,I,W src tests

## Tests unitarios (no requieren Docker ni MongoDB)
test:
	uv run python -m unittest -v

## Tests de integración (requiere Mongo; se usa en CI)
test-integration:
	AGRIVISION_RUN_INTEGRATION=1 FIFTYONE_DATABASE_URI=mongodb://localhost:27017 \
		uv run python -m unittest -v tests.test_integration_pipeline tests.test_augmentation_integration tests.test_export_integration

## Smoke test: generador sintético + dry-run + preflight (sin Docker)
smoke:
	uv run agrivision-mock --output-dir /tmp/agrivision-mock --samples-per-format 2
	uv run agrivision-pipeline --dataset ci-mock --raw-dir /tmp/agrivision-mock --dry-run --dry-run-report /tmp/agrivision-dry-run.json
	uv run agrivision-preflight --raw-dir /tmp/agrivision-mock --output-dir /tmp/agrivision-output --cache-dir /tmp/agrivision-cache --minimum-free-gb 0 --report /tmp/agrivision-preflight.json

## Puerta de verificación: lint + tests unitarios + smoke (sin Docker)
verify: lint test smoke
	@echo "[green]All local checks passed.[/green]"

## Verificación del Studio (frontend): requiere node/pnpm
studio-verify:
	@cd studio/frontend && pnpm install --frozen-lockfile && pnpm run lint && pnpm run typecheck && pnpm run test && pnpm run build

## Levanta el Studio (panel web) en el contenedor
studio:
	@echo "Levantando AgriVision Studio (panel web)..."
	$(MAKE) studio-backend-up
	@echo "Studio disponible en: http://localhost:$(STUDIO_PORT)"

## Sub-servicio: backend del Studio (FastAPI + FiftyOne)
studio-backend-up:
	docker compose up -d studio-backend

## Sub-servicio: detener el backend del Studio
studio-backend-down:
	docker compose down studio-backend

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################
.DEFAULT_GOAL := help
help:
	@echo "Available rules:"
	@echo
	@awk '/^## / { \
		sub(/^## /, ""); \
		doc=$$0; \
		getline; \
		if ($$0 ~ /^[a-zA-Z_-]+:/) { \
			sub(/:.*/, ""); \
			printf "  \033[36m%-15s\033[0m %s\n", $$0, doc \
		} \
	}' $(MAKEFILE_LIST)
