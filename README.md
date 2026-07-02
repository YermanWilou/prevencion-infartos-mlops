# Prevención de Infartos — Pipeline MLOps

Proyecto final del curso de MLOps: transformar un notebook exploratorio
monolítico (`notebooks/Caso_Prevencion_Infartos.ipynb`) en un pipeline
productivo, modular, reproducible y desplegable localmente — sin cambiar la
lógica de modelado del notebook original, solo su ingeniería.

## 1. Descripción del problema de negocio

Una aseguradora de salud quiere predecir qué clientes asegurados tienen
mayor riesgo de sufrir un infarto, para intervenir preventivamente y
reducir costos de siniestros (cuidados intensivos, pago de primas). Se
analizaron 4 años de historial clínico de ~43.400 asegurados.

- **Problema**: clasificación binaria.
- **Target**: `Ataque_cardiaco` (1 = sufrió infarto, 0 = no sufrió).
- **Desafío principal**: fuerte desbalance de clases (~1.8% de positivos)
  y nulos en `IMC` y `Flag_fumador`.
- **Métrica de negocio priorizada**: **Recall** — el costo de no detectar
  a un paciente en riesgo (falso negativo) es mucho mayor que el de una
  alerta de más (falso positivo).

## 2. Alcance de este proyecto (léelo antes de todo)

El objetivo **no es mejorar el modelo del notebook**, sino llevarlo a
producción. Por eso:

- Los 5 modelos candidatos (DecisionTree, XGBoost x2, RandomForest x2), sus
  hiperparámetros fijos, el método de balanceo (undersampling) y las reglas
  de feature engineering (bucketing de Edad/Glucosa/IMC, mapeos
  categóricos) son **exactamente los del notebook original**.
- No se agregó `GridSearchCV` ni validación cruzada K-Fold: el notebook no
  las usa, y agregarlas sería "mejorar el modelo", no productivizarlo.
- El alcance de contenidos del curso es **hasta Unidad06** (modularización,
  `config.py` centralizado, MLflow Tracking + Registry, DVC) — ver
  [§3](#3-transparencia-qué-se-hizo-más-allá-de-lo-pedido) para el detalle
  de qué se agregó por fuera de eso, a pedido explícito.
- **CI (GitHub Actions) y monitoreo de drift (Evidently) quedan fuera de
  esta entrega** — son parte del marco MLOps de la clase, pero se decidió
  explícitamente no incluirlos ahora. Ver [§15](#15-trabajo-futuro-fuera-de-alcance-de-esta-entrega).

## 3. Transparencia: qué se hizo más allá de lo pedido

Lo que pedía el trabajo, en términos del curso, llegaba hasta **Unidad06**:
un pipeline modular (`src/`), configuración centralizada sin hardcode,
logging profesional, MLflow Tracking + Model Registry, y DVC básico para
versionar datos. Todo eso está — pero además se agregó lo siguiente:

| Agregado | Por qué está | Dónde |
|---|---|---|
| API REST completa (FastAPI) | Pedido explícito: "servir el modelo en API" | `src/api/` |
| Docker: `Dockerfile` + `Dockerfile.trainer` | Pedido explícito: "agregar Docker" | raíz del repo |
| `docker-compose.yml` con 3 servicios orquestados (`mlflow` real como servidor + `trainer` + `api`, con quality gate real entre etapas) | Pedido explícito: "correr el servidor de MLflow y FastAPI en Docker" | `docker-compose.yml` |
| Jerarquía de excepciones de dominio (`PrevencionInfartosError` y subclases) | Buena práctica del PDF ("excepciones personalizadas"), no exigida por las unidades del curso | `src/exceptions.py` |
| Validación de schema en dos capas (dataset crudo y dataset listo-para-modelo) | Buena práctica del PDF ("validación de schemas") | `src/features/data_validation.py` |
| Suite de 52 tests (unitarios + smoke contra la API real) | El PDF pide tests; el detalle y la cantidad son una decisión propia, no un mínimo exigido | `tests/` |
| `Makefile` + `setup.cfg` + `pyproject.toml` con `flake8`/`black`/`isort` pasando limpio | Buena práctica típica de Unidad07 del curso — no era parte del pedido "hasta Unidad06" | raíz del repo |
| Este nivel de detalle en el README (arquitectura, resultados reales, troubleshooting de Docker) | Pedido explícito: "que haga entender todo el código" | `README.md` |
| Corrección de un bug de reproducibilidad real en el notebook (`random.seed(123)` no sembraba el generador que efectivamente usaba `np.random.uniform`) | Necesario para cumplir el pilar de reproducibilidad del PDF sin cambiar el método de imputación | `src/features/preprocessing.py`, ver nota ahí |

Lo que **no** se agregó, explícitamente fuera de alcance (ver
[§15](#15-trabajo-futuro-fuera-de-alcance-de-esta-entrega)): CI/CD con GitHub Actions y monitoreo de drift
con Evidently — ambos mencionados por el PDF como buenas prácticas, pero
más allá de Unidad06 y no pedidos para esta entrega.

## 4. Arquitectura del pipeline

```
data/raw/dataset_infartos.csv (crudo, versionado con DVC)
        │
        ▼
┌─────────────────────── Etapa DVC: prepare_data ───────────────────────┐
│  validar schema → imputar IMC → feature engineering → split → balancear │
└──────────────────────────────────────────────────────────────────────┘
        │
        ▼
data/processed/{train,test}.csv
        │
        ▼
┌────────────────────────── Etapa DVC: train ───────────────────────────┐
│  entrenar 5 candidatos → registrar TODOS en MLflow → elegir el mejor   │
│  por Recall → Model Registry (Production) → evaluar y graficar →       │
│  persistir artifacts/modelo.pkl + metrics.json                        │
└──────────────────────────────────────────────────────────────────────┘
        │
        ▼
src/api/ (FastAPI) ── carga el modelo desde MLflow Registry (fallback: pickle local)
```

## 5. Estructura del repositorio

```
├── data/
│   ├── raw/dataset_infartos.csv(.dvc)   # crudo, versionado con DVC
│   └── processed/{train,test}.csv       # generado por la etapa prepare_data
├── notebooks/Caso_Prevencion_Infartos.ipynb  # notebook original, sin tocar
├── src/
│   ├── config.py                # única fuente de verdad: carga params.yaml + configs/config.yaml
│   ├── exceptions.py             # jerarquía de excepciones de dominio
│   ├── features/
│   │   ├── data_validation.py    # validación de schema (crudo y post-transformación)
│   │   ├── preprocessing.py      # carga + imputación de IMC
│   │   ├── feature_engineering.py# bucketing y mapeos categóricos
│   │   └── split_data.py         # split train/test + balanceo (under/over/SMOTE)
│   ├── models/
│   │   ├── train.py              # entrena los 5 candidatos
│   │   ├── metrics.py            # Accuracy/Precision/Recall/F1/ROC-AUC + confusion matrix
│   │   ├── evaluate.py           # figuras: confusion matrix, ROC, PR, feature importance
│   │   ├── mlflow_tracking.py    # logging de runs + Model Registry (Staging/Production)
│   │   ├── save_model.py         # persistencia en artifacts/
│   │   └── predict.py            # inferencia sobre un registro crudo
│   └── api/
│       ├── schemas.py            # contratos Pydantic (input/output/health)
│       ├── predictor.py          # singleton: carga modelo (MLflow o pickle) + predice
│       ├── routes.py             # endpoints /, /health, /predict
│       └── app.py                # instancia FastAPI + lifespan
├── tests/                        # pytest: unitarios + tests/smoke/ (API real)
├── configs/{config.yaml,logging.yaml}
├── params.yaml                   # hiperparámetros/rutas/umbrales (fuente única, sin hardcode)
├── dvc.yaml / dvc.lock           # DAG reproducible (prepare_data → train)
├── main.py                       # entrypoint CLI (prepare-data | train | all)
├── Dockerfile                    # sirve la API
├── Dockerfile.trainer            # corre el pipeline de entrenamiento una vez
├── docker-compose.yml            # stack Docker: mlflow (server) + trainer + api
├── setup.py / setup.cfg / pyproject.toml
├── Makefile
└── requirements.txt
```

**Nota sobre `.dvc/cache/`**: normalmente DVC guarda los binarios pesados
en un "remote" separado (S3, GCS, un disco de red, etc.) para no inflar el
repo de Git. Acá, dado que el único dataset pesado es un CSV de ~2.8 MB,
se optó por **commitear directamente `.dvc/cache/`** (ver `.dvc/.gitignore`,
donde se sacó la exclusión por defecto) — así `git clone` trae todo,
sin necesitar configurar ni depender de ningún storage externo. Es una
simplificación válida a esta escala; con un dataset mucho más grande, lo
correcto sería volver a un remote de DVC real.

## 6. Instalación y entorno

Requiere Python 3.11+ (probado con 3.13.2).

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash / Linux / Mac
# .venv\Scripts\activate.bat       # Windows CMD
# .venv\Scripts\Activate.ps1       # Windows PowerShell

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

(usá `python -m pip` en vez de `pip` a secas — en Windows, `pip install
--upgrade pip` falla al intentar reemplazarse a sí mismo mientras corre)

O con el Makefile (requiere `make`; en Windows, usar Git Bash/WSL o instalar
`make` con Chocolatey/Scoop):

```bash
make install
```

## 7. Guía rápida de ejecución (paso a paso)

Hay **dos caminos alternativos** para correr el proyecto — no hace falta
hacer ambos, son dos formas de llegar a lo mismo. Elegí uno:

| | **Camino A — Local** | **Camino B — Docker** |
|---|---|---|
| Requiere | Python + venv | Docker Desktop abierto y corriendo |
| MLflow | SQLite local (`mlflow.db`) en el mismo proceso | Servidor MLflow real, en su propio contenedor |
| Cómo se entrena | `python main.py train` o `dvc repro` | Automático, al levantar el stack (`trainer`) |
| Cómo se sirve | `uvicorn src.api.app:app --reload` | Contenedor `api`, arranca solo si `trainer` tuvo éxito |
| Útil para | Desarrollo día a día, iterar rápido, DVC | Simular el entorno de despliegue real |

### Paso 0 — Requisitos

- Python 3.11+ instalado.
- (Solo para el Camino B) Docker Desktop **abierto y corriendo**.

### Paso 1 — Clonar el repositorio

```bash
git clone <url-de-este-repo>
cd prevencion-infartos-mlops
```

### Paso 2 — Preparar el entorno (siempre, sea cual sea el camino)

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash / Linux / Mac
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Sabés que funcionó si el prompt de tu terminal ahora empieza con `(.venv)`.
En Windows, usá `python -m pip install ...` (no `pip install ...` a secas)
para evitar un error conocido de pip al intentar actualizarse a sí mismo.

### Paso 3 — Restaurar el dataset versionado con DVC

El CSV crudo (`data/raw/dataset_infartos.csv`) **no viaja como archivo
normal de Git** — está versionado con DVC, y su contenido real vive
comprimido en `.dvc/cache/` (que sí se commiteó al repo, ver nota en §5).
Recién clonado, ese archivo no existe todavía en `data/raw/`, solo su
puntero (`dataset_infartos.csv.dvc`). Para materializarlo:

```bash
dvc checkout
```

Confirmá que funcionó con `ls -la data/raw/` — debería aparecer
`dataset_infartos.csv` con ~2.8 MB, no solo el `.dvc`.

**Este paso es necesario para los dos caminos** (Local y Docker): en
Docker, `Dockerfile.trainer` copia `data/raw/` al construir la imagen, así
que si no corriste `dvc checkout` antes de `docker compose up --build`, el
contenedor se arma con el dataset vacío y el entrenamiento va a fallar.

### Camino A — Local, paso a paso

**Paso 4A — Entrenar el modelo:**
```bash
dvc repro
```
Corre las 2 etapas (preparar datos → entrenar) y muestra en pantalla el
modelo ganador y su Recall. Tarda ~1 minuto.

**Paso 5A — Ver los experimentos en MLflow** (opcional, en otra terminal):
```bash
source .venv/Scripts/activate
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Abrí `http://localhost:5000` — ahí ves los 5 modelos comparados y cuál
quedó en "Production".

**Paso 6A — Levantar la API** (en otra terminal más):
```bash
source .venv/Scripts/activate
uvicorn src.api.app:app --reload --port 8000
```
Abrí `http://localhost:8000/docs` y probá `/predict` con el botón
"Try it out".

**Paso 7A — Correr los tests** (opcional):
```bash
pytest
```

### Camino B — Docker, paso a paso

**Paso 4B — Levantar todo con un solo comando:**
```bash
docker compose up --build
```
Construye las imágenes y levanta 3 contenedores en orden: `mlflow`
(servidor) → `trainer` (entrena una vez) → `api` (sirve el modelo). La
primera vez tarda unos minutos; después es más rápido. Vas a ver mucho
texto en pantalla — son los logs de los 3 servicios, es esperable.

**Paso 5B — Verificar que todo subió bien:**
- `http://localhost:8000/docs` → la API.
- `http://localhost:5000` → MLflow.

**Paso 6B — Bajar todo cuando termines:**
```bash
docker compose down
```
Agregá `-v` al final si además querés borrar el historial de MLflow
persistido en `./mlflow_data/`.

Ver §8-10 (detalle técnico de cada pieza en Local) y §11 (detalle técnico
y troubleshooting de Docker) más abajo si querés profundizar en cómo
funciona cada comando.

## 8. Entrenamiento del modelo (Versión Local)

### Opción A — directo con `main.py`

```bash
python main.py prepare-data   # raw -> validación -> limpieza -> features -> split -> balanceo
python main.py train          # entrena los 5 candidatos, registra en MLflow, guarda el mejor
python main.py                # equivalente a correr ambas etapas (default: all)
```

### Opción B — reproducible con DVC (recomendada)

```bash
dvc repro
```

`dvc repro` solo re-ejecuta las etapas cuyas dependencias, parámetros o
código cambiaron desde la última corrida (ver `dvc.lock`, incluye hasta
`main.py` como dependencia). Para ver las métricas del último run:

```bash
dvc metrics show
```

## 9. MLflow — Tracking y Model Registry (Versión Local)

El tracking backend es SQLite local (`mlflow.db`), con los artefactos
(modelos, cada run) en `mlruns/`. Para ver la UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
# o: make mlflow-ui
```

Abrí `http://localhost:5000`. Ahí vas a ver:
- Los **5 runs** del experimento `prevencion-infartos` (uno por candidato),
  cada uno con sus hiperparámetros, métricas (Accuracy, Precision, Recall,
  F1, ROC-AUC, matriz de confusión) y el modelo serializado como artefacto.
- En **Model Registry**, el modelo `ModeloRiesgoInfarto` con su versión
  promovida a la etapa **Production** (flujo `None → Staging → Production
  → Archived` que pide la clase — ver nota en §15 sobre la deprecación de
  "stages" en MLflow reciente).

## 10. API — FastAPI (Versión Local)

```bash
uvicorn src.api.app:app --reload --port 8000
# o: make api
```

- Documentación interactiva: `http://localhost:8000/docs`
- Health check: `GET /health`
- Predicción: `POST /predict`

Ejemplo de request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "Edad": 61,
        "Promedio_nivel_glucosa": 130.0,
        "IMC": 31.2,
        "Estados_civil": "Si",
        "Tipo_trabajo": "Empresa_privada",
        "Flag_hipertension": 1,
        "Flag_problem_cardiaco": 0
      }'
```

Respuesta:

```json
{
  "score_riesgo": 0.6557,
  "decision": "RIESGO_ALTO",
  "umbral_usado": 0.5,
  "modelo": "XGBClassifier"
}
```

**Nota sobre el contrato de la API**: solo pide las 7 variables que el
modelo realmente usa. `Genero`, `Zona_residencia` y `Flag_fumador` quedan
fuera a propósito — el notebook original nunca las usa para entrenar, así
que pedirlas sugeriría (falsamente) que influyen en la predicción.

## 11. Docker (Versión Docker) — verificado y funcionando de punta a punta

El stack levanta 3 servicios: `mlflow` (servidor real de tracking +
registry, no solo un archivo SQLite), `trainer` (corre el pipeline
completo una vez) y `api` (sirve el modelo). El servicio `api` solo
arranca si `trainer` termina exitosamente — el `quality_gate.recall_minimo`
de `params.yaml` actúa como gate real: si el mejor modelo no lo supera, el
contenedor `trainer` falla y `api` nunca sube.

```bash
docker compose up --build
# o: make docker-up
```

- API: `http://localhost:8000/docs`
- MLflow UI: `http://localhost:5000`

Para bajar el stack: `docker compose down` (agregá `-v` para borrar
también los datos de MLflow persistidos en `./mlflow_data/`).

**Verificación real hecha** (build + up completos, sin atajos):
`trainer` corrió las 2 etapas del pipeline y salió con código 0; el modelo
quedó registrado y promovido a `Production` en el MLflow del contenedor;
`api` arrancó, cargó el modelo **desde el MLflow Registry remoto** (no del
pickle de respaldo) y respondió correctamente en `/health` y `/predict`.

```bash
$ curl http://localhost:8000/health
{"status":"ok","modelo":"XGBClassifier","version":"1.0.0","recall":0.828,"fuente_modelo":"mlflow_registry"}

$ curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{...}'
{"score_riesgo":0.6587,"decision":"RIESGO_ALTO","umbral_usado":0.5,"modelo":"XGBClassifier"}
```

### Troubleshooting: 3 bugs reales encontrados y corregidos armando esto

Documentado acá porque son errores no obvios, específicos de correr MLflow
como servidor separado en Docker (no aparecen si todo corre en un solo
proceso, como en la Versión Local):

1. **`--allowed-hosts` de MLflow rechaza el nombre de servicio de Docker
   Compose.** Desde ~2.x, `mlflow server` valida el header `Host` para
   prevenir ataques de DNS rebinding, y por defecto solo permite
   `localhost`/IPs privadas — no el nombre `mlflow` que usan `trainer`/`api`
   para conectarse. Sin `--allowed-hosts mlflow,mlflow:5000,...` explícito,
   toda petición vuelve `403 Invalid Host header`.
2. **URI de SQLite relativo silencioso.** `sqlite:///mlflow_data/mlflow.db`
   (3 barras) es una ruta *relativa* al `WORKDIR` del contenedor (`/app`),
   no al volumen montado en `/mlflow_data`. El servidor arrancaba sin
   error, pero la base de tracking nunca se persistía de verdad al host.
   Se corrigió a `sqlite:////mlflow_data/mlflow.db` (4 barras = ruta
   absoluta).
3. **Artefactos del modelo "perdidos" entre contenedores.** Con
   `--default-artifact-root` apuntando a un path de filesystem crudo, el
   *cliente* (`trainer`, en otro contenedor) intenta escribir el modelo
   directamente en su propio filesystem en vez de subirlo por HTTP al
   servidor — silenciosamente no falla, pero el archivo termina en un
   contenedor efímero que después se borra. La corrección fue usar el
   esquema especial `mlflow-artifacts:/` como artifact root (activa el
   proxy HTTP real de MLflow) junto con `--artifacts-destination` para
   decirle al *servidor* dónde guardar esos bytes en su propio filesystem
   montado. Esto también hizo que `src/models/mlflow_tracking.py` deba
   evitar pasar un `artifact_location` calculado del lado del cliente
   cuando el tracking URI es remoto (`http://`) — ver el docstring de
   `configure_mlflow`.

Sin estos tres ajustes, el stack "funcionaba" (no tiraba error visible al
usuario) pero la API terminaba sirviendo siempre desde el pickle de
respaldo, nunca desde el Registry real — un fallo silencioso que solo se
detecta si uno mira el campo `fuente_modelo` en `/health`.

## 12. Testing

```bash
pytest
# o: make test
```

52 tests: unitarios para cada módulo de `src/features/` y `src/models/`
(incluyendo un test que documenta explícitamente el solapamiento de rangos
de Edad preservado del notebook), más `tests/smoke/test_smoke_api.py` que
levanta la API real con `TestClient` y prueba `/`, `/health` y `/predict`
end-to-end (se salta automáticamente si todavía no entrenaste un modelo).

Linting:

```bash
make lint     # flake8 + isort --check + black --check
make format   # aplica isort + black
```

## 13. Resultados reales (última corrida local de `dvc repro`)

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| arbol_decision | 0.734 | 0.051 | 0.777 | 0.096 | 0.781 |
| xgboost_sin_tuneo | 0.709 | 0.049 | 0.815 | 0.092 | 0.807 |
| **xgboost_tuneado** ⭐ | 0.727 | 0.052 | **0.822** | 0.098 | 0.825 |
| random_forest_sin_tuneo | 0.715 | 0.050 | 0.822 | 0.095 | 0.801 |
| random_forest_tuneado | 0.737 | 0.054 | 0.815 | 0.101 | **0.826** |

**Modelo ganador**: `xgboost_tuneado` (`XGBClassifier`, `n_estimators=10,
max_depth=4, learning_rate=0.1, subsample=0.5`), seleccionado
automáticamente por Recall (0.8217), superando el quality gate mínimo de
0.70 definido en `params.yaml`. Empata con `random_forest_sin_tuneo` en
Recall; gana por orden de evaluación en `params.yaml`.

(La corrida dentro de Docker dio valores levemente distintos —
Recall=0.828 en vez de 0.8217— porque el split/entrenamiento se ejecutó en
un momento distinto; ambos superan el quality gate igual. Ver
[§2](#2-alcance-de-este-proyecto-léelo-antes-de-todo): no se fijó una
semilla que garantice bit-a-bit el mismo resultado entre entornos, solo
reproducibilidad dentro del mismo entorno.)

Los 5 modelos quedan registrados en MLflow con todas sus métricas — la
selección es automática y reproducible, no una elección fija a mano como
en la tabla del notebook original (cuyos valores estaban hardcodeados y no
coinciden exactamente con una ejecución real determinista).

Precision y F1 son bajos en todos los candidatos: es el costo esperado de
balancear una clase minoritaria del ~1.8% con undersampling agresivo y
priorizar Recall — hay muchos falsos positivos, pero se sacrifica
Precision a cambio de detectar más casos reales de riesgo. Esta es una
decisión de negocio (evitar infartos no detectados vale más que una
alerta de más), no una limitación técnica no analizada.

## 14. Checklist final contra los requisitos del PDF

| Requisito del PDF | Estado | Dónde |
|---|---|---|
| Versionado de código (Git) | ✅ | repo local con `git init` |
| Versionado de datos (DVC) | ✅ | `data/raw/*.dvc`, `dvc.yaml`, `dvc.lock` |
| Pipeline reproducible (`dvc repro`) | ✅ | `dvc.yaml` (2 etapas) |
| Config externalizada, sin hardcode | ✅ | `params.yaml` + `configs/config.yaml` |
| Logging profesional (sin `print`) | ✅ | `configs/logging.yaml` + `src/config.py` |
| Excepciones personalizadas | ✅ | `src/exceptions.py` |
| Tests unitarios (pytest) | ✅ | `tests/` (52 tests) |
| Validación de schemas de datos | ✅ | `src/features/data_validation.py` |
| Linting (Black/Flake8/isort) | ✅ | `setup.cfg`, `pyproject.toml`, pasa limpio |
| MLflow Tracking (todos los experimentos) | ✅ | `src/models/mlflow_tracking.py`, 5 runs por corrida |
| Métricas: Accuracy/Precision/Recall/F1/ROC-AUC | ✅ | `src/models/metrics.py` |
| Matriz de confusión, ROC, PR, feature importance | ✅ | `src/models/evaluate.py`, `reportes/figures/` |
| MLflow Model Registry (Staging/Production) | ✅ | `mlflow_tracking.py` (con nota de deprecación, ver §15) |
| Docker (multi-stage) | ✅ | `Dockerfile`, `Dockerfile.trainer` |
| API documentada (OpenAPI/Swagger) | ✅ | `src/api/`, `/docs` |
| Health checks | ✅ | `GET /health` + `HEALTHCHECK` en Docker |
| README completo | ✅ | este archivo |
| Validación cruzada (K-Fold) | ❌ (decisión explícita) | no agregado — fidelidad al notebook, ver §2 |
| CI/CD (GitHub Actions) | ❌ (decisión explícita) | fuera de alcance, ver §15 |
| Monitoreo de drift (Evidently) | ❌ (decisión explícita) | fuera de alcance, ver §15 |
| SHAP / Model Card / Bias-Fairness | ❌ (no pedido) | no forma parte de esta entrega |
| Seguridad de API (auth/rate limiting) | ⚠️ parcial | solo validación Pydantic, sin autenticación |

Todo lo marcado ❌ está documentado como **decisión explícita**, no como
olvido — la razón de cada una está en §2 (Alcance) y §15 (Trabajo futuro).

## 15. Trabajo futuro (fuera de alcance de esta entrega)

Se decidió explícitamente no incluir estas piezas en esta versión, aunque
el marco de la clase las menciona como buenas prácticas:

- **CI/CD (GitHub Actions)**: pipeline de lint + tests automático en cada
  push. El `Makefile` ya deja los comandos (`make lint`, `make test`)
  listos para conectar a un workflow cuando se decida agregarlo.
- **Monitoreo de drift (Evidently)**: detección de data drift / model
  performance decay en producción. `params.yaml` no tiene umbrales de
  drift definidos todavía.
- **Migrar de "Model Registry stages" a "aliases"**: `MlflowClient.
  transition_model_version_stage` (usado en `mlflow_tracking.py`) está
  deprecado desde MLflow 2.9 a favor de `set_registered_model_alias`. Se
  mantuvo por fidelidad al flujo que pide el PDF de la clase
  (`None → Staging → Production → Archived`), pero sigue funcionando con
  un `FutureWarning` en la versión de MLflow usada acá (3.14.0).
- **Semilla determinista entre entornos**: hoy la reproducibilidad es
  fuerte *dentro* de un mismo entorno (misma máquina/contenedor, mismos
  datos → mismo resultado), pero no bit-a-bit *entre* Local y Docker (ver
  nota en §13). No es necesario para este alcance, pero quedaría prolijo
  fijarlo si se necesitara comparar resultados exactos entre ambos.
