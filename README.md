Welcome to LogHawk
===================

<div align="center"><img src="https://raw.githubusercontent.com/dilshadmustafa/loghawk/main/loghawk_logo.jpg" width="50%"></div>


Introduction
-------------

**LogHawk** is an AI-powered AIOps platform for detecting production anomalies, correlating operational incidents, performing RAG-based root-cause analysis, and progressively automating remediation across cloud, Kubernetes, and other operational environments.

LogHawk started as a local, privacy-focused, detection-first Agentic RAG platform for security threat detection using multi-source logging and local LLMs. Its evolution is toward a broader **AIOps / Intelligent SRE platform** combining logs, metrics and traces with anomaly detection, incident intelligence, operational knowledge, AI-assisted RCA, and controlled automated remediation.

The platform supports private/local deployments on consumer-grade systems with 16GB or 32GB RAM as well as enterprise/cloud deployments using technologies such as Amazon Bedrock, Kubernetes, AWS and Temporal.

> **Core design principle:** **AI decides and explains; deterministic workflows execute, verify and, when necessary, roll back.**

### Your domain. Your evidence. Your investigation.

**LogHawk is evolving into an adaptable, evidence-driven investigation platform.**
Prompt Set and custom Skill authoring let teams shape how
AI investigates their data—using their terminology, procedures and specialist
knowledge.

Beyond IT operations, this approach could support **medical report review,
financial reconciliation, insurance claims analysis, manufacturing quality
investigations, supply-chain troubleshooting, compliance reviews and research
analysis**.

**Bring your domain expertise into the investigation, and review findings with
supporting evidence, contradictions, missing information and explicit
uncertainties.**

**Available today:** Prompt Set authoring, custom Skill authoring and management,
and explicit selection of built-in or custom Ready revisions through the Web UI.

#### Potential applications

| Field | How LogHawk could be adapted |
| --- | --- |
| **Healthcare and medical report review** | Compare extracted medical reports and laboratory results over time, highlight inconsistencies, and organize supporting evidence for qualified clinical review. |
| **Finance and payment operations** | Investigate transaction anomalies, reconciliation discrepancies and payment failures across records from multiple systems. |
| **Manufacturing and quality assurance** | Examine equipment events, inspection results and production records to investigate defects and potential failure relationships. |
| **Insurance claims review** | Assemble claim timelines, compare supporting records, and identify discrepancies or missing documentation for reviewer assessment. |
| **Supply chain and logistics** | Investigate delivery delays, inventory discrepancies and supplier issues using shipment histories and operational records. |
| **Compliance and internal audit** | Compare operational evidence against internal policies, document exceptions, and produce findings linked to their supporting records. |
| **Research and laboratory operations** | Compare experimental records, protocols and observations to investigate inconsistent results and identify evidence gaps. |

These are potential adaptations, requiring suitable data preparation,
domain-specific Skills, integrations and validation. Healthcare applications
support qualified professional review; they do not establish a diagnosis or
treatment recommendation.

### Project Goals

The long-term goal is to move LogHawk through:

**Observe → Detect → Correlate → Diagnose → Recommend → Remediate → Verify → Learn**

### Objectives And Features

> -   **Multi-source observability:** ingest logs from Elasticsearch, Splunk, files, JSON and CSV, with future support for metrics, traces and OpenTelemetry.
> -   **AI-powered log intelligence:** combine deterministic detection, machine learning and GenAI for operational and security analysis.
> -   **Detection-first anomaly detection:** detect volume, error-rate, HTTP 4xx/5xx, timeout, connection-error, authentication-failure and novel-event anomalies.
> -   **Feature-based detection:** normalize logs, aggregate them into time windows, engineer numerical features, establish baselines and apply statistical/time-series detectors plus Isolation Forest.
> -   **Incident correlation:** group related anomalies into coherent incidents instead of producing alert storms.
> -   **Security threat detection:** retain NIST, CVE and MITRE ATT&CK knowledge and security-focused RAG.
> -   **Operational RAG:** ingest runbooks, incident history, architecture documentation and troubleshooting material in addition to PDF/HTML/Markdown/CSV/JSON sources.
> -   **AI-assisted RCA:** generate incident summaries, probable root causes, supporting evidence, uncertainty and recommended actions from retrieved context.
> -   **Amazon Bedrock integration:** use managed GenAI for enterprise RAG, RCA, agent reasoning and tool selection.
> -   **Agentic AIOps:** allow an AI agent to investigate incidents and recommend actions through controlled tools.
> -   **Controlled remediation:** prepare and approve exact plan revisions, then let the owner execute registered tasks through the API coordinator and shared `lhrunner`, with saved receipts, verification and explicit rollback.
> -   **Big-data processing:** use PySpark for large-scale ingestion, normalization, aggregation and feature engineering.
> -   **Workflow automation:** use n8n for scheduled ingestion, knowledge refreshes, notifications and lightweight integrations.
> -   **Durable data pipeline:** use RustFS S3-compatible object storage as a local/cloud-neutral data boundary between ingestion, feature engineering, anomaly detection and downstream AI processing.

---

# LogHawk Architecture

## Core Architectural Principle

LogHawk separates **data processing**, **workflow orchestration**, **AI reasoning**, and **execution**.

The machine-learning and data-processing stages should remain independently executable Python/PySpark programs. Temporal coordinates those stages but does not contain their business logic.

```text
                         LogHawk
                            |
             +--------------+--------------+
             |                             |
             v                             v
       Data Processing              AI / Intelligence
       PySpark / ML                 LiteLLM / RAG / LLM
             |                             |
             +-------------+---------------+
                           |
                           v
                    Workflow Layer
                        Temporal
                           |
                           v
                    Execution Layer
                  Kubernetes / AWS / etc.
```

This separation allows LogHawk to run:

-   individual processing stages during development;
-   the train/detect pipeline through Temporal;
-   local inference through Ollama;
-   cloud inference through Amazon Bedrock;
-   lightweight external automation through n8n;
-   deterministic remediation through the API coordinator and shared `lhrunner`, without a Stage E Temporal worker.

---

# Stage-Based AIOps Architecture

The core LogHawk pipeline is divided into stages.

```text
                    LogHawk AIOps Pipeline

 Stage 0          Stage A             Stage B
 Ingestion        Feature             Anomaly
                  Engineering         Detection
    |                 |                   |
    v                 v                   v
 Raw Logs ------> PySpark ----------> IsolationForest
    |                 |                   |
    |                 v                   v
    |            Feature Parquet      Anomaly Results
    |                 |                   |
    +-----------------+-------------------+
                                      |
                                      v
                                  Stage C
                             Incident Intelligence
                                      |
                                      v
                                  Stage D
                                  AI / RAG
                                      |
                                      v
                                  Stage E
                               Remediation
```

The current implementation includes Identity Mapping and Stages A–C in the Temporal train/detect pipeline, Stage D evidence-driven RCA, and Stage E remediation planning, revision approval and direct task execution. Stage E runs through the API coordinator and shared `lhrunner`; it does not require a Temporal worker.

---

# Stage A — Identity Mapping and Feature Engineering

The current pipeline separates **training data** from **detection data** beneath one configurable batch folder. The folder name can be a date such as `2026-09-28` or any other single folder name such as `somefolder`.

```text
s3://<bucket>/<batch>/train/    Known-normal logs used to build group models
s3://<bucket>/<batch>/raw/      Logs to be scored for anomalies
```

Identity Mapping runs separately for each phase. Stage A reads all files in a phase, groups related filenames, combines each group, then writes one feature dataset per group.

### Identity Mapping

Identity Mapping is a Temporal activity. It creates one mapping JSON per input file under that phase's mapping tree:

```text
s3://<bucket>/<batch>/identitymapping/<train|raw>/<group>/
    identitymapping_<input-file-stem>.json
```

The mapping stores source details, identity roles, and field roles:

```json
{
  "source": {
    "raw_input_path": "...",
    "column_names": ["..."],
    "sample_row": {},
    "sample_rows": []
  },
  "identity_mapping": {
    "identity_columns": ["..."],
    "priority_order": ["..."],
    "recommended_entity_column": "...",
    "fallback_entity_id": "unknown-entity",
    "reason": "..."
  },
  "field_mapping": {
    "timestamp_column": "timestamp",
    "level_column": "level",
    "message_column": "message",
    "status_code_column": "status_code",
    "exception_column": "exception"
  }
}
```

Mappings use only actual source columns. Existing mappings are controlled by `LH_IDENTITY_MAPPING_SKIP_EXISTING`; `true` reuses an existing mapping and `false` regenerates it. Mapping generation must finish for every file before Stage A starts.

`LH_IDENTITY_MAPPING_USE_CACHE_FOR_GROUPS` optionally enables a shared identity-mapping cache for comma-separated, case-insensitive wildcard patterns matching normalized group names. For example, `invoice` matches the exact group, `invoice*` matches groups beginning with `invoice`, and `*` matches every group. On a cache miss, LogHawk samples the first file in the group and generates the mapping; later files reuse it without sampling or calling the LLM. The cache is shared by Train and Detect under `identitymapping/_schema_cache/<group>/`.

**Only enable caching for a group if you ensure that every file in that group has the same schema.** If files in a matched group may have dynamic or differing schemas, do not include that pattern in this setting; LogHawk will then use its normal per-file sampling and mapping behavior.

Supported input extensions are `.json`, `.json.gz`, `.jsonl`, `.jsonl.gz`, `.log`, `.log.gz`, `.csv`, and `.csv.gz`. CSV inputs must have a header row. Files whose names begin with `.` or `_` are skipped.

### Source-file grouping

LogHawk removes the supported extension, then strips a trailing number only when it follows `_` or `-`. This groups file batches while preserving names that do not use a separator:

| Input names | Group |
|---|---|
| `elasticsearch_db_1.log`, `elasticsearch_db_2.log` | `elasticsearch_db` |
| `elasticsearch-1.log`, `elasticsearch-2.log` | `elasticsearch` |
| `splunk1.log`, `splunk2.log` | `splunk1`, `splunk2` separately |

Each file keeps its own mapping. Stage A combines the normalized rows of every file in a group before producing that group's feature dataset.

### Stage A output and processing

```text
s3://<bucket>/<batch>/features/train/<group>/*.parquet
s3://<bucket>/<batch>/features/raw/<group>/*.parquet
```

Stage A loads and validates each file's mapping, normalizes the mapped timestamp, level, message, status-code, and exception fields, builds generic `entity_id`, and aggregates by entity and one-minute window. It writes one Parquet dataset per source group and phase.

Feature columns include:

```text
total_log_count, info_count, warning_count, error_count,
error_rate, warning_rate, http_4xx_count, http_5xx_count,
http_5xx_rate, timeout_count, timeout_rate,
connection_error_count, authentication_failure_count,
unique_exception_count, unique_error_message_count
```

Identity priority comes from the mapping; `service` is not assumed to be universal. Missing identity values use `unknown-entity`.

### S3 Protocol Convention

LogHawk deliberately distinguishes Python S3 access from Spark S3 access.

```text
Python / s3fs / fsspec
        |
        +--> s3://

Apache Spark / Hadoop
        |
        +--> s3a://
```

For example, Python can enumerate an input folder with `s3://<bucket>/<batch>/raw/`, while Spark reads the file through the equivalent `s3a://<bucket>/<batch>/raw/<file>` URI. Convert S3 paths before passing them to Spark; do not pass `s3://` directly to Spark.

### Stage A processing

Stage A reads every supported file in the selected phase, looks up that file's phase-specific mapping, normalizes mapped fields, builds generic `entity_id`, groups files by normalized source group, then aggregates by entity and one-minute window. The output is one Parquet dataset per group under `features/<phase>/<group>/`.

S3 Select is optional and can reduce input rows before identity mapping and feature engineering. See [S3 Select and environment configuration](#s3-select-and-environment-configuration) for its flags, filter syntax, supported input formats, and row-count logging.

Stage A feature columns include:

```text
total_log_count, info_count, warning_count, error_count,
error_rate, warning_rate, http_4xx_count, http_5xx_count,
http_5xx_rate, timeout_count, timeout_rate,
connection_error_count, authentication_failure_count,
unique_exception_count, unique_error_message_count
```

---

# Stage B — Train and Detect

Stage B has two distinct phases, selected through configuration. Train reads features made from `train/` and saves a separate detector bundle for every configured algorithm and source group. Detect reads features made from `raw/`, loads the matching bundles, scores the windows, and writes anomaly results. Detection data is not used to fit detector models or score calibration.

```text
features/train/<group>/ -> train model -> models/<group>/
features/raw/<group>/   -> load model -> anomalies/raw/<group>/
```

Each source group has a model set, and each selected algorithm has its own detector, scaler, and metadata. With one algorithm, Stage B uses its native anomaly decision and does not save ensemble calibration scores. With multiple algorithms, Stage B calibrates each detector's training scores to percentiles, takes their equal-weight mean, and marks a window anomalous when the combined score meets `LH_ENSEMBLE_THRESHOLD`.

Model artifacts are stored separately by algorithm:

```text
<batch>/models/<group>/model_set.json
<batch>/models/<group>/algorithms/<algorithm-id>/detector/model.joblib  # sklearn/PyOD
<batch>/models/<group>/algorithms/<algorithm-id>/detector/model.tl      # cuML
<batch>/models/<group>/algorithms/<algorithm-id>/scaler/scaler.npz
<batch>/models/<group>/algorithms/<algorithm-id>/metadata.json
<batch>/models/<group>/algorithms/<algorithm-id>/calibration/scores.npz  # ensembles only
```

Set `LH_ANOMALY_ALGORITHMS` to a comma-separated list to choose one or more detectors. Supported IDs and execution devices are:

| Algorithm ID | Backend | Device |
|---|---|---|
| `sklearn-isolationforest` | scikit-learn | CPU |
| `cuml-isolationforest` | cuML | GPU |
| `pyod-isolationforest`, `pyod-copod`, `pyod-ecod`, `pyod-hbos`, `pyod-knn`, `pyod-lof`, `pyod-ocsvm`, `pyod-pca` | PyOD | CPU |
| `pyod-autoencoder` | PyOD/PyTorch | CPU |
| `pyod-autoencoder-gpu` | PyOD/PyTorch | CUDA GPU |

For example:

```ini
LH_ANOMALY_ALGORITHMS=sklearn-isolationforest,pyod-copod
LH_ENSEMBLE_THRESHOLD=0.95
```

The algorithm ID determines its backend and device. When `LH_ANOMALY_ALGORITHMS` is empty, single-detector mode uses `LH_ANOMALY_BACKEND`, `LH_ANOMALY_ALGORITHM`, and `LH_ANOMALY_DEVICE`.

Anomaly output is:

```text
<batch>/anomalies/raw/<group>/anomaly_results.parquet
```

Stage B results preserve timestamp, generic entity metadata, available source metadata, `anomaly_score`, `is_anomaly`, severity, and reason. Ensemble results also include `detector_algorithms` and one normalized score column per selected detector. A deterministic burst rule also marks a window anomalous when either `error_count >= 10` and `error_rate >= 0.5`, or `http_5xx_count >= 10` and `http_5xx_rate >= 0.5`.

Stage C consumes the Detect anomaly outputs and writes correlated incidents to:

```text
<batch>/incidents/correlated_incidents.parquet
```

`LH_CORRELATION_WINDOW_MINUTES` configures the incident correlation window.

---

# Stage A → Stage B Stitching

Stage A and Stage B remain separate processing components.

Temporal orchestrates them using the durable S3-compatible data contract.

```text
                         Temporal
                            |
                            v
                    Identity Mapping
                         Activity
                            |
                            v
                    Raw File Mappings
                            |
                            v
                    Stage A Activity
                            |
                            v
                  +------------------+
                  | Grouped Features |
                  | Train and Raw    |
                  +------------------+
                            |
                            v
                    Stage B Activity
                            |
                            v
                  +------------------+
                  | Train models or |
                  | Raw anomalies   |
                  +------------------+
                            |
                            v
                         Stage C
```

The durable contracts are phase-specific:

```text
Train: train/ -> identitymapping/train/ -> features/train/ -> models/<group>/
Detect: raw/  -> identitymapping/raw/   -> features/raw/   -> anomalies/raw/<group>/ -> incidents/
```

Temporal does not replace PySpark or scikit-learn.

Instead:

```text
Temporal
   |
   +--> Identity Mapping
   |
   +--> waits for all mappings
   |
   +--> Stage A
   |
   +--> waits for Stage A completion
   |
   +--> Stage B
   |
   +--> waits for Stage B completion
   |
   +--> Stage C
```

This provides a clean separation between **workflow orchestration** and **data-processing logic**.

---

# Temporal Orchestration

Temporal is the primary workflow orchestration layer for the LogHawk core AIOps pipeline.

The current Temporal workflow uses the folder-based Train/Detect processing model:

```text
                    LogHawk Pipeline
                           |
                           v
              +-------------------------+
              | Identity Mapping        |
              | Activity                |
              +------------+------------+
                           |
                           v
              All mappings successful?
                           |
                           v
              +-------------------------+
              | Stage A                 |
              | Folder Feature          |
              | Engineering Activity    |
              +------------+------------+
                           |
                           v
              features/<phase>/<group>/
                           |
                           v
              +-------------------------+
              | Stage B                 |
              | Folder Anomaly          |
              | Detection Activity      |
              +------------+------------+
                           |
                           v
              anomalies/raw/<group>/
                           |
                           v
              +-------------------------+
              | Stage C                 |
              | Incident Correlation    |
              +------------+------------+
                           |
                           v
              +-------------------------+
              | Stage D                 |
              | AI / RAG / RCA           |
              +------------+------------+
                           |
                           v
              +-------------------------+
              | Policy / Approval       |
              +------------+------------+
                           |
                           v
              +-------------------------+
              | Stage E                 |
              | Remediation / Verify    |
              +-------------------------+
```

The diagram above shows the logical handoff between stages. The Temporal train/detect workflow ends after Stage C. RCA and approved remediation run separately through the API; the diagram does not mean one Temporal workflow executes Stages D and E.

## Current Temporal Activity Model

The `LogHawkTrainDetectPipeline` workflow uses `LH_TRAIN_PHASE` and `LH_DETECT_PHASE` to select work. When both are enabled, it completes Train before Detect. Train runs identity mapping and Stage A over `train/`, then fits and saves a detector bundle per selected algorithm and source group. Detect runs identity mapping and Stage A over `raw/`, loads each group's model set, scores the feature windows, then runs Stage C. Detect-only requires trained artifacts for every group and selected algorithm.

Run the worker and workflow starter from the repository root:

```powershell
python src\loghawk\workflows\temporal\worker.py
python src\loghawk\workflows\temporal\start_pipeline.py
```

Restart the worker after changing workflow or activity code so the running process loads the new modules. Configuration changes in `.env` take effect when the process that reads them is restarted.

### Temporal Reliability

Activities should use:

-   retries;
-   timeouts;
-   idempotent processing where practical;
-   clear failure propagation;
-   durable workflow state.

Identity Mapping must complete successfully before Stage A starts.

Stage A must complete before Stage B starts.

Stage B must complete before Stage C starts.

---

# Why Temporal Instead of n8n for Stage A → Stage B?

LogHawk deliberately separates the responsibilities of **Temporal** and **n8n**.

## Temporal

Temporal is used for the train/detect pipeline: identity mapping, feature engineering, anomaly detection and deterministic incident correlation. The API coordinates Stage D RCA and Stage E remediation separately.

It is appropriate for:

-   long-running workflows;
-   durable workflow state;
-   retries;
-   timeouts;
-   failure recovery;
-   auditability of pipeline activities.

The Stage A → Stage B pipeline therefore belongs primarily to Temporal.

```text
Temporal train/detect workflow
   |
   +--> Identity Mapping
   |
   +--> Stage A
   |
   +--> Stage B
   |
   +--> Stage C

API
   |
   +--> Stage D: RCA
   |
   +--> Stage E: approved direct remediation through lhrunner
```

## n8n

n8n is used for lightweight automation and external integrations.

Examples:

```text
Scheduled ingestion
       |
       v
      n8n
       |
       +--> Webhook
       +--> API
       +--> Notification
       +--> Knowledge refresh
       +--> Slack
       +--> Email
       +--> Jira
```

n8n can also trigger a LogHawk Temporal workflow.

For example:

```text
             n8n
              |
       Scheduled trigger
              |
              v
       LogHawk API
              |
              v
          Temporal
              |
              v
       AIOps Workflow
```

Therefore:

> **n8n triggers and integrates; Temporal orchestrates and guarantees the core workflow.**

---

# RustFS S3 / MINIO S3 / AWS S3 as the Data Boundary

RustFS provides the local S3-compatible object-storage layer for the current development environment.

The object-storage boundary allows the processing stages to remain loosely coupled.

```text
                         S3-Compatible Storage
                         RustFS / MINIO / AWS
                                |
              +-----------------+-----------------+
              |                 |                 |
              v                 v                 v
             raw            features          anomalies
              |                 |                 |
              v                 v                 v
        Identity Map         Stage A           Stage B
                                                   |
                                                   v
                                               Stage C/D
```

### Current folder convention

`<batch>` is one configurable folder component; it may be a date such as `2026-09-28` or a name such as `somefolder`. Training and detection logs are kept separate. Source groups are derived by removing the supported extension and stripping a trailing number only when preceded by `_` or `-`.

```text
s3://<bucket>/<batch>/
    +-- train/<training log files>
    +-- raw/<logs to detect>
    +-- identitymapping/
    |   +-- train/<group>/identitymapping_<input-stem>.json
    |   +-- raw/<group>/identitymapping_<input-stem>.json
    +-- features/
    |   +-- train/<group>/*.parquet
    |   +-- raw/<group>/*.parquet
    +-- models/<group>/
    |   +-- model_set.json
    |   +-- algorithms/<algorithm-id>/detector/model.joblib  # sklearn/PyOD
    |   +-- algorithms/<algorithm-id>/detector/model.tl      # cuML
    |   +-- algorithms/<algorithm-id>/scaler/scaler.npz
    |   +-- algorithms/<algorithm-id>/metadata.json
    |   +-- algorithms/<algorithm-id>/calibration/scores.npz  # ensembles only
    +-- anomalies/raw/<group>/anomaly_results.parquet
    +-- incidents/correlated_incidents.parquet
```

For example, `elasticsearch_db_1.log` and `elasticsearch_db_2.log` belong to group `elasticsearch_db`; `elasticsearch-1.log` belongs to `elasticsearch`; `splunk1.log` remains a distinct group. Each input file has its own identity mapping, while Stage A combines files in the same group before writing features.

### Stage-to-stage contracts

```text
Train: <batch>/train/ -> identitymapping/train/ -> features/train/ -> models/
Detect: <batch>/raw/  -> identitymapping/raw/   -> features/raw/   -> anomalies/raw/ -> incidents/
```

### S3 URI convention

Python filesystem operations use:

```text
s3://
```

Spark/Hadoop operations use:

```text
s3a://
```

This allows RustFS to remain the common object-storage boundary while respecting the filesystem implementation used by each processing engine.

### S3 Select and environment configuration

Configuration is loaded from the repository-root `.env` file by `src/loghawk/config.py`. These variables control the current Train/Detect and S3 Select behavior:

| Variable | Purpose | Values/default |
|---|---|---|
| `LH_S3_BUCKET` | S3 bucket | Defaults to `loghawk-data` |
| `LH_S3_BATCH_FOLDER` | One batch folder beneath the bucket | Defaults to `2026-09-28`; any single folder name is allowed |
| `LH_S3_ENDPOINT` | RustFS/Internal S3 endpoint | Defaults to `http://localhost:9000` |
| `LH_S3_ACCESS_KEY_ID`, `LH_S3_SECRET_ACCESS_KEY`, `LH_S3_REGION` | RustFS/Internal S3 credentials and region | AWS credential and region variables are fallbacks |
| `LH_EXTERNAL_DATA_USE` | Read Train/Raw inputs from external S3 URLs | `true` / `false`, default `false` |
| `LH_EXTERNAL_DATA_TRAIN`, `LH_EXTERNAL_S3BUCKET_REGIONS_TRAIN` | Train input URLs and their corresponding regions | Multiple S3 URLs and matching AWS regions, comma-separated in the same order; list lengths must match |
| `LH_EXTERNAL_DATA_RAW`, `LH_EXTERNAL_S3BUCKET_REGIONS_RAW` | Raw/Detect input URLs and their corresponding regions | Multiple S3 URLs and matching AWS regions, comma-separated in the same order; list lengths must match |
| `LH_EXTERNAL_S3_ENDPOINT` | Endpoint for external S3-compatible storage | Leave blank for AWS S3 |
| `LH_EXTERNAL_S3_ACCESS_KEY_ID`, `LH_EXTERNAL_S3_SECRET_ACCESS_KEY` | Optional external S3 credentials | Set both, or leave both blank to use the AWS credential provider chain |
| `LH_S3_INPUT_FILENAMES` | Input filename wildcard allowlist for Identity Mapping and Stage A | Comma-separated patterns; empty means all supported files |
| `LH_S3_SELECT_SKIP_FILENAMES` | Filenames that must bypass S3 Select | Comma-separated wildcard patterns |
| `LH_TRAIN_PHASE` | Run mapping, Stage A, and model training on `<batch>/train/` | `true` / `false`, default `false` |
| `LH_DETECT_PHASE` | Run mapping, Stage A, detection, and Stage C on `<batch>/raw/` | `true` / `false`, default `false` |
| `LH_IDENTITY_MAPPING_SKIP_EXISTING` | Reuse an existing per-file mapping | `true` / `false`, default `false` |
| `LH_IDENTITY_MAPPING_USE_CACHE_FOR_GROUPS` | Reuse one schema mapping for groups matching wildcard patterns. Use only for groups with a fixed schema. | Comma-separated, case-insensitive group patterns; blank means per-file behavior |
| `LH_IDENTITY_MAPPING_SAMPLE_STRATEGY` | Mapping sample selection | `reservoir` or `first`, default `reservoir` |
| `LH_IDENTITY_MAPPING_SAMPLE_SIZE` | Rows retained for mapping | Positive integer, default `10` |
| `LH_IDENTITY_MAPPING_SAMPLE_SEED` | Reproducible reservoir sample seed | Integer, default `42` |
| `LH_S3_SELECT_SUPPORTED` | Declare S3 Select supported by the store | `true` / `false`, default `false` |
| `LH_EXTERNAL_S3SELECT_SUPPORT` | Declare S3 Select supported by external storage | `true` / `false`, default `false` |
| `LH_S3_SELECT_USE_TRAIN_PHASE` | Enable S3 Select for Train input | `true` / `false`, default `false` |
| `LH_S3_SELECT_USE_DETECT_PHASE` | Enable S3 Select for Detect input | `true` / `false`, default `false` |
| `LH_S3_SELECT_RECORD_FILTER` | Filename-pattern filter-in rules mapping columns to allowed values | Unset/blank means no row filter; `{"default":{}}` or omitting `default` leaves files with no matching filename rule unfiltered |
| `LH_CORRELATION_WINDOW_MINUTES` | Stage C correlation window | Positive integer, default `5` |

Example `.env` settings for internal RustFS and external AWS S3 (keep real credentials local and do not commit secrets):

```ini
LH_S3_BUCKET=loghawk-data
LH_S3_BATCH_FOLDER=somefolder
LH_S3_ENDPOINT=http://localhost:9000
LH_S3_ACCESS_KEY_ID=rustfsadmin
LH_S3_SECRET_ACCESS_KEY=rustfsadmin
LH_S3_REGION=us-east-1

# External AWS S3 input locations. Each region corresponds to the URL
# at the same position in its comma-separated list.
LH_EXTERNAL_DATA_USE=true
LH_EXTERNAL_DATA_TRAIN=s3://my-log-bucket/,s3://mybucket2/somefolder/,s3://anotherbucket3/examplefolder/
LH_EXTERNAL_S3BUCKET_REGIONS_TRAIN=us-east-1,us-west-2,us-east-2
LH_EXTERNAL_DATA_RAW=s3://k8s-logs/elasticsearch/,s3://some-bucket/
LH_EXTERNAL_S3BUCKET_REGIONS_RAW=us-east-2,us-west-1
LH_EXTERNAL_S3_ENDPOINT=
LH_EXTERNAL_S3_ACCESS_KEY_ID=
LH_EXTERNAL_S3_SECRET_ACCESS_KEY=

LH_TRAIN_PHASE=true
LH_DETECT_PHASE=true
LH_S3_SELECT_SUPPORTED=true
LH_EXTERNAL_S3SELECT_SUPPORT=true
LH_S3_SELECT_USE_TRAIN_PHASE=true
LH_S3_SELECT_USE_DETECT_PHASE=true
LH_S3_SELECT_RECORD_FILTER='{"default":{},"elasticsearch-*.json":{"level":["WARN","ERROR"]},"invoice-*.csv":{"level":["WARN","ERROR"]},"somelogfile-*.jsonl":{"level":["WARN","ERROR"],"service":["some_service", "another_service"]}}'
LH_S3_INPUT_FILENAMES="*.*,elasticsearch-*.log,k8slogs-*.log,metrics*,trace*,perf*,health*,status*,heartbeat*"
LH_S3_SELECT_SKIP_FILENAMES=metrics*,trace*,perf*,health*,status*,heartbeat*
LH_IDENTITY_MAPPING_SAMPLE_STRATEGY=reservoir
LH_IDENTITY_MAPPING_SAMPLE_SIZE=10
LH_IDENTITY_MAPPING_SAMPLE_SEED=42
LH_IDENTITY_MAPPING_SKIP_EXISTING=false
LH_IDENTITY_MAPPING_USE_CACHE_FOR_GROUPS=invoice*,k8slogs
LH_CORRELATION_WINDOW_MINUTES=5
```

When `LH_EXTERNAL_DATA_USE=true`, Identity Mapping and Stage A read inputs from the phase-specific external URLs. The number and order of region entries must match the URLs. For standard AWS S3, leave `LH_EXTERNAL_S3_ENDPOINT` blank; LogHawk builds the regional AWS endpoint from each URL's region. External credentials may be provided with both `LH_EXTERNAL_S3_ACCESS_KEY_ID` and `LH_EXTERNAL_S3_SECRET_ACCESS_KEY`, or left blank to use the AWS credential provider chain. Mapping and feature outputs remain in LogHawk's internal RustFS bucket.

`LH_S3_INPUT_FILENAMES` is a case-insensitive wildcard allowlist applied to discovered filenames in Identity Mapping and Stage A. An empty value processes all supported filenames. `LH_S3_SELECT_SKIP_FILENAMES` bypasses S3 Select for matching filenames; those files still use the normal reader. Supported filename extensions are `.json`, `.jsonl`, `.log`, `.csv`, and their supported `.gz` forms, including `.json.gz`, `.jsonl.gz`, `.log.gz`, and `.csv.gz`. CSV inputs must have a header row. S3 Select is used only for uncompressed `.json`, `.jsonl`, and `.csv` files. S3 Select is not used for `.log` files. Compressed inputs use the normal reader. A matching extension does not by itself make an arbitrary content format parseable. For example, Prometheus exposition text is not parsed as structured metrics just because it is stored with a `.log` extension.

S3 Select is used only when the applicable internal or external support flag and phase-use flag are enabled, and the input is an eligible uncompressed JSON, JSONL, or headered CSV object not matched by `LH_S3_SELECT_SKIP_FILENAMES`. `LH_S3_SELECT_RECORD_FILTER` is a JSON object whose keys are case-insensitive filename patterns and whose values map actual input column names to lists of allowed string values. A matching filename rule replaces `default`; exact filename matches take precedence over wildcard matches, and the most specific matching wildcard wins. Across columns, conditions are ANDed; values within each column are ORed. String values are compared case-insensitively, and `WARN` also matches `WARNING` for `level`, `severity`, and `log_level` columns. If no filename-specific rule matches, an empty `{"default":{}}` or an omitted `default` means S3 Select returns all records without a row filter. Identity Mapping applies the S3 Select rule before reservoir sampling, then derives the mapping from the filtered sample. Stage A applies the same rule to its input. If both phase flags are true, Train runs before Detect. At least one phase flag must be true. Train-only fits models; Detect-only requires saved models. Row counts report records returned by the active S3 Select stream and do not trigger an extra count read.

---

# End-to-End AIOps Flow

```text
Data Sources
 Logs | Metrics | Traces | Kubernetes | AWS
                |
                v
       Ingestion / Collection
          n8n / OTel / APIs
                |
                v
            RustFS S3 / MINIO S3 / AWS S3
                |
                v
       +--------------------+
       | Stage A            |
       | Feature Engineering|
       | PySpark             |
       +---------+----------+
                 |
                 v
          Feature Parquet
                 |
                 v
       +--------------------+
       | Stage B            |
       | Anomaly Detection  |
       | Isolation Forest   |
       | Statistical Models |
       +---------+----------+
                 |
                 v
          Anomaly Results
                 |
                 v
       +--------------------+
       | Stage C            |
       | Incident           |
       | Correlation        |
       +---------+----------+
                 |
                 v
       +--------------------+
       | Stage D            |
       | RAG / AI RCA       |
       | LiteLLM             |
       +---------+----------+
                 |
                 v
       +--------------------+
       | Policy / Approval  |
       +---------+----------+
                 |
                 v
       +--------------------+
       | Stage E            |
       | API coordinator    |
       | lhrunner tasks     |
       +---------+----------+
                 |
                 v
             Verification
              /         \
         Passed       Failed / unknown
            |              |
         Complete        Pause
                           |
                  Explicit verification
                  retry or reviewed rollback
```

---

# System Responsibilities

-   **RustFS S3 / MINIO S3 / AWS S3** — local S3-compatible or AWS cloud S3 object storage and durable data boundary between processing stages.
-   **LanceDB** — RAG retrieval store for embeddings, searchable knowledge chunks, incident evidence and associated metadata.
-   **DuckDB** — structured analytical storage and conversation history, including chat sessions, messages, agent/tool history and incident/history records.
-   **PySpark** — large-scale ingestion, parsing, normalization, aggregation and feature engineering.
-   **scikit-learn Isolation Forest** — initial machine-learning anomaly detection.
-   **Statistical/EWMA detectors** — explainable baseline and time-series anomaly detection.
-   **Temporal** — durable orchestration of the train/detect pipeline through Stage C.
-   **API remediation coordinator and lhrunner** — owner-confirmed execution of approved Stage E revisions, task receipts, deterministic verification and explicit rollback; no Stage E Temporal worker.
-   **n8n** — scheduling, ingestion triggers, knowledge refreshes, notifications and lightweight integrations.
-   **LiteLLM** — unified LLM gateway/router for local and cloud inference.
-   **Ollama + Gemma 2 (`gemma2:latest`)** — local/private LLM inference for development, offline use and privacy-sensitive workloads.
-   **Amazon Bedrock** — managed enterprise GenAI for production/cloud RCA, RAG and agent reasoning.
-   **Kubernetes / AWS / Terraform** — remediation targets.

---

# LLM Gateway and Model Architecture

LogHawk uses **LiteLLM as the model gateway** so the application does not need to be tightly coupled to a single LLM provider.

LiteLLM provides a unified interface for multiple model providers and can provide routing, retries/fallbacks, authentication hooks, logging and cost tracking.

### Provider and `.env` configuration

LLM and embedding settings are loaded from the repository-root `.env` by `src/loghawk/config.py`. Restart the worker, assistant, or UI process after changing these settings.

| Variable | Purpose |
|---|---|
| `LH_LLM_PROVIDER` | Chat provider: `ollama`, `bedrock`, or `azure_ai`. `microsoft_foundry` is accepted as an alias for `azure_ai`. |
| `LH_LLM_MODEL` | Chat model name or provider model ID. |
| `LH_LLM_CODEASSIST_MODEL` | Optional dedicated model for task artifact drafting; blank uses `LH_LLM_MODEL`. |
| `LH_LLM_CODEASSIST_MAX_TOKENS` | Maximum output tokens for code-assistant responses; default `4096`. |
| `LH_LLM_BASE_URL` | Provider endpoint. For Ollama, use the server root, such as `http://localhost:11434`, without `/api/chat`. |
| `LH_LLM_API_KEY` | Provider API key; leave blank for Ollama or Bedrock using the AWS credential chain. |
| `LH_LLM_TIMEOUT_SECONDS` | Timeout for each shared LiteLLM chat or embedding request; default `300` seconds. RCA tool-loop timeouts are separate. |
| `LH_LLM_FALLBACK_MODELS` | Optional comma-separated chat fallback models. |
| `LH_EMBEDDING_MODEL` | Embedding model. For Ollama, use a LiteLLM model name such as `ollama/nomic-embed-text`. |
| `LH_EMBEDDING_BASE_URL` | Embedding endpoint; defaults to `LH_LLM_BASE_URL`. |
| `LH_EMBEDDING_API_KEY` | Embedding API key; defaults to `LH_LLM_API_KEY`. |
| `LH_EMBEDDING_BATCH_SIZE` | Embedding request batch size; default `32`. |

**Where this timeout applies:**

| Surface | Screens and actions |
|---|---|
| Web UI | **RAG Operations** question answering and the embeddings used when indexing uploaded or scraped documents; **Tasks & Collectors** task artifact drafting; **RCA Chat** only when collector tool calling is disabled. |
| Hawk Console | **LLM Terminal** ordinary chat when collector tool calling is disabled, RAG-backed questions and their embeddings, and AI-proposed shell commands requested with **/command**. |

When collector tool calling is enabled, RCA model turns use LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS, the active investigation loop uses LH_LLM_TOOL_TIMEOUT_SECONDS, and the selected Reasoning model generates the final assessment and uses LH_LLM_REASONING_TIMEOUT_SECONDS for that call and each retry. During an investigation RAG search, retrieval is also bounded by the remaining investigation budget; its query-embedding request is capped by LH_LLM_TIMEOUT_SECONDS. This setting does not limit collector runs, task execution, or the shell command after it is approved and run.

For Bedrock, configure the AWS region with `AWS_REGION` or `AWS_DEFAULT_REGION` and provide AWS credentials through the usual AWS credential chain. For Azure AI / Microsoft Foundry, configure the endpoint and key through `LH_LLM_BASE_URL` and `LH_LLM_API_KEY`.

Example local Ollama configuration:

```ini
LH_LLM_PROVIDER=ollama
LH_LLM_MODEL=llama3.2:3b
LH_LLM_BASE_URL=http://localhost:11434
LH_LLM_API_KEY=
LH_LLM_TIMEOUT_SECONDS=300
LH_LLM_FALLBACK_MODELS=
LH_EMBEDDING_MODEL=ollama/nomic-embed-text
LH_EMBEDDING_BASE_URL=http://localhost:11434
LH_EMBEDDING_API_KEY=
LH_EMBEDDING_BATCH_SIZE=32
```

Document ingestion and retrieval must use the same embedding model. After changing embedding models, rebuild the configured LanceDB table with `python -m loghawk.admin.rebuild_lancedb`.

The local provider is **Ollama**; select its chat model with `LH_LLM_MODEL`. The cloud/enterprise options include **Amazon Bedrock** and **Azure AI / Microsoft Foundry**.

```text
                         LogHawk AIOps
                              |
                              v
                    +-------------------+
                    |    LLM Gateway    |
                    |      LiteLLM      |
                    +---------+---------+
                              |
                  +-----------+-----------+
                  |                       |
                  v                       v
        +------------------+     +----------------------+
        | Local / Private  |     | Cloud / Enterprise   |
        |                  |     |                      |
        | Ollama           |     | Amazon Bedrock       |
        | Configured model |     | Claude / Nova /      |
        | LH_LLM_MODEL     |     | other supported      |
        +------------------+     | foundation models   |
                  |               +----------------------+
                  v                       |
             Local inference              |
             Windows / GPU                |
                  |                       |
                  +-----------+-----------+
                              |
                              v
                    Structured AI response
                              |
                              v
                    LogHawk RCA / Agent
```

## Local Mode

```text
LogHawk
   |
   v
LiteLLM
   |
   v
Ollama
   |
   v
Configured Ollama model
(LH_LLM_MODEL)
```

Local mode is intended for development, privacy-sensitive workloads, experimentation and environments where cloud inference is undesirable.

## AWS Mode

```text
LogHawk
   |
   v
LiteLLM
   |
   v
Amazon Bedrock
   |
   +--> Enterprise foundation model
   |
   +--> Managed inference
   |
   +--> Production RAG / RCA / agents
```

## Model Switching

The application should call **LiteLLM rather than Ollama or Bedrock directly** wherever practical.

```text
                  LogHawk AI request
                         |
                         v
                     LiteLLM
                    /       \
                   /         \
          local profile     cloud profile
               |                  |
            Ollama             Bedrock
               |                  |
     Configured model      enterprise model
```

This allows the same provider-neutral application paths to use the configured local Ollama model or a cloud-hosted model.

The model-selection policy can later support:

-   local-first inference;
-   cloud fallback;
-   task-specific model routing;
-   cost-aware routing;
-   privacy-aware routing;
-   retry/fallback between model deployments.

---

# Provider-Neutral Application Contract

LogHawk's RCA and agent layers should depend on the **LiteLLM endpoint/model alias**, rather than provider-specific SDK calls.

```text
LogHawk application
        |
        | OpenAI-compatible request
        v
     LiteLLM
        |
   +----+----+
   |         |
   v         v
Ollama     Bedrock
Gemma 2    managed model
```

The model/provider configuration is therefore infrastructure configuration rather than application business logic.

---

# Reference Architecture

```text
                              LOGHAWK
                                 |
        +------------------------+------------------------+
        |                        |                        |
        v                        v                        v
 Observability               Security                Knowledge
Logs/Metrics/Traces       NIST/CVE/ATT&CK          Runbooks/History
        |                        |                        |
        +------------------------+------------------------+
                                 |
                                 v
                         Ingestion / Collection
                           n8n / OpenTelemetry
                                 |
                                 v
                          RustFS S3 / MINIO S3 / AWS S3
                                 |
                                 v
                      +---------------------+
                      | Stage A              |
                      | PySpark              |
                      | Feature Engineering  |
                      +----------+-----------+
                                 |
                                 v
                          Feature Parquet
                                 |
                                 v
                      +---------------------+
                      | Stage B              |
                      | Isolation Forest     |
                      | Statistical Detection|
                      +----------+-----------+
                                 |
                                 v
                          Anomaly Results
                                 |
                                 v
                      +---------------------+
                      | Stage C              |
                      | Incident Correlation |
                      +----------+-----------+
                                 |
                    +------------+------------+
                    |                         |
                    v                         v
                 DuckDB                    LanceDB
          history/analytics          RAG/vector retrieval
                    |                         |
                    +------------+------------+
                                 |
                                 v
                        AIOps Intelligence
                    Detection / Correlation / RCA
                                 |
                         +-------+-------+
                         |               |
                         v               v
                      LiteLLM            n8n
                   LLM Gateway     external automation
                         |
                +--------+--------+
                |                 |
                v                 v
             Ollama          Amazon Bedrock
           Gemma 2           Enterprise GenAI
         gemma2:latest          cloud
                |                 |
                +--------+--------+
                         |
                         v
                    Policy Gate
                         |
                         v
                 API coordinator
                 lhrunner task execution
                         |
                  +------+------+
                  |      |      |
                  v      v      v
                 AWS     K8s   Terraform
                  \      |      /
                   +-----+-----+
                         |
                         v
                    Verification
                         |
                         v
                   Incident History
                         |
                         +------> DuckDB / Parquet
                         |
                         +------> LanceDB evidence / RAG
```

---

# Anomaly Detection Pipeline

Raw log text is not sent directly into a machine-learning anomaly detector.

LogHawk first normalizes and aggregates events into service/time-window feature vectors.

```text
Raw Logs
   |
   v
Parse + Normalize
   |
   v
1-minute aggregation per service
   |
   v
+----------------------------------+
| total_log_count                  |
| error_count / error_rate         |
| warning_count                    |
| HTTP 4xx / 5xx / 5xx_rate       |
| timeout_count                    |
| connection_error_count           |
| authentication_failure_count     |
| unique_exception_count           |
| unique_error_message_count       |
+----------------+-----------------+
                 |
                 v
     +-----------+-----------+
     |                       |
     v                       v
Rolling/EWMA/Statistical   Isolation Forest
     |                       |
     +-----------+-----------+
                 v
          Anomaly Score
                 |
                 v
       Evidence + Reason
```

## Initial Detector Types

1.  Volume anomaly
2.  Error-rate anomaly
3.  HTTP 4xx/5xx anomaly
4.  Timeout anomaly
5.  Connection-error anomaly
6.  Authentication-failure anomaly
7.  Novel-event anomaly
8.  Isolation Forest multivariate anomaly

---

# Incident Correlation Flow

Stage C consumes the anomaly results produced by Stage B.

```text
Anomaly A ---+
Anomaly B ---+--> same service/time/dependency? --> Correlation Engine
Anomaly C ---+                                      |
Anomaly D ---+                         +------------+------------+
                                       |                         |
                                    Related                  Unrelated
                                       |                         |
                                       v                         v
                                  One Incident             Separate Incident
                                       |
                                       v
                                Severity + Summary
```

Suggested lifecycle:

```text
OPEN
  |
  v
INVESTIGATING
  |
  v
REMEDIATING
  |
  v
VERIFYING
  |
  +------> RESOLVED
  |
  +------> ROLLED_BACK
  |
  +------> ESCALATED
```

---

# AI Root-Cause Analysis Flow

```text
Incident
  |
  +--> anomaly features
  +--> relevant logs
  +--> metrics/traces
  +--> similar incidents
  +--> runbooks
  +--> service/change metadata
  +--> security knowledge
             |
             v
        Retrieval / RAG
             |
             v
        LiteLLM
             |
       +-----+-----+
       |           |
       v           v
    Ollama      Bedrock
       |           |
       +-----+-----+
             |
             v
       Structured RCA
       /           \
      v             v
Root-cause       Recommended
hypothesis       remediation
```

RCA should distinguish:

-   **observed evidence**;
-   **likely explanation**;
-   **uncertainty**;
-   **alternative hypotheses**;
-   **recommended action**.

The AI should not directly execute high-impact infrastructure actions without the appropriate policy and workflow controls.

---

# Stage E — Controlled Remediation

AI proposes a plan from a frozen RCA basis. The owner prepares concrete inputs and
an explicit execution mode. An Administrator or Power User approves that exact
saved revision and hash; only its owner can submit execution.

```text
Saved RCA basis
   |
   v
AI remediation plan and inspected task contracts
   |
   v
Owner prepares inputs and Dry run or Execute mode
   |
   v
Save prepared revision
   |
   v
Administrator / Power User approves exact revision
   |
   v
Owner confirms one step or all steps
   |
   v
API background coordinator
   |
   v
Validate current task approval, enablement, policy,
pinned version, argument schema and artifact hashes
   |
   v
Shared lhrunner executes registered task
   |
   +--> Dry run: save preview outcome; no recovery claim
   |
   +--> Execute: save change receipt, then run reviewed verification
                          |
                    +-----+-----+
                    |           |
                  Passed    Failed / unknown
                    |           |
                 Complete      Pause
                                |
                  Explicit verification retry or
                  reviewed rollback when permitted
```

Both built-in and custom tasks use the existing shared runner. Collectors used
for verification follow that same execution path. Plan approval does not bypass
task-version approval, enabled status, execution policy or current contract checks.

There is **no Temporal worker, task queue or Temporal workflow for Stage E**.
The API background coordinator records execution claims, task Run IDs, receipts
and outcomes in the application database. It does not provide Temporal-style
automatic resumption after a process interruption. Uncertain mutation outcomes
are retained as UNKNOWN and are not automatically replayed.

Verification evaluates the saved, reviewed predicates against collector results.
A failed check pauses execution; rollback is an explicit owner action. Automatic
compensation and escalation are not implemented. The available actions are the
registered remediation, rollback and collector tasks discovered and inspected
during planning; a conceptual tool name does not create an executable task.

---

# Data Contracts Between Stages

A major design principle is that every stage should have a well-defined input/output contract.

```text
Stage A

raw/
   |
   v
features/

Stage B

features/
   |
   v
anomalies/

Stage C

anomalies/
   |
   v
incidents/

Stage D

incidents/
   +
logs/metrics/traces
   +
RAG knowledge
   |
   v
RCA

Stage E

Frozen RCA basis and inspected task contracts
   +
Prepared revision, explicit mode and revision approval
   |
   v
Owner-confirmed API execution through lhrunner
   |
   v
Task receipts, verification results and execution history
```

This allows every stage to be:

-   independently developed;
-   independently tested;
-   independently executed;
-   retried independently;
-   replaced without redesigning the entire system.

---

# n8n vs Temporal

| Capability | n8n | Temporal |
|---|---|---|
| Scheduled ingestion | Yes | Possible |
| Webhooks | Yes | Possible |
| SaaS integrations | Strong | Not primary purpose |
| Notifications | Strong | Possible |
| Knowledge refresh | Yes | Possible |
| Lightweight automation | Strong | Possible |
| Long-running workflows | Limited compared with Temporal | Strong |
| Durable workflow state | Not its primary role | Strong |
| Workflow retries | Yes | Strong |
| Timeout management | Yes | Strong |
| Human approval/wait states | Possible | Strong |
| Compensation/rollback workflows | Possible | Strong |
| Mission-critical remediation | Not primary role | Strong |
| Kubernetes remediation orchestration | Possible | Strong |
| Auditability of workflow state | Good | Strong |
| Core LogHawk AIOps pipeline | Supporting role | Primary orchestration layer |

This capability comparison describes the orchestration tools in general. LogHawk's current Stage E uses its API coordinator and shared `lhrunner`, rather than a Temporal worker.

### Architectural Rule

```text
n8n
 |
 +--> Trigger
 +--> Integrate
 +--> Notify
 +--> Schedule
 +--> Refresh

Temporal train/detect pipeline
 |
 +--> Identity Mapping
 +--> Stage A
 +--> Stage B
 +--> Stage C
 +--> Activity retries and timeouts

API Stage E coordinator and lhrunner
 |
 +--> Validate exact prepared revision and approval
 +--> Execute owner-confirmed registered tasks
 +--> Save task receipts and audit records
 +--> Evaluate reviewed verification predicates
 +--> Pause on failed or uncertain outcomes
 +--> Run explicitly requested verification retry or rollback
```

---

# Technology Responsibilities

| Component | Responsibility |
|---|---|
| Elasticsearch / Splunk / Files / JSON / CSV | Log sources |
| OpenTelemetry | Future logs/metrics/traces integration |
| RustFS S3 / MINIO S3 / AWS S3 | Local S3-compatible or AWS cloud S3 object storage and stage-to-stage data boundary |
| PySpark | Big-data ingestion, aggregation and feature engineering |
| DuckDB / Parquet | Structured analytics, conversation history and operational history storage |
| LanceDB | RAG retrieval: embeddings, searchable text, metadata and hybrid vector/keyword search |
| Statistical/EWMA detectors | Explainable baseline detection |
| scikit-learn Isolation Forest | Initial ML anomaly detection on aggregated features |
| Temporal | Durable train/detect pipeline orchestration through Stage C |
| API coordinator and lhrunner | Approved direct Stage E task execution, receipts, verification and explicit rollback |
| LiteLLM | Unified LLM gateway/router for local and cloud models |
| Ollama | Local/private LLM inference; select the model with `LH_LLM_MODEL` |
| Amazon Bedrock | Managed enterprise GenAI, RAG, RCA and agent reasoning |
| n8n | Scheduling, triggers, notifications and lightweight automation |
| Kubernetes / AWS / Terraform | Remediation targets |

---

# Recommended Project Structure

The project maintains separation between processing logic, identity mapping, workflow orchestration, AI/RAG, and integrations.

```text
loghawk/
|
+-- src/
|   +-- loghawk/
|       |
|       +-- config.py
|       |
|       +-- ingestion/
|       |
|       +-- identity_mapping/
|       |   +-- identity_mapping5.py
|       |
|       +-- feature_engineering/
|       |   +-- pyspark_s3_feature_engineering7.py
|       |
|       +-- anomaly_detection/
|       |   +-- scikit_s3_isolation_forest5.py
|       |   +-- statistical.py
|       |
|       +-- correlation/
|       |   +-- event_correlation.py
|       |
|       +-- rag/
|       |   +-- retrieval.py
|       |
|       +-- ai/
|       |   +-- rca.py
|       |   +-- agent.py
|       |
|       +-- workflows/
|       |   +-- temporal/
|       |       +-- workflows.py
|       |       +-- activities.py
|       |       +-- worker.py
|       |       +-- start_pipeline.py
|       |
|       +-- integrations/
|           +-- n8n/
|           +-- kubernetes/
|           +-- aws/
|
+-- data/
|   +-- db/
|
+-- admin/
|
+-- tests/
|
+-- AGENTS.md
+-- README.md
```

The important architectural rule is:

```text
identity_mapping/
        |
        +--> maps source fields to logical identity

feature_engineering/
        |
        +--> contains Stage A processing logic

anomaly_detection/
        |
        +--> contains Stage B processing logic

incident/
        |
        +--> contains Stage C correlation logic

ai/ + rag/
        |
        +--> contains Stage D intelligence/RCA logic

workflows/temporal/
        |
        +--> orchestrates Stage A, B, C, D and E
```

Temporal should **call** the processing components rather than duplicating their implementation.

### Project instructions

`AGENTS.md` contains the project-specific instructions used by Codex, including:

-   architecture decisions;
-   S3/S3A conventions;
-   Stage A and Stage B folder contracts;
-   coding guidelines;
-   testing expectations;
-   mandatory approval before file modifications.

---

# Current Implementation Status

As of the current development iteration, the detection foundation is being validated locally on Windows with RustFS-compatible S3 storage.

Current processing uses a configurable batch folder with separate `train/` and `raw/` inputs. Identity mapping and Stage A run for each enabled phase, grouping related filenames before writing features. Stage B trains per-group artifacts from Train features and reuses them to detect anomalies in Raw features. Stage C correlates detected anomalies. S3 Select can filter eligible JSON/JSONL records before mapping and feature engineering.

# Roadmap

## Phase 1 — Detection Foundation

-   [x]  Define normalized feature contract
-   [x]  Implement raw-log storage boundary
-   [x]  Implement one-minute aggregation
-   [x]  Implement anomaly feature extraction
-   [x]  Implement Isolation Forest foundation
-   [x]  Persist feature datasets as Parquet
-   [x]  Persist anomaly results
-   [ ]  Add broader synthetic anomalous-log test data
-   [ ]  Add anomaly API/dashboard

## Phase 2 — Folder-Based Stage A → Stage B Pipeline

-   [x]  Implement per-file Identity Mapping
-   [x]  Implement idempotent identity mapping generation
-   [x]  Implement folder-based Stage A
-   [x]  Write grouped Stage A feature datasets per phase
-   [x]  Implement folder-based Stage B
-   [x]  Write grouped Stage B anomaly datasets
-   [x]  Preserve generic `entity_id`
-   [x]  Keep Python `s3://` and Spark `s3a://` conventions explicit
-   [x]  Validate raw → mapping → features → anomalies contract
-   [x]  Add field-role mapping for timestamp/message/status/exception fields
-   [x]  Add configurable group-schema fingerprint cache for identity mapping
-   [ ]  Add stage-level automated integration tests

## Phase 3 — Temporal Orchestration

-   [x]  Introduce Temporal
-   [x]  Create LogHawk Temporal Worker
-   [x]  Implement Stage A Activity
-   [x]  Implement Stage B Activity
-   [x]  Implement Identity Mapping Activity
-   [x]  Order Identity Mapping → Stage A → Stage B
-   [x]  Add Train and Detect phase selection
-   [x]  Add retries
-   [x]  Add activity timeouts
-   [ ]  Add workflow-level failure handling for the complete folder pipeline
-   [ ]  Add workflow observability
-   [ ]  Add workflow audit metadata

Current phase flow:

```text
Train: train/ -> identitymapping/train/ -> features/train/ -> models/
Detect: raw/  -> identitymapping/raw/   -> features/raw/   -> anomalies/raw/ -> incidents/
```

## Phase 4 — Incident Intelligence

-   [x]  Correlate related anomalies
-   [x]  Generate incident IDs and severity
-   [ ]  Generate incident summaries
-   [x]  Implement incident lifecycle, including close and deletion controls
-   [x]  Store incident records and history
-   [x]  Add investigation and incident APIs/UI
-   [x]  Link incidents and manage evidence shared by incidents and investigations
-   [x]  Add incident correlation to Temporal workflow

## Phase 5 — RAG-Based RCA

-   [x]  Persist Stage C incident output in Parquet and managed incident/investigation records in the application database
-   [ ]  Index incident evidence and summaries in LanceDB
-   [x]  Index and retrieve local documents in LanceDB using LiteLLM embeddings
-   [x]  Index and retrieve uploaded runbooks and architecture documents through RAG Operations
-   [ ]  Retrieve similar incidents
-   [x]  Build and snapshot structured incident, evidence and finding context for RCA requests
-   [x]  Run multi-turn evidence-driven RCA using eligible collectors and RAG searches
-   [x]  Save validated assessments with observations, hypotheses, contradictions, missing evidence, conclusions and next steps
-   [x]  Persist RCA progress, timelines, evidence references, explanation attempts and retry history
-   [x]  Generate remediation plans from a selected saved RCA basis

## Phase 6 — Local and Cloud LLM Gateway

-   [x]  Add LiteLLM as the unified LLM gateway
-   [x]  Configure Ollama as the local inference provider
-   [x]  Configure chat and embedding model selection through `.env`
-   [x]  Add Amazon Bedrock provider configuration
-   [x]  Add Azure AI / Microsoft Foundry provider configuration
-   [x]  Route active identity mapping, chat, and document RAG paths through LiteLLM
-   [ ]  Define local-vs-cloud model routing policy
-   [x]  Add configurable chat fallback models
-   [ ]  Add centralized retry and provider-routing policies
-   [x]  Record RCA model/provider and token usage in RCA History

## Phase 7 — Bedrock and Agentic AIOps

-   [x]  Integrate Amazon Bedrock through LiteLLM
-   [ ]  Add Bedrock-powered RCA
-   [x]  Add operational RAG retrieval to the investigation loop
-   [x]  Add controlled collector discovery/execution, knowledge search and assessment tools
-   [x]  Add bounded multi-turn collector and RAG selection
-   [x]  Apply task-version approval, enablement, execution-policy and confirmation controls
-   [x]  Save RCA activity and evidence in request history

## Phase 8 — Controlled Direct Remediation

-   [x]  Generate and validate plans using inspected remediation, rollback and verification task contracts
-   [x]  Prepare exact inputs and explicit Dry run or Execute revisions
-   [x]  Approve exact revisions through Administrator / Power User decisions
-   [x]  Execute owner-confirmed tasks directly through the API coordinator and shared lhrunner
-   [x]  Apply current task-policy, approval, enablement, schema and artifact checks
-   [x]  Apply task timeouts and retain uncertain outcomes without automatic mutation replay
-   [x]  Evaluate reviewed verification predicates and support explicit collector-only verification retries
-   [x]  Support explicit reviewed rollback using captured change receipts
-   [x]  Persist remediation execution history, task Run IDs and audit receipts
-   [x]  Provide live execution progress and cooperative Stop controls
-   [ ]  Add automatic compensation and escalation

Saved database claims and receipts do not imply automatic background-worker
resumption. Stage E has no Temporal worker; inspect interrupted or UNKNOWN outcomes
before further execution.

## Phase 9 — n8n Integrations

-   [ ]  Add scheduled ingestion workflows
-   [ ]  Add webhook integration
-   [ ]  Add notification workflows
-   [ ]  Add Slack/Teams integration
-   [ ]  Add email integration
-   [ ]  Add Jira/service-management integration
-   [ ]  Add knowledge-base refresh workflows
-   [ ]  Allow n8n to trigger LogHawk Temporal workflows

## Phase 10 — Full Observability

-   [ ]  Add metrics ingestion
-   [ ]  Add trace ingestion
-   [ ]  Integrate OpenTelemetry
-   [ ]  Correlate logs + metrics + traces
-   [ ]  Add deployment/change correlation
-   [ ]  Improve service dependency mapping
-   [ ]  Improve incident correlation and RCA

## Phase 11 — Product and Operational Readiness

-   [x]  Support Administrator, Power User and User roles for task governance
-   [x]  Provide Web UI and Hawk Console task/collector authoring, schemas, versioning, execution policies, approval and enablement
-   [x]  Provide investigation modes, live request progress, incident/evidence management and RCA History
-   [x]  Add record creation timestamps and previewable age-based database retention cleanup
-   [x]  Document pipeline scheduling, batch S3 output and beginner/operator workflows

---

# Target End State

```text
                 Production Systems
              AWS / Kubernetes / Apps
                         |
                Logs / Metrics / Traces
                         |
                         v
                    +---------+
                    | LogHawk |
                    +---------+
                         |
                         v
                    RustFS S3 / MINIO S3 / AWS S3
                         |
                         v
                +----------------+
                |     Stage A    |
                |    PySpark     |
                |    Features    |
                +-------+--------+
                        |
                        v
                +----------------+
                |     Stage B    |
                | IsolationForest|
                | + Statistics   |
                +-------+--------+
                        |
                        v
                +----------------+
                |     Stage C    |
                |   Incidents    |
                +-------+--------+
                        |
                        v
                +----------------+
                |     Stage D    |
                |   RAG / RCA    |
                | LiteLLM/LLM    |
                +-------+--------+
                        |
                        v
                  Policy Gate
                        |
                        v
                  +-----------------+
                  | API coordinator |
                  | lhrunner        |
                  +--------+--------+
                           |
                  Approved remediation
                        |
              +---------+---------+
              |         |         |
             AWS       K8s    Terraform
              |         |         |
              +---------+---------+
                        |
                        v
                    Verify
                        |
                  +-----+-----+
                  |           |
                Passed    Failed / unknown
                  |           |
               Complete      Pause
                              |
                   Explicit retry or rollback
```

The intended end state is an enterprise-oriented **GenAI AIOps platform** that moves from passive log analysis to evidence-based incident diagnosis and controlled autonomous remediation.

The architecture deliberately separates:

```text
                 AI
                  |
          Decide + Explain
                  |
                  v
          Policy / Approval
                  |
                  v
          API coordinator
                  |
           Shared lhrunner
                  |
       Execute + Verify + Save receipts
                  |
       Explicit retry or reviewed rollback
```

This allows AI capabilities to evolve independently from deterministic operational workflows.

---

# Architectural Design Principles

## 1\. Processing and orchestration are separate

PySpark and scikit-learn perform data processing and machine learning.

Temporal orchestrates the train/detect processing pipeline through Stage C.

```text
PySpark / ML
     |
     | processing logic
     v
Temporal
     |
     | workflow coordination
     v
Next Stage
```

## 2\. Data stages communicate through durable datasets

```text
raw
 ↓
features
 ↓
anomalies
 ↓
incidents
```

RustFS S3 / MINIO S3 / AWS S3 provides the data boundary.

## 3\. AI does not directly control infrastructure

AI produces:

-   analysis;
-   evidence;
-   hypotheses;
-   recommendations;
-   tool selections.

Temporal coordinates the train/detect pipeline. For Stage E, the API coordinator executes owner-confirmed, approved task revisions through the shared lhrunner and records verification and explicit rollback outcomes.

## 4\. Provider independence

The application uses LiteLLM rather than embedding provider-specific LLM logic throughout the codebase.

## 5\. Local-first development

The development architecture supports:

```text
Windows
   |
   +--> Ollama
   |      |
   |   Gemma 2
   |
   +--> RustFS S3 / MINIO S3 / AWS S3
   |
   +--> PySpark
   |
   +--> DuckDB
   |
   +--> LanceDB
   |
   +--> Temporal
```

The same application architecture can later be deployed using:

```text
AWS
 |
 +--> S3
 +--> Bedrock
 +--> EKS/Kubernetes
 +--> Temporal
 +--> managed infrastructure
```

---

# Documentation

### Quickstart LogHawk AIOps and Web UI

Configure the repository-root `.env` first. Set the S3 endpoint, bucket, batch folder, and phase flags as described in [S3 Select and environment configuration](#s3-select-and-environment-configuration). Keep Ollama available with the configured model for Identity Mapping.

The setup scripts install application dependencies and can start RustFS and Temporal, create the bucket, and generate/upload sample data. Their `SKIP_*` flags skip those service/setup actions; they do not skip Python environment or package installation.

#### Windows

Install Python 3.12, Java 17, Docker Desktop, and AWS CLI. Close LogHawk Python processes before rerunning setup so they do not hold files in `venv312`.

Run:

```powershell
.\firsttime_setup.bat
```

The script creates `venv312`, installs PySpark and the CUDA 13.0 PyTorch build, installs `requirements.txt`, and by default starts RustFS and Temporal, creates the `loghawk-data` bucket, and uploads sample Train and Raw logs. CUDA-enabled PyTorch can still run CPU operations when no supported GPU is available; CUDA operations require a compatible NVIDIA GPU and driver.

To rerun setup while RustFS, Temporal, DuckDB, and LanceDB are already set up, run these commands in PowerShell:

```powershell
$env:SKIP_RUSTFS_SETUP = "true"
$env:SKIP_TEMPORAL_SETUP = "true"
$env:SKIP_DUCKDB_SETUP = "true"
$env:SKIP_LANCEDB_SETUP = "true"
.\firsttime_setup.bat
```

`SKIP_RUSTFS_SETUP=true` also skips bucket creation and sample-data generation/upload.

#### Linux and macOS

Install Java 17, Docker, and AWS CLI. `firsttime_setup.sh` installs Miniforge if needed and creates the Python 3.12 Conda environment named `venv312`. Keep Ollama reachable from the environment running LogHawk.

Run:

```sh
bash firsttime_setup.sh
```

On Linux, the script explicitly installs the CUDA 13.0 PyTorch build; on macOS, it installs standard PyTorch. By default it also starts RustFS and Temporal, creates the `loghawk-data` bucket, and uploads sample Train and Raw logs.

To rerun setup while RustFS, Temporal, DuckDB, and LanceDB are already set up, run:

```sh
SKIP_RUSTFS_SETUP=true \
SKIP_TEMPORAL_SETUP=true \
SKIP_DUCKDB_SETUP=true \
SKIP_LANCEDB_SETUP=true \
bash firsttime_setup.sh
```

These flags skip service/setup actions, but the script still creates or updates the Conda environment and installs packages. `SKIP_RUSTFS_SETUP=true` also skips bucket creation and sample-data generation/upload.

#### Start the LogHawk Web UI

From the repository root, start RustFS, Temporal, the LogHawk worker, the Web UI API, and the Vue/Vite development server:

**Windows (PowerShell):**

```powershell
.\start_all_servers.bat
```

**Linux/macOS:**

```bash
bash start_all_servers.sh
```

When the services are ready, open [http://localhost:5173](http://localhost:5173) in your browser to use the LogHawk Web UI. You can login using userid admin and password admin. Change the password using Account Settings in Web UI.

#### How to schedule LogHawk pipeline run using CronJob

##### Typical Usage

LogHawk Pipelines can run in **Train only**, **Detect only**, or **Train & Detect** mode.

1. Run a **Train-only** Pipeline once, using External/Internal S3 input locations containing logs, metrics, and traces from your QA, UAT, or Pre-Prod environments. Configure the Train only pipeline using its Config Set to save the trained ML models to a RustFS/Internal S3 bucket and batch folder.

2. Schedule a **Detect-only** Pipeline to run **every 15 minutes**, using External/Internal S3 input locations containing Production logs, metrics, and traces. Configure its processing output to use the **same RustFS/Internal S3 bucket and batch folder** where the Train-only Pipeline saved the ML models. You can use the same Config Set for both the Train-only and Detect-only pipelines.

Use training data that represents expected Production behavior, with compatible schemas and feature groups, so the trained models are suitable for detecting Production anomalies.

On Linux or macOS, you can use `cron` to start a saved Web UI Pipeline on a schedule. The `run_pipeline_email.sh` launcher defaults to the Pipeline named `pce3` and starts `loghawk.admin.pipeline_cron`. Set `LH_PIPELINE_NAME` in `run_pipeline_email.sh` to run a different saved Pipeline.

Set `LH_PIPELINE_BATCH_S3_URL` in `run_pipeline_email.sh` or its environment
to the RustFS/Internal S3 bucket and batch folder containing the Pipeline's
incident output. The launcher defaults to `s3://loghawk-data/somefolder/`.
This location must match the selected Pipeline's processing output location;
the setting does not change the Pipeline's Config Set.

For example:

```bash
export LH_PIPELINE_BATCH_S3_URL="s3://loghawk-data/somefolder/"
```

The runner appends `incidents/correlated_incidents.parquet` to this URL,
reads that file, and converts the incident data to CSV for the email
attachment. Configure this variable in the launcher or cron environment,
not in `.env`.

Before scheduling it, make sure the LogHawk API, Temporal server, and Temporal worker are running. Configure SMTP in the repository-root `.env` file so LogHawk can email the completion result:

| Variable | Description |
|---|---|
| `LH_PIPELINE_EMAIL_SMTP_HOST` | SMTP server hostname. |
| `LH_PIPELINE_EMAIL_SMTP_PORT` | SMTP server port; defaults to `587`. |
| `LH_PIPELINE_EMAIL_SMTP_USERNAME` and `LH_PIPELINE_EMAIL_SMTP_PASSWORD` | SMTP credentials, if required by your provider. |
| `LH_PIPELINE_EMAIL_FROM` | Sender email address. |
| `LH_PIPELINE_EMAIL_TO` | Recipient; defaults to `devops-team@yourcompany.com`. |
| `LH_PIPELINE_EMAIL_STARTTLS` | Whether to use STARTTLS; defaults to `true`. |

The launcher uses `LH_PIPELINE_USERID` and `LH_PIPELINE_PASSWORD` from its environment or the values set in `run_pipeline_email.sh`. It defaults to `admin` / `admin` when unset. Change the initial admin password and provide the current credentials to cron. Keep the password private and do not commit it to the repository. The Python environment must also be on cron's `PATH`; cron does not activate Conda or a virtual environment from your interactive shell.

Edit the crontab with `crontab -e` and add an entry like this, replacing the example paths and credentials with your own:

```cron
PATH=/absolute/path/to/venv312/bin:/usr/local/bin:/usr/bin:/bin
LH_PIPELINE_NAME=pce3
LH_PIPELINE_BATCH_S3_URL=s3://loghawk-data/somefolder/
LH_PIPELINE_USERID=admin
LH_PIPELINE_PASSWORD=replace-with-your-password
*/15 * * * * /absolute/path/to/loghawk/run_pipeline_email.sh >> "$HOME/loghawk-pipeline-cron.log" 2>&1
```

This runs every 15 minutes according to the machine's local cron timezone. Each invocation skips the run if that Pipeline is already running; otherwise it starts the Pipeline and polls until it completes or fails. On completion, it reads `<LH_PIPELINE_BATCH_S3_URL>/incidents/correlated_incidents.parquet` and emails the incident data as a CSV attachment only when the output object has changed during that run. Configure the internal S3 endpoint and credentials in `.env` so the script can read the Parquet output.

### Beginner User Guides

Step-by-step guides for getting started with LogHawk:

- [LogHawk Web UI Beginner Guide](Howto_Guides/LogHawk_Web_UI_Beginners_Guide.docx)
- [Hawk Console Beginner Guide](Howto_Guides/Hawk_Console_Beginners_Guide.docx)
- [How to do RCA and Investigation with LogHawk](https://github.com/dilshadmustafa/loghawk/blob/main/Howto_Guides/How_to_Do_RCA_and_Investigation_With_LogHawk.docx) — Create incidents and investigations, add evidence, select investigation modes, follow live RCA progress, and use RCA History.
- [LogHawk Cloud GPU Ollama Beginners Guide](Howto_Guides/LogHawk_Cloud_GPU_Ollama_Beginners_Guide.docx) — Beginner setup guidance for configuring LogHawk with Ollama on cloud GPU instances from Vast.ai and Runpod.
- [How to Create Custom Collectors](Howto_Guides/How_to_Create_Custom_Collectors.docx) — Input schemas, Python examples, approval and execution policies, AI discovery, and troubleshooting.
- [How to Use ChatGPT to Create Custom Collectors](Howto_Guides/How_to_Use_ChatGPT_to_Create_Custom_Collectors.docx) — Attach the collector guide, use ready-to-copy prompts, generate code and input schemas, and create and test collectors through Web UI or Hawk Console.
- [How to Schedule LogHawk Pipelines](Howto_Guides/How_to_Schedule_LogHawk_Pipelines.docx) — Schedule training and detection, configure the batch S3 location, and email incident reports using cron or Windows Task Scheduler.
- [How to Clean Up Old Database Entries and Manage Retention](Howto_Guides/How_to_Clean_Up_Old_Database_Entries_and_Manage_Retention.docx) — Preview cleanup, choose retention cutoffs, understand protected records, and safely remove eligible historical records.
- [How to Troubleshoot Ollama](Howto_Guides/How_to_Troubleshoot_Ollama.docx) — Diagnose model connectivity, duplicate servers, GPU usage, and RCA timeouts.

#### RAPIDS cuML setup with NVIDIA GPU (Optional)

Run this setup only if you have an NVIDIA GPU with compute capability 7.0 or higher, are using a supported Linux environment—including supported Linux under WSL2—and specifically want to use RAPIDS cuML for anomaly detection. Refer to NVIDIA’s [installation guide](https://docs.nvidia.com/datascience/install/) and [platform support page](https://docs.nvidia.com/datascience/platform-support/) for supported platforms.

Use `firsttime_setup_rapids_cuml.sh` inside Ubuntu on WSL2 or a supported Linux host with NVIDIA GPU access. It checks `nvidia-smi` and Java 17, installs Miniforge if needed, creates or updates the `loghawk-rapids` Conda environment with Python 3.12, cuML, and nvForest, explicitly installs PyTorch with CUDA 13.2 support, installs the project requirements, and verifies GPU access. It does not change `.env`.

Run from the repository root:

```sh
bash firsttime_setup_rapids_cuml.sh
```

The script uses CUDA 13.2 for both RAPIDS and PyTorch. Use an NVIDIA driver that supports CUDA 13.2; NVIDIA lists 595.45.04 as the CUDA 13.2 driver version. It also supports `SKIP_RUSTFS_SETUP`, `SKIP_TEMPORAL_SETUP`, `SKIP_DUCKDB_SETUP`, and `SKIP_LANCEDB_SETUP`; setting all four to `true` skips those setup actions and RustFS test-data upload while still installing the RAPIDS environment and Python packages:

```sh
SKIP_RUSTFS_SETUP=true \
SKIP_TEMPORAL_SETUP=true \
SKIP_DUCKDB_SETUP=true \
SKIP_LANCEDB_SETUP=true \
bash firsttime_setup_rapids_cuml.sh
```

In each new terminal, activate the environment with:

```sh
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate loghawk-rapids
```

To start RustFS, Temporal, the RAPIDS-backed worker, API, and Web UI from the repository root, run:

```sh
bash start_all_servers_rapids.sh
```

Configure detector selection in `.env`. For single-detector cuML mode, set `LH_ANOMALY_ALGORITHMS=` and configure `LH_ANOMALY_BACKEND=cuml`, `LH_ANOMALY_ALGORITHM=cuml-isolationforest`, and `LH_ANOMALY_DEVICE=gpu`. When `LH_ANOMALY_ALGORITHMS` is non-empty, that list takes precedence; include `cuml-isolationforest` to use cuML.

With `LH_S3_BATCH_FOLDER=quickstart`, the generated inputs are:

```text
s3://loghawk-data/quickstart/train/elasticsearch-1.log
s3://loghawk-data/quickstart/raw/elasticsearch-1.log
```

#### Optional applications

```text
Document upload — Windows: local_doc_upload_UI.bat
                  Linux/macOS: bash local_doc_upload_UI.sh
```

### LogHawk Web UI capabilities

The Web UI provides a browser-based interface for pipelines, RAG, versioned
Tasks and Collectors, user management, and AI-assisted RCA.

The left navigation groups features under **ConfigSets & Pipelines**,
**RAG Operations**, **Tasks & Collectors**, **AI-Assisted RCA**, and **Account**.

![LogHawk Web UI sign-in screen](loghawk_webui_screen1.jpg)
![LogHawk Web UI Pipelines page](loghawk_webui_screen2.jpg)

- Create and manage reusable Config Sets for internal S3 or external AWS S3 inputs.
- Browse external S3 buckets and folders, and specify a region for each selected source.
- Add multiple S3 locations for external Train and Detect inputs separately, along with the region for each location.
- Choose a RustFS/Internal S3 output bucket and batch for external-input runs.
- Create Pipelines that select a Config Set and run Train, Detect, or both phases.
- Launch saved Pipelines and monitor their status and Temporal workflow run details.
- Use Quick Run to start a pipeline without first creating a saved Pipeline.
- Create AI-assisted artifacts of type Python, Bash, PowerShell, Windows CMD,
  or n8n workflow JSON.
- Organize artifacts as General Tasks, Collectors, Remediation Tasks, or
  Rollback Tasks. Add descriptions to help users and AI discover their purpose.
- Use dedicated Create/List links for Collectors, Remediation Tasks, and
  Rollback Tasks. List Tasks includes all task kinds.
- Manage built-in collectors through Built-in Collectors.
- Review saved versions, approve and enable eligible versions, and configure
  their execution policy.
- Use RCA Chat to discover eligible collectors, review input arguments,
  collect evidence, and obtain an AI explanation.
- Edit generated artifacts and save versions explicitly. Browse version history, select a version, download it, or delete it.
- Import a saved n8n workflow version into a customer/user-managed n8n instance. Imported workflows remain inactive; review and activate them in n8n.
- Upload documents and crawl websites for indexing in LanceDB, then ask questions about the indexed content through RAG chat.

#### Sign-in, Account Settings, and user management

Sign-in is required to use the Web UI. On first API server startup, LogHawk creates an initial Administrator account:

| User ID | Initial password | Role |
|---|---|---|
| `admin` | `admin` | Administrator |

Change the initial password from **Account Settings** after signing in.
Administrators can create users with the Administrator, Power User, or User
role. User creation includes an initial password and confirmation field.
Administrators can delete users, subject to safeguards against deleting their
own account or the last active Administrator. Deletion also removes the user's
sessions and Hawk Console history; their tasks and RAG documents remain.

#### Roles and permissions

These permissions apply to authenticated server operations. For custom Tasks,
an owner is the user who created the Task.

| Capability | Administrator | Power User | User |
|---|---|---|---|
| Create Tasks and Collectors | Yes | Yes | Yes |
| Edit descriptions, artifacts, and argument schemas | Any Task | Any Task | Own Tasks |
| Delete Tasks or saved versions | Any Task | Any Task | Own Tasks |
| Approve Version | Yes | Yes | No |
| Enable/Disable Version | Any Task | Any Task | Own Tasks |
| Set Manual, AI-Assisted, or Disabled policy | Any Task | Any Task | Own Tasks |
| Set Auto-Approved policy | Yes | Yes | No |
| Run an approved, enabled version through the API | Yes | Yes | Yes |
| Create/delete users and assign roles at creation | Yes | No | No |
| Change own password | Yes | Yes | Yes |

For built-in collectors, all three roles can enable or disable them.
Only Administrators and Power Users can change built-in collector approval
or execution policy.

Administrators must also use approved, enabled versions for API execution.
The Disabled execution policy blocks API execution for every role.

#### Task versions, approval, and enablement

Task kind describes the purpose: **General**, **Collector**, **Remediation**,
or **Rollback**. Artifact type describes the implementation: **Python**,
**Bash**, **PowerShell**, **Windows CMD**, or **n8n**.

Categories are stored in uppercase, so `general` and `General` belong to the
same category. Tasks also have a description and owning user ID.

Generated code is shown as an editable draft. Generation does not execute it
or automatically save an artifact version. Save Version applies the relevant
artifact validation, including Python syntax checking and n8n JSON validation.

Saving changes to an older version creates a new version; it does not
overwrite the selected version's code or argument schema. Each newly saved
version starts **unapproved and disabled**.

| Control | Meaning | Who can use it? |
|---|---|---|
| Approve Version | Records approval of that saved version and its argument schema | Administrator or Power User |
| Enable Version | Makes that version available for execution, subject to approval and policy | Administrator, Power User, or the Task owner |
| Disable Version | Prevents that version from being run through the API | Administrator, Power User, or the Task owner |

Select the required saved version before approving or enabling it. Approval
and enablement do not carry over to a newly saved version.

#### Execution policies

These policies govern server/API execution. All executable versions must
also be approved and enabled.

| Policy | Human-initiated API execution | AI collector execution |
|---|---|---|
| Manual (`manual`) | Allowed when the user explicitly invokes it | Not offered to AI |
| AI-Assisted (`ai-assisted`) | Allowed | Requires human execution confirmation |
| Auto-Approved (`auto-approved`) | Allowed | Can proceed without execution confirmation, unless Review Input Args is checked |
| Disabled (`disabled`) | Blocked | Not offered to AI |

Typing `/task` or `/collect` is a human execution request. Manual policy does
not add a second Yes/No prompt to these API commands.

Current AI tool calling executes eligible **Collectors**. General,
Remediation, and Rollback Tasks can be created and managed, but the RCA
collector dispatcher does not automatically execute them.

Local `/taskrun` and `/collectrun` are development commands. They ask for
Y/N confirmation and do not require server approval or enablement.

#### Arguments schema

All task kinds support an optional Arguments schema JSON field, saved with
the artifact version. Arguments are validated before execution.

Saving a blank schema or `{}` stores an explicit no-arguments schema:

```json
{
  "type": "object",
  "properties": {},
  "required": [],
  "additionalProperties": false
}
```

This accepts `{}` and rejects extra argument fields. It does not mean
“accept any arguments.”

For a collector accepting a PromQL query, use:

```json
{
  "type": "object",
  "properties": {
    "query": {
      "type": "string",
      "minLength": 1,
      "maxLength": 2000
    }
  },
  "required": ["query"],
  "additionalProperties": false
}
```

Scripts receive validated arguments through `LH_RUNNER_ARGUMENTS_JSON`.
For Python:

```python
import json
import os

arguments = json.loads(os.environ.get("LH_RUNNER_ARGUMENTS_JSON", "{}"))
```

#### API addresses

| Variable | Purpose |
|---|---|
| `LH_API_SERVER_BIND_URL` | Address Uvicorn binds to when serving the API. |
| `LH_API_SERVER_URL` | API address used by the Web UI proxy and signed-in Hawk Console. |

Set these addresses in the `.env` file so the API is reachable from the processes or containers that use it. They may differ when the API binds to one interface but clients reach it through another address.

The Web UI starts and monitors workflows; processing continues to run in the Temporal worker.

Generating an artifact does not execute it. Approved and enabled saved
Python, Bash, PowerShell, and Windows CMD versions can run through the API
using lhrunner, subject to execution policy. Local development runs are
available through Hawk Console.

n8n is an optional, separately Customer-managed integration. LogHawk imports
saved workflow JSON into n8n; it does not execute those workflows itself.

#### Configure Customer/User managed n8n details

LogHawk uses these settings to connect to the n8n instance when importing a saved workflow version:

| Variable | Purpose |
|---|---|
| `LH_N8N_BASE_URL` | Base URL of the customer/user-managed n8n instance; defaults to `http://localhost:5678`. |
| `LH_N8N_API_KEY` | n8n API key, created in n8n under **Settings > n8n API**; required to import workflows. |

`N8N_HOST`, `N8N_PORT`, `N8N_PROTOCOL`, `N8N_SECURE_COOKIE`, `N8N_WEBHOOK_URL`, and `GENERIC_TIMEZONE` configure the n8n runtime. They are not substitutes for the LogHawk connection URL and API key.

### Evidence-driven investigation with RAG

Open an Investigation and choose **Open RCA Chat**. In signed-in Hawk Console, select an investigation before asking the investigation question. Requests linked to an investigation use the same server loop:

After linking the relevant incidents and selecting the evidence for this request, send a prompt such as:

> Investigate the linked incidents using the attached evidence. Identify the affected services and incident time range. Discover eligible collectors and gather additional evidence where useful. Search indexed runbooks for relevant guidance. Continue until you have enough evidence or reach a limit. Separate observations, hypotheses, contradictions, missing evidence, conclusions, and next steps. Distinguish historical incident evidence from current infrastructure observations.

1. Read the immutable problem, incident, selected evidence and finding snapshot.
2. Discover enabled, approved collectors whose policy permits AI requests.
3. Select a collector and arguments. Existing **Review Input Args** and **AI-Assisted** confirmation controls still apply.
4. Execute and save evidence, then evaluate whether another collector or RAG search is useful.
5. Call **finish_investigation** with observations, hypotheses, contradictions, missing evidence, a conclusion and next steps.

Ordinary RCA requests without an investigation retain their existing collection flow. The new loop does not execute General, Remediation or Rollback tasks.

**RAG:** index relevant runbooks, troubleshooting guides or architecture documents through RAG Operations first. The model can use **search_knowledge** to retrieve up to five excerpts from the shared server RAG index. Retrieval uses embeddings but does not ask a second answering LLM. Document guidance is distinguished from live collector observations. Excerpts are always redacted, saved with source names, content hashes, original character counts and omitted-character counts. Each saved excerpt is limited to 4,000 characters; the model input is additionally bounded by `LH_LLM_TOOL_MAX_RESULT_CHARS` and available context. Full RAG documents are not copied into the RCA audit record.

New raw-log correlation requests include a bounded field index alongside
full original records. The index preserves actual top-level string/integer
field names, JSON Pointer paths, values and types; it does not group records,
assign identifier roles or match IDs. AI performs correlation.

The raw-stage schema permits at most one chain containing two or three
events. Exact identifier validation remains automatic. Index overhead counts
toward the input budget and can reduce records admitted per batch. Original
records remain available for nested fields and index omissions. Earlier
saved requests retain their captured output format and prompt.

**AI correlation of raw logs:** a new RCA request starts raw-log correlation only when its saved evidence snapshot contains a source classified `raw-logs` (**Raw logs** in the UI). Sources attached directly to the investigation, attached to a linked incident, or referenced by a finding count. Without one, LogHawk skips correlation and does not offer **analyze_raw_logs** to the Investigation model. The mode's raw-log correlation count is a maximum, not a required number of calls. If a raw-log source exists but no records are eligible, LogHawk saves a coverage report and skips the correlation model call.

**Chain-only raw-log output:** new RCA requests use raw correlation Format 4. The Raw-log correlation model returns only `correlations` and `correlation_limitations`; it no longer generates a separate free-form assessment that later stages might repeat. Python validates supplied labels, exact identifier field paths and values, distinct records and UTC ordering. Complete supporting original records accompany each admitted chain. The Investigation and Reasoning models inspect those primary records and the interpretations before writing their assessments; valid identifiers alone do not certify service attribution, causal direction or root cause. Coverage counts and omission information remain server-supplied and travel with the prepared reports. No automatic identifier grouping is performed. The bounded correction policy below can consume one additional raw-log call. Older saved requests retain Formats 1/2/3 and their snapshotted prompts.

**Raw-log continuation and time scope:** new requests return analyzed windows
and exact continuation_arguments for additional batches. A continuation keeps
its original incident selection and time bounds. Historical attachments do
not become current observations when a current application check is pending.
Use an eligible collector or attach recent evidence for current outcomes.

For new requests, a selection admitting no raw records is PARTIAL and records
model_invoked=false, with coverage explaining whether no records matched or
eligible records could not fit. No correlation model call is made for that
selection. Alternative windows remain available for justified evidence gaps;
the server does not silently substitute dates or continue batches automatically.

**Bounded raw-log correction:** new Format 4 requests capture a correction
prompt and policy permitting at most one correction per analyzed batch. It is
eligible only when component validation rejected a chain and retained no valid
chain. Correction receives only original records cited by the rejected chain,
their field index and specific identifier validation feedback. LogHawk does not
search other records for matching identifiers or substitute references.

Correction consumes an additional raw-log correlation model call. Its timeout
is the minimum of `LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS`, the remaining shared
raw-log correlation budget, and remaining investigation time after preserving
the finalization reserve. There is no separate 300-second cap or new environment
variable. Preparation and both calls consume the same shared time budget.

The correction must fit the selected raw-log model's input budget and pass the
same schema and exact identifier validation. It does not retry timeouts,
malformed JSON or a valid no-chain response. If no correction is possible or it
fails, the initial partial result remains. Stop RCA cancels the correction wait.
Both invocations are separately audited under one raw-log timeline event; the
second has purpose `correction`. The saved report retains correction status,
initial validation issues, bounded original-output diagnostics and the correction
outcome. Continuation remains at the original batch boundary. A corrected chain
establishes identifier linkage, not verified causality or complete log coverage.
Older saved requests retain their captured policy and do not acquire this call.

**What raw-log validation establishes:** identifier checks validate cited
records, identifier paths, exact values/types and timestamp ordering.
They do not independently verify causal interpretations or model-written
limitation claims. New reports record this distinction in validation_scope.

RCA Chat and RCA History display identifier validation separately from AI
interpretations, reported limitations and correction diagnostics. No accepted
chain does not prove that matching records are absent. Server coverage counts
describe examined, omitted and excluded records; model prose does not replace
those counts. Older reports without validation-scope metadata are labelled
accordingly.

**Correlation reliability and diagnostics:** each batch's response schema permits only the raw-record labels supplied in that call, including carried supporting records. Its schema also counts toward the input budget. LogHawk independently validates claims and correlation examples: unsupported components are excluded, valid components remain in a **PARTIAL** report, and an invalid conclusion becomes inconclusive. Malformed JSON still fails the call. RCA History's saved correlation report includes rejected component locations and unavailable labels. Rejected-output diagnostics retain at most 8,000 characters, with truncation counts and a SHA-256 of the protected output; these follow **Redact sensitive values in collector evidence** and are never fed back to the model. Validation does not retry by itself; new requests can use the bounded correction policy described above. Within one request, equivalent normalized time bounds, incident membership and cursor reuse the saved analysis even if their reason/origin wording differs; continuation tokens retain their original exact-scope validation.


To use correlation, attach the relevant files with evidence type **Raw logs** and select the records to include before starting a new investigation request. When records are eligible, LogHawk prepares a timestamp-filtered batch from the saved request snapshot and asks the selected **Raw-log correlation model** to correlate them. The Investigation model can then request more batches with **analyze_raw_logs**, focus on selected linked incidents, or recommend explicit UTC windows with a reason. A recommended window can only select records already saved in this request; it cannot fetch unselected or newly attached logs.

LogHawk filters by evidence type and timestamps, orders events chronologically, and counts coverage. **The AI performs request-ID, trace-ID and span-ID correlation.** The server does not match identifiers or infer a failure chain. Batches preserve complete event fields from the saved, redacted snapshot, including retained identifiers. The correlation prompt receives raw events, window/coverage metadata and bounded earlier AI findings with their supporting raw events; it does not receive Stage A/B/C values, collector metrics or RAG excerpts as correlation evidence. The broader investigation and final assessment can still use those other evidence types.

**Incident evidence windows:** the next pipeline versions are Stage A15, B6 and C3. Stage A retains each aggregation's UTC `window_start` and exclusive `window_end`; Stage B preserves and validates the pair. Stage C keeps its existing incident start/end, ID and duration semantics, and additionally emits `evidence_start_time`, `evidence_end_time` and `evidence_end_exclusive=true`. Raw-event selection uses this half-open interval: **start included, end excluded**. This includes events throughout the last anomalous aggregation window. Legacy incidents without these fields use their timezone-aware start/end inclusively and report that fallback. Invalid explicit windows and timestamps without a timezone are reported as excluded rather than silently treated as UTC.

Multiple linked incident windows are supported. Overlapping windows do not duplicate a saved raw record, and time membership alone does not imply causality. Oversized records that cannot fit a complete model input are skipped with explicit counts; their identifier fields are not shortened. Reports show eligible, included, remaining, excluded and oversized counts. A continuation token permits the model to request the next chronological batch. A bounded earlier finding is carried forward only together with all its cited raw records; omitted findings and coverage gaps remain explicit. Cross-batch correlation can therefore remain incomplete when records or findings do not fit, or when a call/time limit is reached.

**Structured correlation examples:** new RCA requests save correlation format version 2.
The raw-log model returns the usual assessment plus up to three representative
request/trace/span identifier chains, with two to six events each, exact identifier
field paths, interpretations and uncertainties. LogHawk checks that every cited
record was supplied, each JSON Pointer resolves to the stated string/integer
identifier with a consistent type, and the chosen events follow UTC timestamp
order. AI chooses the relationships; these checks do not establish causation or
verify the interpretation. An empty chain list requires an explicit limitation.
The report retains all chain-supporting records and reviewed/remaining coverage;
only the bounded supplied batch was analyzed. The assessment must distinguish
HTTP errors from timeouts and retain incomplete-coverage caveats. Structured
examples are retained in the saved correlation event JSON; the existing assessment
panels continue to display its observations and conclusion. Older request snapshots
without the version marker keep their original response format, including pending
continuations. Explanation retries reuse saved reports and do not upgrade them.

**Correlation evidence retention:** prepared model input gives complete structured
correlation chains priority over supplementary assessment summaries. Each admitted
chain includes its identifier field paths, interpretation, uncertainties and every
supporting original raw record; records are not shortened to make a chain fit.
Chains are considered across analyses in rounds before general claims. Each admitted
analysis retains its windows, coverage, status and continuation marker. Material
missing-evidence/limitation items are considered next, then supplementary claims,
then next steps. Shared supporting records are included once per analysis.
When a packet cannot fit, it is omitted as a whole. `omitted_chains`,
`omitted_claims`, `omitted_reports` and `omitted_gap_items` explicitly describe
omissions in that prepared view, not missing saved evidence. Prepared evidence in
RCA History records the exact projection used for investigation turns, correlation
continuations and final explanations. Tight budgets can still omit every chain.
Older reports without structured chains retain their supported claim packets.
This preparation does not run a model or collector, discover new links, establish
causation, or change the saved reports. It uses the existing context budgets.

**Conclusion review is on demand:** after a successful structured explanation,
click **Review conclusion & evidence** in RCA Chat or RCA History's **AI Explanations**
tab. Select the Reasoning model beside the button. Review checks the saved draft
against its exact explanation evidence input for correlation, duration, root-cause,
HTTP-error/timeout and coverage claims. It returns `ACCEPTED`, `CORRECTED` or
`INCONCLUSIVE`, with cited issues and an assessment. AI review is provisional;
it does not establish truth or approve remediation execution.

Review never runs automatically. Main explanation generation still performs
schema/citation validation automatically and includes current application status
for new request snapshots. Invalid current-status output becomes `UNKNOWN` without
discarding a separately valid assessment. Configuration, readiness and historical
evidence alone cannot establish ongoing impact or recovery.

`LH_LLM_REASONING_TIMEOUT_SECONDS` bounds generation and each retry/regeneration.
`LH_LLM_REASONING_REVIEW_TIMEOUT_SECONDS=300` gives each explicitly requested review
its own budget, independent of generation. Review uses the API's current reasoning
context/output settings. Its draft plus complete supplied evidence must fit;
otherwise it is `SKIPPED`, with no silent evidence removal. Failed/skipped/stopped
review retains the completed explanation. No collectors, RAG searches or raw-log
correlation calls run, and review consumes no investigation model turns.

Each review is retained as a separate **Conclusion review** invocation in Timeline
and LLM Usage. Expand its details under the original explanation attempt to inspect
the draft, outcome, issues, coverage, usage and errors. Reviews do not increment the
explanation generation attempt count. Original generation results remain in history.
Older explanations lacking an exact saved review basis must be regenerated once;
old requests without a saved review prompt require a new RCA request. Concurrent
review/regeneration is blocked. **Stop RCA** can stop an active review from RCA Chat.
Restart the API after changing timeout settings.

**Stop RCA:** while a request is active in RCA Chat, click **Stop RCA** beside its live investigation header to stop that request on the server. This also works after reconnecting in the same browser tab and while a collector awaits confirmation. Saved evidence, completed collector results and audit history remain available. The server records **Stopped by user**, prevents further workflow steps and cancels its wait for RCA model calls, including correlation, explanation and conclusion review. Late responses cannot reopen the request or overwrite the stopped response. An already-started collector may finish and save its result; Stop does not undo that execution. Provider-side inference may briefly continue after network cancellation, so immediate GPU release is not guaranteed. Stop is owner-scoped and idempotent; stopping an already-completed request preserves its existing result. Start a new request to investigate again.

**Current application check enforcement:** new investigation requests snapshot an enforcement version and first ask the Investigation model to record whether the latest question requires current application outcomes. Current-status and remediation requests require the check; historical-only questions can be declared `not_required` with a reason. This is an AI interpretation of the request, recorded for audit, not keyword-based intent detection. The initial checkpoint uses an existing model turn and can add latency; it does not run a collector or increase mode limits.

A required checkpoint starts `pending`. The model discovers an eligible collector, runs a recent application-outcome query and records `attempted` with typed `collector_references` from the saved outcome ledger. The server checks that these identify actual completed/failed runs in this request, excludes known metadata/infrastructure queries, and rejects historical query bounds and offset/@ modifiers for this separate current check. AI still judges whether the queried measurements represent application outcomes and relevant services. A failed run counts as an attempt, never proof of ongoing impact or recovery. Readiness, scrape success, configuration and discovery alone do not satisfy the checkpoint.

While a required current application check is pending, new RCA requests
include saved workflow guidance for metric discovery, metric inspection,
application-outcome collection and checkpoint recording. Each model input
includes a server-calculated recent UTC window and a bounded summary of
successful discovery results and qualifying collector call IDs.

The model still chooses collectors and metrics, composes queries and
interprets outcomes. This guidance does not execute collectors or update
the checkpoint automatically. A failed application-outcome run can count
as an attempt, but cannot establish ongoing impact or recovery. Discovery
and infrastructure metadata alone do not satisfy the check.

RCA History's LLM Usage context-preparation details record
current_outcome_workflow, including the suggested next step and recent
window. Older request snapshots retain their original guidance.

**Prometheus argument recovery:** new RCA requests save focused recovery
guidance for rejected built-in Prometheus requests. Rejection feedback
identifies the operation, error category, required/forbidden fields and,
when applicable, a suggested recent UTC window. Repeated errors are counted
by collector, operation and category; changing timestamps does not reset them.

The model receives focused guidance on subsequent turns. The server does
not rewrite arguments or grant extra calls. Guidance for the affected
collector clears after successful execution. Original rejection details
remain in RCA History; LLM Usage context-preparation details also expose
prometheus_argument_recovery when active.

**Rejected-request history compaction:** when an investigation prompt exceeds
its input budget, LogHawk can replace older complete batches of rejected
collector requests with a bounded count by collector and rejection category.
The newest fully rejected batch remains intact. Mixed-outcome batches,
successful collector evidence and discovery contracts are preserved by this
compaction step.

Only the prepared model input changes. Original request messages, rejected
arguments, audit events and duplicate-execution fingerprints remain saved.
Requests without the recorded model-call-to-audit mapping are not compacted.
LLM Usage records rejected_history_compaction; prepared-input details retain
the exact summary supplied to the model.

### Author Skills and Prompt Sets

Open **AI Skills & Prompt Sets** in the left navigation. Investigation, Raw-Log
Correlation and Remediation each have **Create** and **List** links above the
Prompt Set links. Skills supply additional task-specific methodology; a Prompt
Set supplies the cataloged stage prompts. Instructions do not grant permissions,
establish incident facts or authorize task execution.

**Skills permissions** (all three categories):

| Action | Administrator | Power User | User |
| --- | --- | --- | --- |
| View existing Skills/revisions | Yes | Yes | Yes |
| Create an own custom Skill | Yes | Yes | Yes |
| Clone a built-in or another person's Skill | Yes | Yes | Yes |
| Select another person's Ready Skill | Yes | Yes | Yes |
| Edit/delete an own custom Skill | Yes | Yes | Yes |
| Edit/delete another person's custom Skill | Yes | No | No |
| Edit/delete SkillsBuiltin | No | No | No |
| Select a Draft revision | No | No | No |

**Prompt Set permissions:**

| Action | Administrator | Power User | User |
| --- | --- | --- | --- |
| View existing sets/revisions | Yes | Yes | Yes |
| Select another person's Ready Prompt Set | Yes | Yes | Yes |
| Create an own custom Prompt Set | Yes | Yes | No |
| Clone a built-in or custom Prompt Set | Yes | Yes | No |
| Edit/delete an own custom Prompt Set | Yes | Yes | No |
| Edit/delete another person's custom Prompt Set | Yes | No | No |
| Edit/delete PromptSetBuiltin | No | No | No |
| Select a Draft revision | No | No | No |

A **User can author Skills but cannot author or clone Prompt Sets**. Built-ins
remain read-only for every role. Ready means format validation passed; authors
must still review instruction quality. A newer Draft does not remove an earlier
Ready revision from selection. Custom deletion hides future choices while
retaining saved revisions and request snapshots.

**Skill Builder:** create a package or clone an exact revision; enter the immutable
skill name, description, optional version and Markdown instructions. Add direct
`references/*.md` documents where useful. Investigation Skills can declare
capabilities and a metric contract through `loghawk.yaml`; declaring a capability
cannot make a disabled or unauthorized collector eligible. Use **Build**, **Model
Preview**, **Compare changes** and **Versions & Audit** to inspect instructions,
readiness, added/removed files and side-by-side or unified differences. A clone
retains its captured source as a comparison baseline. Save a revision after review.

Custom Skills and immutable revisions are stored in the server database;
`0029_custom_skills` adds `skills`, `skill_revisions` and `skill_events`.
Normal API database initialization applies pending server migrations. Built-ins
remain file-backed under `src/loghawk/skills/skillsbuiltin/`.

**Alice/Bob examples:**

- Bob (User) creates `payment-check`. Alice (User) can select Bob's Ready revision
  but cannot edit it. She can clone it; her copy has its own owner and Skill ID.
- Alice and Bob can each own a Skill called `payment-check`. Owner/revision chips
  distinguish them; editing Alice's copy does not change Bob's original.
- Bob publishes revision 4 after Alice selected revision 3. Her selected revision
  stays fixed. An Administrator can edit any custom Skill, but the resulting
  revision does not rewrite Alice's saved request.
- Alice (Power User) clones PromptSetBuiltin into `Alice Production RCA`.
  Bob (User) can view and select its Ready revision, but cannot clone/edit/delete it.
- If Alice and Bob are both Power Users with their own Prompt Sets, each can select
  the other's Ready set, but neither can edit/delete the other's set. An
  Administrator can manage either custom set; PromptSetBuiltin stays protected.

See [How to Do RCA and Investigation With LogHawk](Howto_Guides/How_to_Do_RCA_and_Investigation_With_LogHawk.docx)
for authoring steps, the full permission tables, selection behavior and worked
examples covering cloning, Drafts, deletion and saved revisions.

### Investigation skills

LogHawk has shared instruction-only skill utilities (`loader.py`, `runtime.py` and `capabilities.py`) in `src/loghawk/skills/`. The **SkillsBuiltin-Investigation** collection lives under `src/loghawk/skills/skillsbuiltin/investigation/`. Its explicit `catalog.json` allowlist names bundled packages under `packages/<skill-name>/SKILL.md` within that collection. The shared utilities also load the separate SkillsBuiltin-RawLogCorrelation and SkillsBuiltin-Remediation collections, plus captured custom revisions. Each skill uses YAML frontmatter containing its matching `name` and a nonempty `description`, followed by Markdown instructions. An optional string `metadata.version` identifies the version; otherwise the source content hash identifies it. Direct `references/*.md` documents are supported. Declared `allowed-tools` metadata grants no execution permissions. Scripts are not executed by this loader.

The core API provides `list_skills()`, `snapshot_skills(names)` and `read_snapshot_reference(snapshot, skill_name, reference_path)`. Listing exposes validated metadata only. Selection deduplicates names and freezes instructions, metadata and reference contents, with instruction, source, reference and package hashes. Reference loading reads a saved snapshot rather than reopening the installed package. Invalid YAML, aliases, duplicate mapping keys, unsafe tags, invalid names, unknown catalog entries and escaping resource paths are rejected.

| Loading limit | Maximum |
| --- | --- |
| Selected distinct skills per category | `LH_SKILLS_MAX_SELECTED` (default 3), separately for investigation, raw-log correlation and remediation |
| Each `SKILL.md` | 24 KiB UTF-8 |
| Each reference document | 16 KiB UTF-8 |
| Each optional `loghawk.yaml` capability sidecar | 8 KiB UTF-8 |
| Total selected source documents, sidecars and references per category | 64 KiB UTF-8 |

These are source-loading limits, not token-budget guarantees. Model input preparation budgets selected instructions and references together with the full prompt. Selected bundled instructions are captured exactly, separately from incident-evidence redaction, so their hashes remain reproducible. The existing investigation snapshot size limit still applies.

**Current status:** RCA Chat supports explicit skill selection and server-resolved collector contracts. The catalog contains `prometheus-investigation` for the LogHawk Kind demo and `kubernetes-troubleshooting` for pod-state and deployment-configuration investigation. Hawk Console skill-selection commands remain a separate follow-up. Built-in activation uses existing request settings, snapshots and audit events; custom authoring additionally needs the server registry migration `0029_custom_skills`. `PyYAML>=6.0,<7` is declared in both dependency files.

#### Kubernetes Troubleshooting v1.0

Choose **Kubernetes Troubleshooting** for current pod-state or deployment-configuration questions. Its required `kubernetes.pods.status` capability resolves to the existing `kubernetes-pods` collector; optional `kubernetes.deployment.configuration` resolves to `kubernetes-deployment-config`. Both retain AI-assisted confirmation. Skill activation supplies eligible contracts but executes nothing and grants no additional permissions.

The skill interprets pod phase, readiness, node placement and cumulative restart counts, plus deployment images, generations, replica counts and explicitly requested environment declarations. Namespace and deployment names must come from the user or evidence. An empty `environment_names` list reads deployment information without requesting specific variable values; Secret/ConfigMap contents are not resolved. It does not assume that Running/Ready pods establish application success, restart counts establish a cause/time, or current configuration proves historical configuration.

These collectors do not expose events, container termination reasons, resource usage, probe details or application logs. The skill reports these evidence gaps; it cannot independently verify OOM, CrashLoopBackOff or image-pull causes from the available pod summary. Current application impact remains UNKNOWN without qualifying request outcomes. No Prometheus metric names are assumed, and no remediation is executed. Select Kubernetes Troubleshooting alongside Prometheus Investigation when both infrastructure observations and the matching Kind-demo application metrics are needed. Their combined instructions and evidence must fit the model context budget; existing collector confirmation policies still apply.

#### Select and track a skill in RCA Chat

1. Below **Model routing**, open **Investigation skills > Choose skills**. Search by name, owner or instructions; filter **All skills**, **My skills** or **SkillsBuiltin** and browse result pages. Select up to **`LH_SKILLS_MAX_SELECTED`** (default **3**) per category. Chips show the owner/collection and pinned revision. Remove a chip with **×** or use **Clear — None**. No selection is the default. Choose the built-in Prometheus Skill only for its matching Kind-demo metric profile. Combined instructions and evidence must fit the model context budget.
2. Send the message. The Skill ID and exact Ready revision ID remain fixed until **New Chat**, and reconnection restores the recorded choices. Follow-ups create separate RCA request-history records and submit the same pinned revision IDs; they do not silently switch to newer revisions. A new request cannot capture a deleted Skill. Existing request retries/resumes use their saved snapshots. Older name-only requests retain their legacy selection behavior; the UI does not invent a historical revision.
3. The server freezes the instructions, version, package hash, reference contents and metric contract, then resolves eligible collectors matching the selected skill capabilities. Their exact IDs, versions, execution policies and complete argument schemas are supplied to the investigation model. No `prometheus-discover` call is required or permitted.
4. The model chooses and requests relevant collectors. Existing validation, permissions, confirmation, review and execution limits still apply. Activation does not execute a collector or consume a collector execution. Missing required capabilities are reported explicitly; no discovery fallback is used.

**Live investigation** and **RCA Request History** show **Investigation skill activated**, including resolved-contract counts. Expand its saved arguments/details for skill versions, package hashes and missing capabilities. Activation is methodology and contract delivery, not infrastructure evidence. Query results remain separate collector events.

Skill instructions and resolved contracts are included once in each prepared investigation input and counted in the complete prompt budget. They are not silently truncated to fit. Context preparation records `skill_context`; saved evidence views ending in `_skill_input` preserve the exact prepared instruction and contract blocks. For explicitly selected built-in/custom revisions, captured reference text accompanies the relevant Skill instructions and counts toward the input budget. Older name-only snapshots retain their earlier reference handling. Explanation and retries retain the request's frozen activation; the explanation model receives methodology and metric contracts without executable collector schemas. The separate raw-log correlation model keeps its own input.

Selecting a skill preserves historical-evidence priority. It does not force current queries or establish application health: measured outcomes are still required. Requests without a skill continue with general RCA instructions and normal collector discovery.

#### Skill capabilities and exact metric contracts

The optional `loghawk.yaml` sidecar declares required/optional capabilities and an exact metric contract. It uses the same strict YAML loader as skill metadata. Snapshot capture freezes both the original sidecar text and its validated declaration; the content and package hashes cover that declaration. Built-in query collectors advertise installed capabilities in `builtin_tasks/manifest.json`:

| Capability | Built-in collector |
| --- | --- |
| `prometheus.metrics.query` | `prometheus-query` |
| `prometheus.metrics.query_range` | `prometheus-query-range` |

`resolve_capabilities(skill_snapshot, eligible_collectors)` accepts the skill snapshot and the server's eligible collector catalog. It has no database, network or execution side effects. It returns every matching contract, exact IDs/versions, execution policies and complete argument schemas, along with missing required and optional capabilities. Multiple matches require target selection; the resolver does not guess environment or execute a collector. Missing required capabilities remain explicit. Resolution exceeding 32 KiB or eight matches per capability fails rather than truncating schemas. This limit is not a guarantee that the complete model prompt fits.

Approval, enablement and execution-policy filtering remain in the existing server catalog. The resolver is an internal API: passing a fabricated catalog is not an authorization path, and real execution must recheck existing runner controls. This stage declares capabilities for the two built-in query collectors only; it does not infer capabilities from custom collector names or descriptions. No capability database column is introduced and no approval settings are changed.

The bundled skill uses the `loghawk-kind-demo` instrumentation profile, verified against `simulate_prod/kind_incident_demo/app.py`:

| Exact metric | Declared type | Exporter labels | Intended use |
| --- | --- | --- | --- |
| `demo_requests_total` | Counter | `service`, `status` | Traffic and HTTP outcome changes |
| `demo_request_duration_seconds_bucket` | Histogram bucket | `service`, `le` | Latency quantiles |
| `demo_request_duration_seconds_count` | Counter | `service` | Duration observation count |
| `demo_request_duration_seconds_sum` | Counter | `service` | Observed duration sum in seconds |

These declarations describe expected instrumentation, not proof of live samples, current failures or retained historical coverage. Another application requires its own explicit metric contract. Service names and time bounds come from the user's request and evidence; additional labels are not invented. The AI writes PromQL and interprets actual values. Missing or empty results preserve uncertainty rather than triggering guessed replacement metrics.

**No `prometheus-discover` skill dependency or fallback:** the resolver excludes that collector, and the skill directs the model to query its exact declared metrics. Standalone `prometheus-discover` is now disabled in the manifest and this checkout's database registry; its sources and historical results remain available. RCA Chat now activates explicitly selected skills and supplies eligible contracts directly.

**Temporary historical-evidence priority.** New investigation requests now capture `investigation_priority="historical_evidence"`. This supersedes current-query focus: attached historical evidence, raw-log correlation and relevant RAG/runbook searches take priority. Raw-log continuations and historical/configuration collectors are available while the current checkpoint remains pending, subject to existing permissions and budgets. Current-outcome collection is a secondary objective, not an exclusive scheduling gate. The initial automatic raw-log analysis and required checkpoint classification remain in place. Current-status and checkpoint validation are unchanged: without qualifying recent outcomes, impact remains `UNKNOWN`, and an unfinished required current check can still make the investigation `PARTIAL`. Original historical findings are retained. LLM Usage context-preparation metadata records `investigation_priority`; older saved requests retain their captured scheduling. This is a temporary policy, not a new environment setting.


**Current-check collector references:** the LLM supplies JSON tool-call arguments such as `"collector_references": [{"id_type":"call_id","id":"<exact Call ID>"}]`. Prefer copying the ledger's `checkpoint_reference` object. A Call ID identifies the recorded collector call; a Run ID identifies its underlying execution. If supplying a Run ID, explicitly declare `"id_type":"run_id"`. LogHawk resolves it only when exactly one collector call in the same RCA request matches; unknown, ambiguous or incorrectly typed IDs are rejected. E labels and model-generated tool-call IDs are not collector audit IDs. Pending, historical-only and skipped checkpoints use an empty reference list. Legacy `collector_call_ids` remain accepted as Call IDs only; do not submit both fields. Saved checkpoints retain canonical Call IDs, and event details record submitted typed references and their resolved Call IDs (including resolutions completed before a later validation rejection). Resolution does not waive application-outcome, collection-time or query-scope eligibility checks. Readiness, deployment configuration and discovery cannot satisfy this checkpoint, and an accepted reference does not validate the model's numerical interpretation.

**Current-query focus (when the captured scheduling policy enables it).** Requests using current-outcome priority temporarily withhold additional model-selected raw-log analysis after successful current metric discovery while the required application checkpoint remains pending. The initial automatic historical correlation is retained. The model should inspect an application metric, discover an eligible query-collector contract, collect recent outcomes and record the actual execution's call ID. A recent application-outcome query does not require current raw-log attachments. A supported skip or partial finalization remains available when genuinely blocked; query execution, approvals and validation are unchanged. Raw-log actions become available again when the checkpoint is attempted or validly skipped, subject to the remaining budgets. LLM Usage context-preparation metadata records `current_query_focus` with the focus state, suggested workflow step and supporting metric-discovery call IDs. Older snapshots without this policy retain their original scheduling.

**Raw-log continuation recovery.** New requests return structured feedback when a known continuation is combined with extra fields. For example, `required_arguments: {"continuation":"C2"}` means send only that object; the saved continuation already specifies the selection and window. The rejection lists the forbidden extra fields, `same_error_count` and whether the mistake repeats. Stronger feedback is returned on repetition. Unknown continuations are not suggested as valid, and the server does not repair or execute rejected arguments. RCA History retains the rejected arguments and recovery feedback; the model receives that same feedback. This recovery is used when raw-log actions are available, not to bypass an active current-query focus.

**Query handoff after metric inspection.** Once a suitable application metric's type and labels have been inspected, investigation guidance directs the model to discover the exact query-collector contract and collect recent outcomes. It should repeat metric discovery only to resolve a specific missing detail. Raw-log correlation reads attached saved records; selecting today's window cannot fetch current logs from historical attachments. Independent historical correlation remains available and does not complete the current application check.

**Older tool reasoning under context pressure.** When a loop prompt exceeds its input budget, LogHawk can remove older assistant `reasoning_content` from the prepared input copy before reducing evidence detail. This applies only to complete tool-call batches with unique call IDs, matching tool replies and recorded terminal audit events. Batches without the required audit mapping are retained. The newest tool-call batch, visible assistant text, exact tool requests, tool replies and active argument-recovery feedback are preserved by this step. Existing rejection and discovery compaction may independently reduce their respective history views. Original request messages and audit records remain unchanged. RCA History's LLM Usage context-preparation metadata records `reasoning_history_compaction`, including `compacted_batches` and `removed_reasoning_chars`. This reduces repeated reasoning; it does not guarantee that every investigation fits its context budget.

**Current-check skip validation.** New investigation requests validate a `no_eligible_collector` checkpoint against saved collector-discovery audit results. Discovering metric names alone does not show that query collectors are unavailable. A returned eligible `prometheus-query` or `prometheus-query-range` contract contradicts that skip reason. An incomplete, paginated or oversized-schema lookup cannot establish absence.

For the built-in Prometheus path, both exact query-collector lookups must explicitly report `UNAVAILABLE` with recorded reasons. This establishes only that checked path; availability of other collectors remains unestablished. Alternatively, a complete unfiltered catalog lookup returning no eligible collectors supports catalog-wide absence. The server records the supporting discovery IDs and bounded availability reasons in `skip_evidence`, visible in RCA History's checkpoint arguments. Rejected checkpoints leave the current check pending; they do not run a collector or grant extra calls. The model must explain the actual blocker rather than repeat the skip category. Missing input must name what is genuinely missing; if capacity runs out first, current impact stays `UNKNOWN` with the unfinished step recorded. Older saved request snapshots retain their original skip-validation behaviour.

When collection is blocked, the model must record a specific `skipped` reason: no eligible collector after discovery, missing input, execution denied after recorded cancellation, or exhausted request capacity. An unfinished checkpoint receives at most one focused finish correction when useful budget remains. Normal, time-budget and error finalization preserve unfinished/skipped checks as an explicit partial-investigation gap; they cannot silently mark the check completed. Valid assessment content is retained. A required check cannot be downgraded to historical-only within that request. Older saved requests retain their original behaviour.

RCA Chat's live timeline and RCA History label these audit events **Current application check**.
Their headings show the checkpoint state instead of treating a successful audit
write as successful evidence collection:

| Saved checkpoint | Display | Meaning |
| --- | --- | --- |
| `pending` | Awaiting collection | The requirement was saved; application-outcome collection has not yet been confirmed. |
| `attempted`, all referenced executions succeeded | Collection completed | Application outcomes were collected successfully; see the assessment for application status and observation time. |
| `attempted`, all referenced executions failed | Collection failed | Collection failed; the attempts do not establish application impact or recovery. |
| `attempted`, mixed success and failure | Collection partially completed | Some outcomes were collected; inspect failures and coverage limitations. |
| `attempted`, referenced outcomes unavailable | Collection attempted — outcome unavailable | The view cannot establish the referenced execution results. |
| `skipped` | Collection skipped | Collection was skipped with a supported reason; current impact remains unverified. |
| `not_required` | Not required | The request was classified as not requiring a current application check. |
| Unfinished/skipped at finalization (`PARTIAL` audit event) | Current impact unverified | Finalization retained the checkpoint gap. |

The collection label comes from the saved executions referenced by `collector_call_ids`, not from the model-written checkpoint reason. **ONGOING / RECOVERY_OBSERVED / UNKNOWN** is the separate application status assessed from evidence. Successful collection alone does not establish recovery. Existing history uses the same display logic.

Details retain **Audit event: COMPLETED — checkpoint saved.** when the checkpoint
write succeeded. This is separate from collection state and does not establish
application health or recovery. Rejected updates remain **REJECTED** and do not
adopt the proposed checkpoint state. Older records without a recognized state
show **Checkpoint recorded**. This presentation does not change saved audit
statuses, collector scheduling, model turns or time budgets.

 In History's **Evidence & Inputs** tab, expand the event to inspect the requirement, reason, recorded collector IDs or skip details. These checkpoint events do not count as collector executions, and current application status is interpreted in the main explanation and validated independently of its assessment. Optional review can reassess the same saved observations.

**Independent historical raw-log analysis and current-impact checks:** new requests
capture `raw_correlation_scheduling_version=2`. Eligible attached raw-log analysis
can run automatically before the first investigation planning call, independently
of whether the current checkpoint is unclassified, pending, attempted or skipped.
A pending live check no longer blocks historical analysis of saved raw records.
After checkpoint classification, the model can request further eligible raw-log
analysis or continuations while the current check remains pending. These calls
run sequentially and retain the existing source/window eligibility, duplicate
protection, correlation allowances, shared correlation time budget, overall
investigation budget and finalization reserve. No new allowance or parallel model
execution is introduced.

The current-impact requirement remains separate. Discovery, recent application
outcome collection and checkpoint updates remain available; RAG and historical
infrastructure collection stay deferred while a required current check is pending.
Pre-execution validation still rejects historical or clearly infrastructure-only
queries for that live objective. Historical log correlation cannot mark a live
check attempted or establish ongoing impact/recovery. A qualifying current
collector run must still be recorded as attempted, or a genuinely blocked check
explicitly skipped with a supported reason. Finalization retains unresolved
current impact as an explicit gap.

If raw-log sources exist but finalization prevents initial analysis from starting,
RCA History retains a **SKIPPED** raw-log report with the scheduling reason. This
report does not consume a raw-log model call or pretend that records were selected
or examined. If an analysis already produced a report, its own coverage/failure
information is retained rather than adding a duplicate skip report. No raw-log
step is added when the snapshot has no `raw-logs` sources. Older saved requests
without the new scheduling version retain their captured ordering and prompts.
Restart the API and start a New Chat to use the independent scheduling policy.

**Prometheus discovery Version 3 (disabled):** its source and saved results are retained for compatibility. The manifest registers `prometheus-discover` disabled by default, and the existing checkout registry entry has been disabled. It is excluded from the eligible collector catalog and blocked from execution. Query collectors remain available. Registration preserves existing administrator enablement settings, so the manifest alone does not disable an existing entry. The committed Alembic migration `0027_disable_metric_discovery` applies that change once when the server database upgrades to head through the normal initialization path. It disables enabled built-in Python `prometheus-discover` entries regardless of version and preserves approval, execution policy and historical records. Already-disabled entries are unchanged, the Console database is excluded, and downgrade does not automatically re-enable discovery. New installations use the disabled manifest default. Restart the API after deploying the migration so the normal database initialization can apply it. New RCA guidance uses exact metric contracts or saved evidence and direct query collectors. Approval and execution policy are preserved; no collector code or historical evidence is deleted.

**RCA-to-remediation basis:** new remediation snapshots freeze a structured
`remediation_basis` containing the selected request/attempt, that exact attempt's
review outcome, incident-reported services and time windows, reviewed assessment
when available, representative correlation chains, coverage and unresolved questions.
Selecting no explanation does not silently select the latest review. A missing,
failed or skipped review remains explicit. Existing snapshots can be projected
conservatively without changing their stored contents or hashes.

The planner receives complete chain/supporting-record packets before supplementary
individual evidence previews. Packets that do not fit are omitted as a whole and
counted in `omitted_correlation_chains`; header omissions are separately counted.
The full frozen inventory remains accessible through saved-evidence reads. These
packets are AI interpretations, not independent observations or proof of causation.

Plans retain partial/inconclusive/unreviewed RCA limitations and required current
checks. Current impact stays UNKNOWN unless separately established by an appropriate
observation; planning performs no live checks. Server validation requires primary
saved observations for an action, records previous-state capture gaps, and preserves
existing precondition, rollback and verification requirements. Source uncertainty and
unknown current-state checks appear as missing evidence/blockers; the plan remains
NEEDS_INPUT where these gaps remain. Human edits pass through the same validation.
AI review, READY_FOR_REVIEW, or a proposed collector verification does not authorize
or prove execution/recovery. No extra model call, collector run, database migration
or remediation execution capability is added by this handoff.

**Historical findings versus current impact:** when a user asks whether an issue
is still happening or requests remediation, the investigation model is guided to
collect recent application logs or request/error metrics within its normal tool
budgets. Current server UTC time is supplied for each investigation turn. Historical
incident dates/evidence windows stay unchanged; historical-only work does not
require live collection. Collector discovery alone supplies no current observation.

New request snapshots store a current-status policy (format 1, five-minute lookback
before capture). The existing conclusion-review call additionally returns:

- `ONGOING`: recent application failures, explicitly dated `as_of`.
- `RECOVERY_OBSERVED`: recent successful request processing with sufficient traffic
  and coverage for affected services, explicitly dated `as_of`.
- `UNKNOWN`: no usable current observations, inconclusive outcomes, failed
  collection, exhausted budgets, or skipped/failed conclusion review.

Validation checks supplied citations and candidate observation timestamps from the
exact model view. Collector completion time is not an application-event timestamp.
Known pod/configuration/discovery collectors and infrastructure-health PromQL are
excluded as sole application-outcome candidates. AI still judges outcome meaning,
traffic sufficiency and service scope; validation does not certify that judgment.
A conclusive `as_of` must equal the latest shown observation among cited candidates.
No traffic, empty query results, readiness, `up`, fault expiry, configuration and
Stage C's last anomaly timestamp alone establish neither recovery nor ongoing
impact. Results are dated observations, not continuous monitoring; conditions may
change during a long investigation. Old snapshots without the policy retain their
review format and current impact remains UNKNOWN. Start a new request to use it.

The rendered explanation and selected remediation basis retain current status,
as-of time and citations. A saved status is not fresh execution verification:
current configuration/impact preconditions must still be checked before changes.
Existing Prometheus query collectors can retrieve application metrics when those
metrics are scraped and accessible. If no eligible collector can retrieve outcomes,
report UNKNOWN and recommend attaching recent evidence classified as Raw logs.
This change adds no new collector, model call or execution capability.

**Raw-log budgets and history:** `LH_LLM_TOOL_MAX_RAW_CORRELATION_CALLS=4` is the administrator ceiling across all raw-log model calls in one request; mode defaults are Quality 4, Balanced 2 and Performance 1. These calls do not consume collector discovery/execution allowances or investigation model turns. `LH_LLM_RAWLOG_CORRELATION_TIMEOUT_SECONDS=1800` in the example below is one shared active-time budget for raw-log preparation and analysis across all batches, not 1800 seconds per batch (code default: 600). Each model call is also capped by the remaining investigation working time after protecting the finalization reserve, and by `LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS`. Human confirmation waits do not replenish or consume the separate raw-log budget. Raw-log input/output sizes use `LH_LLM_RAWLOG_CORRELATION_CONTEXT_LENGTH` and `LH_LLM_RAWLOG_CORRELATION_MAX_TOKENS`. The final explanation retains its separate reasoning model, context/output settings and `LH_LLM_REASONING_TIMEOUT_SECONDS`. The former `LH_LLM_RAW_CORRELATION_TIMEOUT_SECONDS` environment variable is no longer read; rename it to the new spelling.

**Model routing:** below Investigation mode, RCA Chat places **Investigation model**, **Reasoning model**, and **Raw-log correlation model** side by side; they stack on small screens. A non-empty `LH_LLM_RAWLOG_CORRELATION_MODEL_LIST` supplies the correlation choices and defaults to its first entry. An empty list uses `LH_LLM_RAWLOG_CORRELATION_MODEL`. The chosen model and correlation budgets are saved with each request and retained across confirmation and reconnection. Existing pending requests keep their saved settings and remaining budget. Changing the correlation model affects new requests; explanation regeneration reuses the saved correlation reports.

Live progress shows the raw-log phase and call counter. Live activity and RCA History Timeline group a correlation operation and its explicitly linked model invocation into one expandable entry. Expand it for the model, timing, timeout, prepared-input coverage and any error. Older runs use their recorded evidence-view links; unmatched invocations remain visible. LLM Usage continues to show every individual invocation. RCA History retains the model invocation, exact prepared input, coverage, validated citations, supporting events and errors. A validated citation establishes that a supplied saved record exists, not that the AI's interpretation is correct. Failure or incomplete coverage is retained for the broader assessment. **Retry / Regenerate AI Explanation reuses saved correlation reports; it does not rerun raw-log analysis.** Start a new RCA request to analyze a changed evidence selection or obtain new correlation results. Restart the API and Temporal worker after deploying these changes; rerun the pipeline with the new versions and import its output to obtain explicit evidence windows. Existing saved requests and source files are unchanged.

**Limits and confirmations:** server configuration sets administrator ceilings. `LH_LLM_TOOL_MAX_MODEL_TURNS` defaults to 15. Discovery and execution-request defaults remain 5; the configuration example below uses 10 for each. `LH_LLM_TOOL_MAX_RAG_SEARCHES` defaults to 5 and separately limits RAG searches. Rejected discovery requests consume their allowance. A collector execution request consumes its allowance after its ID, version and arguments are validated and it passes duplicate detection. Failed or cancelled accepted requests count once; confirmation does not count again. Pre-execution validation and duplicate rejections remain in RCA History without consuming the execution allowance. There is no separate collector-execution setting. RAG searches permit at most one search per model turn and do not consume collector discovery or execution allowances. An identical RAG query and limit is not repeated within the request.

**Discovery recovery:** searching an exact installed built-in collector name returns
that collector or explicit availability reasons, such as disabled/unapproved state,
an ineligible execution policy, or registration mismatch. It does not substitute
loosely related collectors. Availability is separate from pagination and oversized
contracts: an eligible collector may still need a different page or more context.

If the model repeats the same validated discovery query, limit and offset, LogHawk
restores its complete saved contracts instead of returning only a cache pointer.
Discovery is then temporarily removed from offered actions until an accepted
collector execution, valid new RAG/raw-analysis work or checkpoint status changes. Valid
execution and supported checkpoint/finalization actions remain subject to existing
policy, current-check requirements and budgets. The model must not perform extra
work merely to unlock discovery. Repeated discovery still consumes its existing
request allowance; no extra model turns or automatic executions are granted.
Older pending requests with an incomplete cached reply refresh that lookup before
recovery. Prepared-input details in RCA History record
`discovery_recovery_active` and the prior tool-call ID when recovery applies.
The recovery instructions live in
`src/loghawk/prompts/promptsetbuiltin/collector_tools/discovery_recovery.txt`.

**Investigation modes:** select a mode above RCA Chat before submitting. The default is controlled by `LH_RCA_DEFAULT_MODE` and is Balanced if unset. The server resolves and saves its effective limits with the request, and RCA History shows the saved mode and limits.

If an investigation is marked **PARTIAL** because it reached its model-turn limit, the response explains that saved evidence is retained and recommends starting a New Chat with a mode that displays a higher model-turn limit, if available. This allows more assessment turns but does not guarantee completion.

| Maximum per request | Quality | Balanced | Performance |
|---|---:|---:|---:|
| Model turns | 15 | 8 | 5 |
| Discovery requests | 10 | 4 | 2 |
| Execution requests | 10 | 4 | 2 |
| RAG searches | 5 | 2 | 1 |
| Raw-log correlation model calls | 4 | 2 | 1 |

These are ceilings; an investigation can finish earlier. Quality permits more evidence and alternative explanations, Balanced permits moderate investigation depth, and Performance focuses on supplied evidence and a few additional checks. Administrator ceilings can reduce any preset; the UI displays the effective values. Selection stays fixed while a request is running or awaiting confirmation. Clients that omit a mode, including existing Hawk Console requests, retain configured ceilings. Mode selection does not change collector eligibility, argument review, confirmation or redaction. More investigation capacity does not guarantee a more accurate conclusion or a particular response time.

**Live activity:** RCA Chat polls authenticated request progress about every two seconds and displays the current step, total and step elapsed time, investigation and explanation budgets, counters, and saved activity. Expand activity to inspect redacted arguments, evidence summaries, execution run IDs and failures. Successful execution with no matching data is shown separately from a failed execution. Confirm or cancel a pending collector in the same request. Refresh reconnects using its saved tracking ID; repeated submissions with that ID do not execute the request again. While a model response is pending, the panel reports the wait and applicable timeout; it does not infer internal model reasoning or a completion percentage.

Pending confirmation saves the conversation, evidence references, remaining processing time, counters, duplicate tracking and queued actions in `llm_tool_requests.state_json`. Confirm continues the same request. Cancel skips that proposed collector and lets the investigation assess previous evidence or choose another action. Human waiting time is excluded from `LH_LLM_TOOL_TIMEOUT_SECONDS`; pending confirmations retain their existing expiry. Confirmations never reset request limits, even after a server restart.

**Saved discovery contracts:** If the model repeats a lookup whose complete response is still saved in the current request, LogHawk reuses that response. New replay events appear as **Saved collector contracts reused** in live progress and RCA History, rather than as another completed catalogue lookup. Replays have a separate `discovery_replays` count and do not consume another discovery lookup allowance. They still consume their model turn and do not reset no-progress recovery. The model receives the full saved contracts plus an explicit reuse notice. Requests for invalid arguments and real lookups retain their existing limits; skill-supplied contracts need no lookup. Existing historical events are not rewritten.

**No-progress recovery:** A native tool call alone does not establish progress. After processing each investigation turn, LogHawk checks for newly supplied collector contracts, accepted collector execution requests, new RAG/raw-log analysis attempts, or a checkpoint status change. Rejected arguments, narration and repeated pending declarations do not reset recovery. Three consecutive model turns without progress trigger one finish-only finalization attempt within the remaining model-turn and time budgets. If it cannot produce a validated assessment, planning stops and saved evidence is retained. Unverified current impact remains unverified; the stop message identifies the lack of progress rather than recommending a larger mode. LLM Usage context-preparation details record `no_progress_turns` and the finalization reason. This bounds repetition, not the duration of individual calls.

The initial pending current-check declaration is accepted. Later pending declarations, including reworded reasons, are rejected without replacing the saved checkpoint; rejected attempts remain in RCA History. The model must collect application outcomes, record a supported skip or finish with the gap. Stage A/B feature names such as `http_5xx_count`, `error_rate` and `timeout_count` do not establish Prometheus metric names or types. PromQL must use an applicable metric contract or saved Prometheus evidence; missing metric information should lead to a relevant documentation search or an explicit limitation.

**Citation consistency and review drafts:** Every E-label mentioned in an assessment claim is checked along with its structured references. Valid supplied labels are merged into the readable Evidence line. Saved-but-omitted, unknown or unavailable labels and reference-count excesses preserve a separate readable draft with per-claim warnings and **Explanation needs citation review** status. They do not replace a validated assessment or become a validated remediation basis. Original labels and model output are retained for audit; references are not silently dropped. Malformed JSON, invalid schemas and other size violations remain errors. Retry/Regenerate uses saved evidence with no collectors, searches or correlation reruns; no extra model call is made automatically just to repair citations.

**Find cited evidence:** RCA Request History has a collapsed finder above its tabs. Search an E-label such as `E9`, a file, collector or incident, then select its saved record, result or excerpt. It uses the request's saved privacy-filtered snapshot and existing results, including older requests where content remains available; it never fetches current source files. An unavailable-content message is shown if the record cannot be resolved. Presence in the finder does not prove the record was supplied to a particular model call. Existing saved explanations are not rewritten.

**History and results:** RCA Chat, RCA History and Hawk Console RCA Output show investigation progress and the saved assessment. Timeline distinguishes investigation evaluation, raw-log correlation, narration correction, collector execution, RAG search and explanation. Only collector events contribute to collector success/failure counts. Assessment references are checked against selected snapshot records, saved collector results and retrieved excerpts. This validates provenance, not the correctness of an AI interpretation.

**Final assessment:** the Investigation model's validated **finish_investigation** result is retained as a provisional assessment. The selected Reasoning model then reviews the saved evidence and produces the final validated assessment. This adds one model call after the investigation loop; if it fails, the provisional assessment remains saved and can be retried without rerunning collectors or RAG searches. Prompts target a concise assessment of roughly 500-700 tokens with primary evidence references, while retaining uncertainty, stop reasons and coverage caveats. Response shape and all evidence labels are validated before exact duplicate labels are removed. The limit of ten references per claim applies to distinct labels; an assessment with too many distinct references is rejected without discarding them.

**Finalization reserve:** `LH_LLM_TOOL_FINALIZATION_RESERVE_SECONDS=300` requests
five minutes from the existing investigation budget for a final assessment. The
effective reserve is `min(configured reserve, overall investigation budget × 0.25)`.
The 25% cap keeps short requests from reserving their entire budget. A 5,400-second
investigation therefore reserves 300 seconds; a 300-second investigation reserves
75 seconds. The effective value is saved with new requests and retained across
confirmation pauses. This is reserved active processing time, not extra time or
another model-turn allowance.

Ordinary investigation model calls use:

```text
min(model-call timeout, remaining investigation time − effective reserve)
```

For example, with 3,516 seconds remaining, a 300-second reserve and a 3,600-second
model-call limit, another ordinary call can receive up to 3,216 seconds. The loop
no longer switches to finalization merely because a long model-call timeout made
the previous proportional threshold large. Raw-log model calls also protect the
reserve and retain their own shared correlation budget. Finish-only and structured
final-assessment calls may use the reserve; the final Reasoning explanation still
has its separate timeout.

When working time reaches the reserve, including during model-input preparation,
the server finalizes from saved evidence within remaining time and turn limits.
If an ordinary call fails at that boundary, it can use a remaining turn to finalize
rather than immediately abandoning assessment. Stop RCA remains effective. The
Timeline and saved invocation input show the finalization reason, remaining time
and reserved seconds. This does not make inference faster or guarantee valid tool
calls or a completed final assessment. Collection, preparation or provider overruns
can reduce the time actually available for finalization. Restart the API and use
a new chat after changing this setting.

**Timeout and turn limits:** `LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS` limits one model call in the investigation loop. For ordinary investigation model calls, its effective limit is the smaller of that value and the working time remaining after subtracting the saved finalization reserve from `LH_LLM_TOOL_TIMEOUT_SECONDS`. Finish-only and structured final-assessment calls may use the reserve, while still respecting the overall deadline and model-call cap. The overall setting bounds active server-side investigation processing across model and tool work; it excludes time spent waiting for human confirmation. `LH_LLM_REASONING_TIMEOUT_SECONDS` is a separate budget for the Reasoning model final assessment and each retry. Explanation retries use saved evidence and do not rerun collectors or RAG searches. `LH_LLM_TOOL_MAX_MODEL_TURNS=15` is a count limit, including narration-correction turns; it is not a timeout. The investigation may stop earlier, and the first applicable time or turn limit reached ends the loop. Timeouts and exhausted limits retain collected evidence and report a partial investigation; longer limits allow longer waits but do not make model generation faster.

**Why an RCA input may show 1,500 characters:** there is no environment variable set to 1,500. `LH_LLM_TOOL_MAX_RESULT_CHARS=6000` is the starting character ceiling per model tool result. Prompt preparation estimates the complete input and fits it within the available token budget, bounded by `LH_LLM_TOOL_CONTEXT_LENGTH - LH_LLM_TOOL_MAX_TOKENS` and the current request budget. It drops older chat turns first, then reduces model-facing evidence limits. The investigation snapshot builder also allocates at most `min(1500, remaining character space / included sources)` characters to each attached collector-evidence source. That 1,500-character value is an internal per-source allocation cap, not an environment setting; the actual allocation can be smaller. RCA History records the effective model-input limits.

Think of a context window as one shared token budget for the model's input and answer in a single call. The configured `CONTEXT_LENGTH` is the total capacity. The corresponding `MAX_TOKENS` is the maximum answer length, and LogHawk reserves that space before preparing the input:

```text
Total context window             16,384 tokens
Reserved for model output       - 4,096 tokens
Maximum input budget             12,288 tokens
```

For example, RCA History's `estimated_input_tokens: 11045` means the prepared input was estimated at 11,045 tokens, within the 12,288-token budget. It does not describe the answer size. The input includes instructions, conversation, applicable tool descriptions, selected incident and evidence context, collector results and RAG excerpts. The model may produce fewer than 4,096 answer tokens. A request-level budget can reduce the available input further. The same calculation applies separately to Investigation (`LH_LLM_TOOL_*`), Reasoning (`LH_LLM_REASONING_*`) and Raw-log correlation (`LH_LLM_RAWLOG_CORRELATION_*`) model calls, using each model's own context and output settings.

Tokens and characters are different measures. `LH_LLM_TOOL_MAX_RESULT_CHARS` is a starting **character** cap for one model-facing tool result; prompt preparation can lower its effective limit. Increasing a model's `MAX_TOKENS` alone reserves more output space and leaves less room for input evidence. Increasing its context can admit more input but uses more memory. The Qwen3 listing advertises a 256K context for `qwen3:4b-instruct`, which is a model capability rather than a practical target for every laptop. Ollama cautions that memory use increases with longer context windows: [Qwen3 model listing](https://ollama.com/library/qwen3/tags), [Ollama context guidance](https://ollama.com/blog/streaming-tool).

Prometheus vector compaction factors out labels shared by series and, if the result still exceeds the available limit, removes series from the end in source order; it does not evenly sample vector series. Matrix results can have time points sampled before series are removed. If RCA History reports `included_series: 0` and `omitted_series: 16`, those series were omitted from that model view; check saved collector evidence to see what the collector returned. Returned evidence is retained separately before model compaction, subject to any limits already applied by the collector or runner.

The Reasoning model uses `LH_LLM_REASONING_TIMEOUT_SECONDS` for the final assessment and each explicit retry. Investigation explanations request the assessment JSON schema from the provider and validate the returned structure and evidence references. Malformed output or unsupported labels leave explanation retryable. **Retry AI Explanation** and **Regenerate AI Explanation** use saved evidence and the reasoning model selected for the request, without running collectors or RAG retrieval again. The saved provisional assessment remains available when reasoning fails.

Investigation prompts live in `src/loghawk/prompts/promptsetbuiltin/investigation/`; each request snapshots the prompt text and hash it used. Restart the API server after changing configuration or prompt files.

![Web UI investigation RCA — screen 1](loghawk_webui_investigation_RCA_auto_screen1.jpg)
![Web UI investigation RCA — screen 2](loghawk_webui_investigation_RCA_auto_screen2.jpg)
![Web UI investigation RCA — screen 3](loghawk_webui_investigation_RCA_auto_screen3.jpg)
![Web UI investigation RCA — screen 4](loghawk_webui_investigation_RCA_auto_screen4.jpg)

### AI Remediation: create and review plans

Open **AI Remediation → Create Remediation** in the Web UI. Planning generates
and validates proposals without executing remediation, rollback or verification
tasks. Execution is a separate flow under **Execute Remediation Plan**, after
input preparation and approval of an exact saved revision.

1. Search for an investigation, then select its saved RCA request.
2. Choose the saved investigation assessment or a completed explanation attempt.
   The selection freezes that request's evidence and RCA basis; attachments added
   later do not silently change this plan.
3. Optionally add a title, goals, constraints and follow-up instructions. Choose
   the **Remediation model** and optionally choose **Remediation skills** beside it,
   then start planning.
4. Follow **Planning activity** for model calls, task discovery, evidence reads,
   runbook searches, limits and failure details. You can navigate away and reopen
   the saved plan from **List Remediation**.
5. Review each proposed remediation beside its rollback, including previous state,
   current preconditions, dependencies, verification and readable evidence citations.
   Alternatives are shown separately from the ordered steps.
6. Submit follow-up instructions to generate a new revision, or review the step JSON
   and save edited/excluded steps as a new revision. Dependency and argument errors
   must be corrected before edits can be saved. Earlier revisions remain available.

Only the plan owner can revise it. Administrators and Power Users can also read
other owners' plans; source selection follows existing investigation and RCA
access rules. **List Remediation** supports title/owner search, status filters and
pagination.

**What the statuses mean**

| Status | Meaning |
| --- | --- |
| Queued / Planning | A saved planning attempt is waiting or running. |
| Ready for review | The proposal passed structural and reference checks. It still requires human review and is not execution approval. |
| Needs input | The proposal is saved with blockers such as missing task definitions, unresolved parameters, missing verification or evidence gaps. |
| Failed | The model or validation could not produce a usable plan within the budgets. Review activity and generate a new revision. |
| Interrupted | The API worker stopped renewing its lease. Reopen the plan and generate a new revision; it is not automatically rerun. |

The planner discovers only registered tasks with the appropriate kind:
`remediation`, `rollback`, or `collector` for proposed verification. It inspects
exact versions and records artifact/schema hashes. A missing action is marked
`TASK_REQUIRED`; the model cannot manufacture executable task definitions.
Unavailable or unapproved task versions remain blocked. Historical evidence does
not establish current target health, so preconditions and recovery verification
remain part of the review.

Redaction is enabled by default and applies to saved planning evidence, instructions,
task descriptions/defaults, proposed values and diagnostics. Redacted values remain
unresolved; they do not become usable credentials. Disabling redaction for this plan
cannot restore values already removed from its saved RCA source.

**Optional remediation skills**

In **Create Remediation** or **Refine this plan**, use the searchable
**Remediation skills** checklist beside the model selector. No skills are selected
by default. Selected skills appear as removable chips; selection is locked while
submitting or planning. On smaller screens, the controls stack vertically.

The **SkillsBuiltin-Remediation** collection is stored under
`src/loghawk/skills/skillsbuiltin/remediation/` and currently contains:

| Skill | Planning guidance |
| --- | --- |
| `kind-demo-payment-fault-remediation` | Inspect the exact registered disable/restore task contracts; require evidenced target UID, image, original expiry and scenario; preserve previous state and propose an explicit rollback. |
| `kind-demo-recovery-verification` | Propose post-change configuration, rollout, per-service traffic and freshness checks using the registered recovery collector. Missing measurements and zero traffic do not establish recovery. |

These skills target the `kind-loghawk` / `loghawk-demo` payment fault simulation.
The paired tasks are `kind-demo-disable-payment-fault` and
`kind-demo-restore-payment-fault`; their default `dry_run=true` previews the change.
Rollback deliberately restores the lab fault only within its original unexpired
deadline. `kind-demo-application-recovery` is a read-only collector returning
measurements; it does not decide recovery. None of these tasks or collectors is
executed by the planning UI. Historical RCA evidence alone cannot establish the
current fault configuration or supply an unknown post-remediation completion time.
Keep such inputs unresolved until evidenced.

Each new plan freezes its selected Skill IDs, revision IDs, instructions, versions
and package hashes in revision settings. The picker includes built-in and custom
Ready Skills with owner/revision chips. An AI revision with unchanged selection
retains the base snapshot; an explicitly changed selection captures the requested
Ready revisions. API revisions omitting both selection fields inherit the base;
`skill_selections=[]` explicitly selects none. Legacy `skill_names` remains supported. Saving reviewed JSON
edits preserves the base revision's captured skills without a model call. Older
plans without skill settings continue with no additional skills. Review the saved
names, owners, revisions, versions and SHA-256 hashes in **Source & model usage**; model invocation
metadata records `context_preparation.remediation_skill_context`.

**Configurable skill selection limit**

```ini
# Maximum selected skills per category for new requests/plans.
LH_SKILLS_MAX_SELECTED=3
```

This positive integer applies separately to **Investigation skills**, **Raw-log
correlation skills** and **Remediation skills**. For example, `5` permits up to five
in each category, rather than five shared across the categories. API validation,
skill capture and UI selection counters use the server setting. Saved snapshots
retain their captured selection limit; changing it does not remove existing saved
selections. Snapshots created before this setting retain their original limit of 3.

The existing per-skill 24 KiB and combined snapshot 64 KiB limits still apply.
Selected instructions also consume the relevant model's input budget. Remediation
planning retains selected instructions during context reduction; if they cannot
fit with the task schema and minimum source projection, the attempt fails with
instructions to select fewer skills, shorten instructions or increase
`LH_LLM_REMEDIATION_CONTEXT_LENGTH`. Extra skills do not increase model turns,
timeouts or available execution permissions.

Restart the API server after changing `.env` or applying this integration, then
refresh the Web UI. No database migration or additional package installation is
required.

**Planner configuration**

```env
LH_LLM_REMEDIATION_MODEL_LIST=qwen3:4b-instruct,bonsai-2:9b
LH_LLM_REMEDIATION_MODEL=qwen3:4b-instruct
LH_LLM_REMEDIATION_CONTEXT_LENGTH=12288
LH_LLM_REMEDIATION_MAX_TOKENS=3072
LH_LLM_REMEDIATION_TIMEOUT_SECONDS=1800
LH_LLM_REMEDIATION_MODEL_CALL_TIMEOUT_SECONDS=600
LH_LLM_REMEDIATION_MAX_MODEL_TURNS=8
LH_LLM_REMEDIATION_MAX_DISCOVERY_CALLS=10
LH_LLM_REMEDIATION_MAX_EVIDENCE_READS=4
LH_LLM_REMEDIATION_MAX_RAG_SEARCHES=2
LH_LLM_REMEDIATION_MAX_RESULT_CHARS=6000
LH_LLM_REMEDIATION_MAX_PLAN_STEPS=10
LH_LLM_REMEDIATION_MAX_PLAN_CHARS=200000
LH_LLM_REMEDIATION_MAX_REJECTED_PLAN_CHARS=200000
LH_LLM_REMEDIATION_MAX_VALIDATION_REPAIRS=2
```

| Setting | Meaning |
| --- | --- |
| `LH_LLM_REMEDIATION_MAX_PLAN_CHARS` | Positive character ceiling for the complete serialized plan JSON, including keys, arguments, rollback and verification. Applies to AI proposals and reviewed edits. |
| `LH_LLM_REMEDIATION_MAX_REJECTED_PLAN_CHARS` | Positive character ceiling for each rejected proposal captured after the revision's configured redaction step. Audit details record its original character count and any truncation. |
| `LH_LLM_REMEDIATION_MAX_VALIDATION_REPAIRS` | Nonnegative maximum additional proposal repairs after the initial validation rejection. `2` permits at most three rejected submissions in total; `0` stops after the first rejection. Repeating the same proposal and error stops earlier. |

Character ceilings are separate from tokens. Increasing them does not increase
`LH_LLM_REMEDIATION_MAX_TOKENS` or `LH_LLM_REMEDIATION_CONTEXT_LENGTH`, and does
not guarantee that a rejected proposal fits the next model input. Recovery keeps
the rejected proposal and error within the existing context calculation.
If capture is truncated, recovery stops with an explicit message.

Contract inspection during recovery reads metadata only and uses the remaining
discovery, model-turn and time budgets. The repair count does not add model
turns or time. Every repaired proposal is validated again.

Restart the API server after changing these settings. New revisions snapshot
their configured values. Older revisions missing the new fields use the
server's loaded values for those fields; existing saved limits remain in use.

A nonempty model list supplies the dropdown and its **first entry is the default**.
If the list is empty, the single `LH_LLM_REMEDIATION_MODEL` is used.
The planner uses LogHawk's configured LiteLLM provider and credentials.

- **Context length** covers input plus reserved output. With these settings,
  `12288 − 3072 = 9216` tokens are available for the complete input, including
  instructions, tool schemas and evidence. Token estimation includes headroom.
- **Maximum tokens** caps one model response; increasing it alone reduces input space.
- **Planning timeout** is the overall budget after the background attempt starts,
  including model calls and retrieval. **Model-call timeout** bounds each individual
  model invocation and is also capped by the time remaining.
- **Model turns** includes recovery/finalization calls. The planner reserves a final
  structured response when it reaches the last turn or has little time remaining.
- **Discovery calls** covers task lists, verification collector lists and contract
  inspections. **Evidence reads** accesses frozen evidence; **RAG searches** retrieves
  background runbooks. These are maxima, not required steps. Identical successful
  reads may reuse their saved result without consuming another read.
- **Result characters** caps model-facing evidence/tool results. Complete saved
  sources remain separate. Older complete tool exchanges may leave the input when
  necessary; previously shown evidence labels retain their server mapping.
  Task contracts are either shown in full or explicitly rejected as too large.
- **Plan steps** limits the ordered plan (1–50 configured maximum); alternatives are
  separate proposals requiring a reviewer-selected revision.

Prompts live in `src/loghawk/prompts/promptsetbuiltin/remediation/`. Each revision saves its settings,
prompt text/hashes, source snapshot and task catalog. New revisions use current
planner settings; completed revisions retain their original values. Restart the
API server after configuration or prompt changes. The normal database startup
migration creates the remediation tables. Neither this planning phase nor the
approved direct execution flow below requires a Temporal worker.

### AI Remediation: prepare, approve and execute

Open **AI Remediation → Execute Remediation Plan**, or choose **Prepare / execute**
from a saved plan. This is Stage E's direct execution flow: the API coordinator
uses the existing shared `lhrunner`; **no Temporal worker is required**.

1. Select the plan and exact revision. Review its frozen RCA basis, proposed
   targets, current preconditions, paired rollback and verification conditions.
2. Choose **Dry run — preview only** or **Execute — apply changes**. Dry run is
   offered only when the reviewed task contracts support it; Apply is never
   silently selected as a fallback.
3. Enter the schema-labelled inputs. Change inputs must be concrete. Eligible
   rollback and verification fields can use the same step's captured before-state;
   verification can also use its successful Execute completion time.
4. Click **Save Prepared Revision**. This saves reviewed inputs and mode as a new
   revision without a model or task call. Review any remaining blockers.
5. An Administrator or Power User clicks **Approve Plan**, immediately left of
   **Execute All Steps**. Approval identifies the exact saved revision and hash.
   A later input or mode change requires another prepared revision and approval.
6. The owner confirms the current target/preconditions, then clicks **Execute**
   for one dependency-ready step or **Execute All Steps** for the reviewed order.
   A human precondition acknowledgement is recorded; it is not an automatic
   current-state measurement.

| Permission | Administrator | Power User | User |
| --- | --- | --- | --- |
| Prepare or revise own plan | Yes | Yes | Yes |
| Read another owner's plan and execution history | Yes | Yes | No |
| Approve or revoke an accessible prepared revision | Yes | Yes | No |
| Execute own approved plan; Stop own execution | Yes | Yes | Yes |
| Execute another owner's plan | No | No | No |

Approval can be given by the owner when the owner has an approving role; there is
no mandatory different-person rule. Revision approval does not override current
task-version approval, enabled status, execution policy, pinned artifact/schema
hashes or argument validation. Missing task contracts require planning refinement.

**Verification, Stop and rollback.** The full blue-bordered workspace shows saved
task activity, step/total elapsed time, estimated task timeout, last status check
and Task Run IDs. Stop is cooperative: the current task may finish and its result
is retained. A successful change followed by failed verification can use **Retry
Verification**; this runs collectors without repeating the mutation. **Rollback**
requires explicit confirmation and uses the reviewed task and captured receipt.
The Kind-demo rollback intentionally restores the simulated fault and cannot
extend its original deadline.

Only one execution can be active for a plan. Unknown mutation outcomes are not
automatically replayed; an **UNKNOWN** execution blocks further execution of that
plan across revisions. Inspecting the target does not itself clear that block.
Successful saved mutation receipts are reused where allowed. Automatic rollback,
automatic process-interruption resumption and escalation are not implemented.

**Execution History.** Open **AI Remediation → Remediation Execution History**.
Search plan titles, owners, Execution IDs or Task Run IDs; filter by mode,
operation, status and creation time. Date controls use the browser's timezone and
send UTC bounds: Created from includes its instant; Created before excludes it.
**View details** shows the exact revision, recorded approval ID, plan hash, pinned
task contracts, saved arguments/results, verification outcomes and Run IDs.
History is read-only; operational actions remain in the execution workspace.

| Saved state | Read it as |
| --- | --- |
| Queued / Running | Accepted or active; inspect action status and timestamps to see whether a task started. |
| Preview completed | Preview tasks completed; no changes applied and no recovery claim. |
| Completed | The selected steps and their reviewed verification completed; this is not continuous health monitoring. |
| Paused | Inspect the failed/rejected task or verification result before selecting the next permitted action. |
| Rolled back | The reviewed rollback task completed; application health still needs separate observation. |
| Unknown | A mutation may have started without a confirmed outcome; automatic replay is blocked. |
| Stopped / Interrupted | Work was stopped or the worker was interrupted; inspect saved outcomes before further action. |

**Shared runner and identifiers**

| Identifier | Identifies |
| --- | --- |
| RCA Request ID | One RCA question/request and its saved history. |
| Model invocation ID | One LLM call, not a collector execution. |
| Collector Call ID | The RCA audit event for a collector call. |
| Task Run ID | One task attempt, whether a collector, remediation or rollback task. |
| Remediation Execution ID | One owner submission grouping selected steps and their task attempts; a verification retry or rollback is a separate execution. |
| Revision / approval IDs and plan hash | The exact reviewed plan and approval used for that execution. |
| E label | A request-scoped evidence alias, not an execution or task ID. |

Both built-in and custom tasks converge on `lhrunner.run_artifact()`, which performs subprocess execution for supported Python, Bash, PowerShell and Windows CMD artifacts. The task kind describes its purpose; built-in or custom identifies the registration and wrapper path. A collector is a task kind, so built-in and custom collectors already use these paths and already have Run IDs.

```text
Built-in task
  -> builtin_task_registry.run_task()
  -> lhrunner.run_builtin_task()
  -> lhrunner.run_artifact()
  -> subprocess

Custom task
  -> task_runner.run_version()
  -> lhrunner.run_artifact()
  -> subprocess
```

#### What the wrappers and coordinator do

| Layer | Responsibility |
| --- | --- |
| Built-in task wrapper | Checks registration, installed version/schema, enabled status, task approval and execution policy; creates and updates the built-in task-run audit record. |
| Custom task wrapper | Validates arguments and starts/finishes the custom task-run audit record. Applicable permission and pinned-version checks are performed by the caller and remediation coordinator. |
| Shared lhrunner | Selects the supported interpreter, supplies arguments, applies the timeout and captures exit code, stdout and stderr. It does not decide whether a remediation plan should execute. |
| Remediation coordinator | Validates the approved plan revision and current task contracts, sequences dependency-ready steps, manages change receipts, evaluates verification and records plan-level execution activity. |

The coordinator delegates to the existing wrappers. It adds coordination around the shared executor; it does not create another subprocess executor. Run ID is audit metadata handled by the wrapper/coordinator layers. `run_artifact()` receives the artifact, arguments and timeout; it does not require a Run ID to launch the process.

#### When the caller learns the Run ID

Previously, and still for RCA Chat when no `run_id` is supplied, the wrapper generates a Run ID and saves its task-run record before invoking lhrunner. The caller receives that ID only when the wrapper returns its result. The earlier audit record already existed: an interruption before return could leave the caller without the ID needed to link its own activity to that underlying record.

```text
Existing RCA Chat flow
  Caller invokes wrapper
  -> wrapper creates and saves T1
  -> wrapper invokes lhrunner
  -> task result and audit update
  -> wrapper returns T1 to caller

Remediation flow with a reserved ID
  Coordinator reserves and saves T1 in execution activity
  -> coordinator calls wrapper with run_id=T1
  -> wrapper uses T1 for its task-run record
  -> wrapper invokes the same lhrunner
  -> returned result contains the same T1
```

The optional argument moves ID visibility earlier for the coordinator. It does not move the old wrapper's ID generation from after execution to before execution: generation and saving were already before task invocation. Other callers can omit `run_id` and keep the existing automatic-generation behaviour.

Illustrative call patterns follow. The ellipses stand for existing arguments and coordinator steps; these are not commands to copy and execute.

```text
# RCA Chat: wrapper creates its ID
result = registry.run_task(...)
run_id = result["run_id"]

# Remediation: ID is saved before entering the wrapper
reserved_id = ...  # saved in execution activity first
result = registry.run_task(..., run_id=reserved_id)
# result["run_id"] is reserved_id if the call returns
```

The custom remediation path similarly passes `run_id=reserved_id` into task_runner.run_version(). The identifier is generated by server code, not invented by the LLM. A returned Task Run ID is unchanged by this option.

#### Two audit records still represent one task attempt

| Record | What it records |
| --- | --- |
| Remediation execution action | Which execution and step requested the action, its reserved Run ID, pinned task contract, arguments, verification condition where applicable and saved outcome. |
| Underlying task-run record | The task attempt and task-level audit outcome. Built-in tasks use builtin_task_runs; custom tasks use task_runs. |

The action's `run_id` links to the underlying task-run record. The current implementation also uses that reserved value as the execution action row's id. The two rows live in different audit tables and refer to the same task attempt; recording both does not execute the task twice or create a second Task Run ID. The grouping Remediation Execution ID is a separate value.

#### What a reserved ID can and cannot prove

| Interruption point | What can be established |
| --- | --- |
| After reservation, before the wrapper starts | The coordinator recorded an intended attempt. The underlying task-run record might not exist. |
| After the wrapper creates a run record | The wrapper entered the attempt. This does not establish that a subprocess launched. |
| After subprocess launch, before a result is saved | The task may have changed the target, but its outcome can be uncertain. Do not replay it simply to obtain a result. |
| After a completion result is saved | Inspect the task outcome and reviewed verification results. A successful task exit does not by itself establish application recovery. |

RUNNING is recorded before subprocess execution, both in coordinator activity and at the wrapper audit boundary. It is not independent confirmation that the operating-system process started. A claim, saved ID, start timestamp or missing result must be interpreted with the task record and target evidence. Unknown mutation outcomes remain blocked rather than being automatically rerun.

#### RCA and remediation collector IDs

RCA Chat continues to invoke built-in and custom collector wrappers without supplying `run_id`. The wrapper generates it and returns it in the result. RCA then links its collector Call ID to that returned Task Run ID. The Call ID identifies the RCA audit event; it is not the Task Run ID.

Remediation passes a reserved Run ID for change tasks, rollback tasks and verification collectors. Its verification collectors produce execution-action and task-run records; they do not automatically create another RCA Request ID or RCA collector Call ID. A later verification retry has a new Execution ID and new collector Run IDs, while using the original successful change receipt.

```text
RCA Request R1
  -> Collector Call C1 -> collector Task Run T1

Remediation Execution X1
  -> change Task Run T2
  -> verification collector Task Run T3

Verification retry Execution X2
  -> new verification collector Task Run T4
  -> uses the successful receipt from T2; does not repeat T2

Explicit rollback Execution X3
  -> rollback Task Run T5
```

These labels illustrate the relationships, not actual IDs to submit. Copy the real values from RCA History and Remediation Execution History. General task kinds share the runner boundary, but the remediation coordinator still requires an appropriate registered task kind for each change, rollback or verification action.

Stage E's direct background coordinator is in the API process. Database claims and receipts retain audit state; they do not provide Temporal-style automatic worker resumption. Temporal remains the separate train/detect orchestrator through Stage C. No Stage E Temporal worker, task queue or Temporal workflow is used.

For a beginner walkthrough, role examples and receipt-based inputs, see chapter
17 of the [How to RCA and Investigation guide](Howto_Guides/How_to_Do_RCA_and_Investigation_With_LogHawk.docx).

### AI-assisted RCA and collector tool calling

Open **AI Investigation → RCA Chat** in the Web UI, or use the AI/LLM Terminal
in signed-in Hawk Console.

When you open RCA Chat directly, choose an investigation from the dropdown above
**New Chat** before sending the first message. That chat stays linked to the
selected investigation. Click **New Chat** to start a separate chat and choose
another investigation. Opening RCA Chat from an investigation uses that
investigation automatically.

Example investigation prompt:

> Investigate the linked incidents using the attached evidence. Identify the affected services and incident time range. Discover eligible collectors and gather additional evidence where useful. Search indexed runbooks for relevant guidance. Continue until you have enough evidence or reach a limit. Separate observations, hypotheses, contradictions, missing evidence, conclusions, and next steps. Distinguish historical incident evidence from current infrastructure observations.

Example:

```text
Use the Prometheus collector to query Kubernetes metrics.
```

The API discovers approved, enabled collectors with an eligible execution
policy and argument schema. The LLM requests a collector and exact version;
the server validates the request and executes it through deterministic code.

#### Built-in and custom collectors

| Built-in collector | Purpose |
|---|---|
| `prometheus-query` | Read-only instant PromQL query |
| `prometheus-query-range` | Historical PromQL query for an explicit incident interval |
| `prometheus-discover` | Disabled; source and historical metadata retained for compatibility |
| `kubernetes-pods` | Pod names and status within a namespace |
| `kubernetes-deployment-config` | Current deployment identity, images, replica counts and explicitly requested environment variables |
| `jira-issue-search` | Read-only Jira issue search using JQL |

`kubernetes-deployment-config` reads one deployment using the existing Kubernetes
credentials (`LH_TOOLS_KUBERNETES_KUBECONFIG`, in-cluster configuration, or the
default kubeconfig). Its identity needs `get` permission on deployments in the
requested namespace. It makes no cluster changes and defaults to AI-assisted
execution confirmation. No additional dependency or environment variable is required.

Supply `namespace`, `deployment`, and `environment_names` (at most 20 explicit
names; an empty list requests deployment metadata only). For the sustained demo:

```json
{"namespace":"loghawk-demo","deployment":"payment-service","environment_names":["DEMO_PERSISTENT_FAULT_MODE","DEMO_PERSISTENT_FAULT_UNTIL_UTC","DEMO_PERSISTENT_FAULT_SCENARIO"]}
```

The output records UTC collection time, deployment UID/resource version/generation,
replica counts, regular-container images, and requested literal environment values.
Secret/ConfigMap references are reported without fetching their contents. A name
absent from explicit `env` entries may still be supplied through `envFrom` or image
defaults. Values describe the deployment template, not verified process state.
Output includes at most 20 regular containers, 20 `envFrom` references per container,
and 4,096 characters per literal value, with explicit omission counts. The Kubernetes
API request timeout is 20 seconds. Saved results follow the request's existing
redaction and audit settings; literal values can contain sensitive information.
Current configuration does not establish historical configuration or recovery,
and replica counts do not establish successful application requests.

Built-in collectors appear in **Built-in Collectors**, separately from
user-created Collector Tasks. Initial approval, enablement and execution policy
come from the packaged manifest; existing saved policy choices are preserved.
When built-in tasks are listed or resolved, registration synchronizes the installed
manifest's version, argument schema, display name and description with existing
entries of the same task kind and artifact type. Saved approval, enablement and
execution policy are preserved, including disabled settings. Unchanged entries
are not rewritten. A task-kind or artifact-type mismatch remains blocked rather
than being automatically converted. This prevents an older registered version
from hiding an updated built-in collector from AI discovery. Restart the API after
installing updated built-in definitions; synchronization occurs on the next
built-in task listing or lookup and does not run a collector.
An Administrator or Power User can manage these settings. AI discovery requires
an approved, enabled collector with an AI-eligible execution policy.

For custom collectors, save an argument schema and approve and enable the
latest saved version. If the latest version is ineligible, AI discovery does
not fall back to an older approved version.

![Web UI built-in collector management](loghawk_webui_builtin_collector_screen1.jpg)

#### Build Prometheus queries from discovered metrics

The Investigation model chooses PromQL. Its guidance and the collector
descriptions distinguish metadata, scrape health, pod readiness/restarts and
application errors/latency. `rate()` and `increase()` require counters
or confirmed counter components. `kube_pod_info` is metadata; applying
`rate()` to it does not measure application errors.

`prometheus-discover` is disabled. Use exact metric names, types and labels
from an applicable skill metric contract or saved evidence. If a query collector
contract is not already supplied, use `list_collectors` for `prometheus-query`
or `prometheus-query-range` to obtain its eligible ID, version and argument
schema. This discovers executable collector contracts, not metric names.
The AI writes PromQL and requests execution; the server validates and executes.

The bundled Kind-demo skill declares `demo_requests_total`,
`demo_request_duration_seconds_bucket`, `demo_request_duration_seconds_count`
and `demo_request_duration_seconds_sum`. These names are specific to that
instrumentation profile, not universal customer application metrics. Skill
selection and automatic contract delivery are available through the Investigation skill selector;
creating a bundled skill alone does not activate it in a chat. Without an
applicable metric contract or saved metric evidence, report the specific missing
information rather than invent names or fall back to disabled discovery.

A metric's labels or contract do not prove recent request failures. Query actual
values over matching windows and compare traffic with failures. Counter changes
use `rate`/`increase`; historical questions require historical query bounds.
Empty results and failed queries preserve uncertainty, not zero errors or recovery.

**When is a current check required?** The model classifies the user's intent.
Asking whether a failure is still happening, whether recovery occurred or what
current impact is requires a check. A historical-only question normally does
not; attaching old incidents does not automatically request a current check.
The user need not use the literal words "current check". Under temporary
historical-evidence priority, requested current collection is secondary, but an
unfinished required check still preserves UNKNOWN impact and can make the final
investigation PARTIAL. Disabling discovery alone does not cause PARTIAL.

These changes guide the model; they are not a complete PromQL semantic
validator. An empty result can reflect labels or retention and does not prove
zero errors. After a connection/authentication failure, the model is instructed
to report the access gap instead of trying alternate queries against the same
unavailable endpoint.

The demo metrics runbook is
`simulate_prod/kind_incident_demo/rag_documents/04_Metrics_and_Evidence_Interpretation.txt`.
When updating an existing deployment, re-index its existing source in RAG
Operations so the indexed guidance matches the file. Custom Prometheus
collectors also need equivalent task-description guidance; changing the
built-in manifest does not alter custom task metadata.

Prompt files are cached until the API restarts. Restart after deployment
and start a new RCA request to capture the updated investigation guidance;
saved requests retain their original prompt snapshots.

#### Review Input Args

The checkbox defaults to checked. In Web UI it appears at the top of RCA
Chat; in Hawk Console it appears in the Editor area.

| Setting | Auto-Approved collector | AI-Assisted collector |
|---|---|---|
| Checked | Review/edit arguments, then Confirm & Execute or Cancel | Review/edit arguments, then Confirm & Execute or Cancel |
| Unchecked | Executes automatically; arguments appear with the result | Still requires execution confirmation; arguments are read-only |

This reviews **input arguments only**. It does not approve collector code
or change the saved version's approval or enabled status.

The API validates edited arguments against the saved schema. Invalid
arguments leave the confirmation available for correction. Unchanged
masked values retain their original server-side values.

##### Web UI RCA with argument review

![Web UI RCA argument review — screen 1](loghawk_webui_RCA_screen1.jpg)
![Web UI RCA argument review — screen 2](loghawk_webui_RCA_screen2.jpg)

##### Web UI RCA with automatic execution

Automatic execution requires an approved, enabled collector with
Auto-Approved policy and Review Input Args unchecked.

![Web UI automatic RCA — screen 1](loghawk_webui_RCA_auto_screen1.jpg)
![Web UI automatic RCA — screen 4](loghawk_webui_RCA_auto_screen4.jpg)

#### Execution status and evidence

Use the server-reported execution status, collector version, and run ID to
determine what ran. An AI statement such as “proceeding with execution” is
not evidence that execution occurred.

- Web UI: expand **Input arguments** and **Collector evidence**.
- Hawk Console: select **Show RCA Output** to view the result in the Editor
  pane, with Copy, Download, and Close controls.
- Earlier Web chat messages retain their original execution status.

**Redacted** means sensitive values such as credentials and tokens are
masked. **Compacted** means repeated or unnecessary representation is reduced.
**Truncated** means some content has been omitted.

LogHawk retains returned, redacted collector evidence separately from the
smaller model input. Prometheus compaction factors out repeated labels and
reports included and omitted series. Model evidence remains valid JSON.
Source collectors and scripts may themselves limit output.

For example, `kube_pod_info` provides metadata. A value of `1` does not prove
that a pod is healthy or ready.

AI tool audit records identify `origin=AI`, the originating login in
`origin_userid`, and `origin_software=web` or `console`. Explanation attempts
are recorded separately from collector execution outcomes.

#### Audit records, execution records, and saved evidence

All server records below use the database configured by `LH_SERVER_DATABASE_URL`.

| Record | Stored information |
|---|---|
| `llm_tool_requests` | AI request owner, originating software, request status, and confirmation/explanation state |
| `llm_tool_calls` | AI discovery and execution events, collector/version, redacted arguments, evidence, status, timestamps, and execution run ID. Also records explanation attempts. |
| `collector_runs` | Built-in collector execution metadata: user ID, collector/version, argument names, status, timestamps, short result summary, and error type. Does not store full collector evidence. |
| `task_runs` | Custom Task/Collector execution metadata, user ID, artifact version reference, status, exit code, stdout, stderr, timestamps, and error type |

##### Saved collector evidence

For **Web UI RCA Chat** and **signed-in Hawk Console AI collector calls**, LogHawk saves the full returned, redacted collector evidence in `llm_tool_calls.result_text` **before model compaction**.

The LLM receives a smaller, compacted representation. This does not replace the saved evidence.

“Full returned” means the output received from the collector or runner:

- Source collectors may limit returned records.
- Custom script stdout and stderr are each capped at 100,000 characters, followed by a truncation marker when applicable.
- Sensitive values are masked in the AI evidence record.
- The separate `task_runs` stdout/stderr fields are stored directly from the runner and do **not** receive the AI evidence redaction step.

##### Which execution paths create these records

| Execution path | Records |
|---|---|
| AI invokes a built-in collector | AI audit records plus `collector_runs` |
| AI invokes a custom Collector Task | AI audit records plus `task_runs` |
| Human invokes `/collect` through the API | `collector_runs` for built-ins; `task_runs` for custom collectors. No AI evidence record. |
| Human invokes `/task` through the API | `task_runs`. No AI evidence record. |
| Local `/taskrun` or `/collectrun` | Output appears in the Console. These paths do not create the server execution/audit records above. Command history is separate. |

##### Inspecting results

In Web UI, expand **Collector evidence**. In Hawk Console, select **Show RCA Output**.

Use the AI **request ID** to find its audit events. Where an execution run ID is recorded, it links to the corresponding `collector_runs` or `task_runs` record. A rejected request may have no execution run ID.

**Retry AI Explanation** reads saved evidence and records another explanation attempt. It does not rerun the collector.

##### Application log files

API and worker console/file logs contain diagnostic messages and exceptions. They are separate from database audit and execution records and should not be treated as the complete evidence archive.

#### Tool-calling settings and timeouts

Configure these values in `.env` on the API server:

| Variable | Purpose | Code default |
|---|---|---|
| `LH_LLM_TOOL_CALLING_ENABLED` | Enable collector tool calling in Web RCA and signed-in Console chat | `false` |
| `LH_RCA_DEFAULT_MODE` | Default mode for new Web UI RCA chats; valid values are `quality`, `balanced`, or `performance` | `balanced` |
| `LH_LLM_TOOL_MODEL` | Default tool-capable model and fallback when no model list is configured | `qwen3:4b-instruct` |
| `LH_LLM_TOOL_MODEL_LIST` | Optional comma-separated Investigation model choices; RCA Chat defaults to the first listed model | Empty (uses `LH_LLM_TOOL_MODEL`) |
| `LH_LLM_TOOL_CONTEXT_LENGTH` | Combined input and reserved output token capacity per Investigation model call; subtract `LH_LLM_TOOL_MAX_TOKENS` for the maximum input budget | `8192` |
| `LH_LLM_TOOL_MAX_TOKENS` | Maximum answer tokens per Investigation model call; this space is reserved from its context before input preparation | `2048` |
| `LH_LLM_TOOL_MAX_MODEL_TURNS` | Count limit for investigation model turns, including narration corrections; not a timeout | `15` |
| `LH_LLM_TOOL_MAX_EVIDENCE_REFERENCES_PER_CLAIM` | Maximum distinct saved-evidence references allowed for each assessment claim | `20` |
| `LH_LLM_TOOL_MAX_DISCOVERY_CALLS` | Maximum discovery calls per request, including pagination and rejected discovery arguments | `5` |
| `LH_LLM_TOOL_MAX_EXECUTION_REQUESTS` | Maximum validated, non-duplicate execution requests; failed or cancelled accepted requests count once, and confirmation does not count again | `5` |
| `LH_LLM_TOOL_MAX_RAG_SEARCHES` | Maximum RAG searches per request; administrator ceiling for investigation modes | `5` |
| `LH_LLM_TOOL_MAX_RAW_CORRELATION_CALLS` | Maximum raw-log correlation model calls per request; administrator ceiling for investigation modes | `4` |
| `LH_LLM_RAWLOG_CORRELATION_MODEL` | Default raw-log correlation model when its list is empty; falls back to the reasoning model when unset | `LH_LLM_REASONING_MODEL` |
| `LH_LLM_RAWLOG_CORRELATION_MODEL_LIST` | Optional comma-separated correlation model choices; defaults to the first listed model | Empty (uses `LH_LLM_RAWLOG_CORRELATION_MODEL`) |
| `LH_LLM_RAWLOG_CORRELATION_CONTEXT_LENGTH` | Combined input and reserved output token capacity per raw-log correlation model call; subtract `LH_LLM_RAWLOG_CORRELATION_MAX_TOKENS` for the maximum input budget | `LH_LLM_REASONING_CONTEXT_LENGTH` |
| `LH_LLM_RAWLOG_CORRELATION_MAX_TOKENS` | Maximum answer tokens per raw-log correlation model call; this space is reserved from its context before input preparation | `LH_LLM_REASONING_MAX_TOKENS` |
| `LH_LLM_RAWLOG_CORRELATION_TIMEOUT_SECONDS` | Shared active-time budget across raw-log preparation and model calls; also bounded by the investigation deadline and per-call cap | `600` |
| `LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS` | Maximum time for one investigation model call; the effective cap can be shorter if less overall time remains | `180` |
| `LH_LLM_TOOL_TIMEOUT_SECONDS` | Overall active investigation processing budget across model and tool work; excludes human confirmation wait | `300` |
| `LH_LLM_TOOL_FINALIZATION_RESERVE_SECONDS` | Requested time reserved for the structured final assessment; effective reserve is capped at 25% of the overall budget | `300` |
| `LH_LLM_REASONING_MODEL` | Default Reasoning model; falls back to `LH_LLM_TOOL_MODEL` when unset and the list is empty | `LH_LLM_TOOL_MODEL` |
| `LH_LLM_REASONING_MODEL_LIST` | Optional comma-separated Reasoning model choices; RCA Chat defaults to the first listed model | Empty (uses `LH_LLM_REASONING_MODEL`) |
| `LH_LLM_REASONING_CONTEXT_LENGTH` | Combined input and reserved output token capacity per final assessment or explanation call; subtract `LH_LLM_REASONING_MAX_TOKENS` for the maximum input budget | `LH_LLM_TOOL_CONTEXT_LENGTH` |
| `LH_LLM_REASONING_MAX_TOKENS` | Maximum answer tokens per final assessment or explanation call; this space is reserved from its context before input preparation | `LH_LLM_TOOL_MAX_TOKENS` |
| `LH_LLM_REASONING_TIMEOUT_SECONDS` | Separate budget for the final assessment or explanation attempt and each retry; retries use saved evidence | `300` |
| `LH_LLM_REASONING_REVIEW_TIMEOUT_SECONDS` | Independent budget for one explicitly requested conclusion/evidence review; no collection | `300` |
| `LH_LLM_TOOL_MAX_RESULT_CHARS` | Starting character ceiling per model tool result; prompt preparation may lower the effective limit | `6000` |

Example slow local Ollama overrides (these are not the code defaults):

```ini
LH_LLM_TOOL_CALLING_ENABLED=true
LH_RCA_DEFAULT_MODE=balanced
LH_LLM_TOOL_MODEL=qwen3:4b-instruct
LH_LLM_TOOL_MODEL_LIST=qwen3:4b-instruct,bonsai-2:9b
LH_LLM_TOOL_CONTEXT_LENGTH=10240
LH_LLM_TOOL_MAX_TOKENS=2048
LH_LLM_TOOL_MAX_MODEL_TURNS=15
LH_LLM_TOOL_MAX_EVIDENCE_REFERENCES_PER_CLAIM=20
LH_LLM_TOOL_MAX_DISCOVERY_CALLS=10
LH_LLM_TOOL_MAX_EXECUTION_REQUESTS=10
LH_LLM_TOOL_MAX_RAG_SEARCHES=5
LH_LLM_TOOL_MAX_RAW_CORRELATION_CALLS=4
LH_LLM_RAWLOG_CORRELATION_MODEL_LIST=llama3.2:3b,qwen3:4b-instruct,bonsai-2:9b
LH_LLM_RAWLOG_CORRELATION_MODEL=llama3.2:3b
LH_LLM_RAWLOG_CORRELATION_CONTEXT_LENGTH=16384
LH_LLM_RAWLOG_CORRELATION_MAX_TOKENS=4096
LH_LLM_RAWLOG_CORRELATION_TIMEOUT_SECONDS=1800
LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS=600
LH_LLM_TOOL_TIMEOUT_SECONDS=3000
LH_LLM_TOOL_FINALIZATION_RESERVE_SECONDS=300
LH_LLM_REASONING_MODEL=qwen3:4b-instruct
LH_LLM_REASONING_MODEL_LIST=qwen3:4b-instruct,bonsai-2:9b
LH_LLM_REASONING_CONTEXT_LENGTH=10240
LH_LLM_REASONING_MAX_TOKENS=2048
LH_LLM_REASONING_TIMEOUT_SECONDS=3000
LH_LLM_REASONING_REVIEW_TIMEOUT_SECONDS=300
LH_LLM_TOOL_MAX_RESULT_CHARS=6000
```

The tool model uses `LH_LLM_PROVIDER`, `LH_LLM_BASE_URL`, and the associated
provider credentials. Task drafting can separately use
`LH_LLM_CODEASSIST_MODEL`; leaving that blank uses `LH_LLM_MODEL`.

The Investigation model coordinates collector discovery, collector execution
requests and RAG searches. The Raw-log correlation model analyzes timestamp-filtered
saved raw events without execution tools, using its own context and output-token
settings. All three model roles use the configured LLM provider and credentials.
A successful finish is then reviewed by the selected
Reasoning model, which creates the final evidence-validated assessment without
execution tools. The reasoning call has its own context length, output-token
reservation and timeout; it is additional to the investigation budget and is
not reduced by the per-call investigation timeout. Retries use saved evidence
and the request's saved Reasoning model selection.

Restart the API server after changing its settings. Restart Hawk Console
after updating its local configuration; its HTTP timeout accounts for both
processing and explanation budgets.

#### Retry AI Explanation

Collector execution may succeed even when the subsequent AI explanation
times out. The saved execution result remains available.

When explanation generation fails:

1. Inspect the server-reported execution status and saved evidence.
2. Select **Retry AI Explanation** in the Web response or Console RCA Output.
3. LogHawk uses the saved question and evidence to generate another explanation.

This retry never rediscovers or reruns collectors. The API checks request
ownership and prevents concurrent active explanation attempts. Each attempt
has its own explanation timeout and audit record.

Retry support applies to requests created with explanation context saved
by this implementation. Older truncated evidence cannot be reconstructed.

Model transport retries are disabled for this tool flow. A bounded
correction is allowed when the model narrates instead of issuing a required
tool call; this is not an automatic retry of collector execution.

### Hawk Console

Hawk Console is LogHawk’s four-pane terminal interface for Windows, Linux, and macOS.

Hawk Console provides operational intelligence, expert guidance, and
assistance with RCA. Local mode can work independently of the LogHawk API;
signed-in mode requires a reachable API server.

Hawk Console has two modes:

- **Signed-in mode:** `hawk` opens the sign-in screen. The initial Administrator account is available with user ID `admin` and password `admin`. Change the initial password in Web UI **Account Settings** after signing in. Chat, RAG, task operations, and their histories use authenticated LogHawk API calls.
- **Local mode:** `hawk --local` starts Hawk Console without signing in and uses its local SQLite database and LanceDB.

#### First-time Hawk Console setup

Python 3.12 or newer is required. From the repository root, run the setup script for your operating system:

**Windows**

```powershell
.\firsttime_setup_hawkconsole.bat
.\venv_hawkconsole\Scripts\Activate.ps1
```

**Linux/macOS**

```sh
bash firsttime_setup_hawkconsole.sh
conda activate venv_hawkconsole
```

These scripts create a separate `venv_hawkconsole` environment and install Hawk Console’s dependencies. They do not start RustFS or Temporal.

Linux/macOS setup uses Conda. If Conda is not initialized in your shell,
follow the activation commands printed by the setup script.
The setup also invokes setup_tools to prepare the separate `venv_tools`
environment used for Python script execution.

With the Hawk Console environment active, start it from the repository root:

```sh
hawk
```

For local mode, start Hawk Console without signing in:

```sh
hawk --local
```

![Hawk Console sign-in screen](loghawk_console_screen1.jpg)
![Signed-in Hawk Console four-pane layout](loghawk_console_screen2.jpg)

The layout has an **AI/LLM Terminal** at the upper left, two **Command Terminals** below it, and the **Editor pane** on the right spanning the height of all three terminals.

- **AI/LLM Terminal:** Chat with the configured LiteLLM provider. Use `/rag <question>` to search indexed LanceDB content. Use `/command <request>` to ask the LLM to propose shell commands, including commands based on recent discussion.

AI/LLM Terminal examples:

```text
You: help me to troubleshoot kubernetes. i need to get last 3 hours metrics from Prometheus
/command generate commands based on above discussion
/command generate the kubectl commands we discussed
/rag What do my uploaded documents say about kubectl?
/rag tell about CH.pdf
/rag ignore previous chat. tell about CH.pdf
/rag don't use above conversation. tell about CH.pdf
/rag compare CH.pdf and "Science and Sports (Ch 5 to 8).pdf"
```

- **Command Terminals 1 and 2:** Enter and run shell commands in either terminal. Use `/ragupload <path>` to index a local file or folder, and `/ragscrape <url>` to index a website. Command output is also shown in the Editor pane. Both terminals support the task commands below.

Command Terminal examples:

```text
/ragupload /mnt/c/Users/ACER/Downloads/CH.pdf
/ragupload "/mnt/c/Users/ACER/Downloads/Science and Sports (Ch 5 to 8).pdf"
/ragscrape https://economictimes.indiatimes.com/
```
- **Editor pane:** Create and edit Tasks, manage descriptions, policies,
  argument schemas and saved versions, review proposed commands, and display
  command output or RCA evidence.

In signed-in mode, collector-enabled chat uses the shared API RCA flow.
**New Chat** clears the active conversation context without deleting saved
history. Previous saved conversations are not automatically loaded into a
new chat. **Show RCA Output** opens the latest server-reported RCA result.

Command history supports Up/Down navigation and editing. Signed-in history
is synchronized with the server; local mode uses the Console database.

The proposed-command Editor includes Task name, artifact type, category,
and Quick Save controls. Quick Save creates a saved version and applies
the relevant validation; it does not execute the command.

#### Hawk Console RCA with argument review

![Hawk Console RCA argument review — screen 1](loghawk_console_RCA_screen1.jpg)
![Hawk Console RCA argument review — screen 2](loghawk_console_RCA_screen2.jpg)

#### Hawk Console RCA with automatic execution

Automatic execution requires an approved, enabled collector with
Auto-Approved policy and Review Input Args unchecked.

![Hawk Console automatic RCA — screen 1](loghawk_console_RCA_auto_screen1.jpg)
![Hawk Console automatic RCA — screen 2](loghawk_console_RCA_auto_screen2.jpg)

For an LLM-proposed command, type `YES` or `yes` to run it in Command Terminal 1. Type `E` or `e` to edit it in the Editor pane; after confirming the edits, the command is shown again for confirmation. Type `N` or anything else to cancel.

#### Hawk Console commands and help

Enter `/help` in the **AI/LLM Terminal**, **Command Terminal 1**, or
**Command Terminal 2**. The Editor pane displays command names, parameters,
supported terminals, descriptions, and RAG duplicate-handling guidance.
Use Close to dismiss the help pane.

| Command | Terminal | Purpose |
|---|---|---|
| `/help` | All three terminals | Open the command reference in the Editor pane |
| `/rag <question>` | AI/LLM | Query indexed documents |
| `/command <request>` | AI/LLM | Propose commands for review, editing, and confirmation |
| `/tasknew` | Command 1 or 2 | Create an AI-assisted Task; select kind and artifact type |
| `/tasklist` | Command 1 or 2 | List Tasks, categories, types, policies, and user IDs |
| `/taskedit <name>` | Command 1 or 2 | Load a Task into the Editor |
| `/taskview <name>` | Command 1 or 2 | Alias for `/taskedit` |
| `/taskdelete <name>` | Command 1 or 2 | Delete a Task after confirmation |
| `/task <name> [JSON arguments]` | Command 1 or 2, signed in | Execute through the API |
| `/taskrun <name> [JSON arguments]` | Command 1 or 2 | Confirm and execute locally |
| `/collectlist` | Command 1 or 2, signed in | List built-in and custom collectors |
| `/collectview <name>` | Command 1 or 2 | Open a saved Collector in the Editor; built-in details require sign-in |
| `/collect <name> [JSON arguments]` | Command 1 or 2, signed in | Execute a collector through the API |
| `/collectrun <name> [JSON arguments]` | Command 1 or 2 | Confirm and execute a collector locally |
| `/collectenable <name>` / `/collectdisable <name>` | Command 1 or 2, signed in | Change collector enablement, subject to permissions |
| `/collectpolicy <name> <policy>` | Command 1 or 2, signed in | Administrator/Power User: change a built-in collector's policy |
| `/ragupload <path>` | Command 1 or 2 | Index a supported file or folder |
| `/ragscrape <url>` | Command 1 or 2 | Crawl and index a website |

Create a custom Collector through `/tasknew` by selecting the Collector kind.
Use `/taskedit` to edit its metadata, code, schema, and policy.

Examples:

```text
/help
/collect prometheus-query {"query":"up"}
/collectrun prometheus-query {"query":"up"}
/collectrun kubernetes-pods {"namespace":"monitoring","limit":20}
/task "My Task" {}
/taskrun "My Task" {}
```

API commands execute on the API host. Local `/taskrun` and `/collectrun`
execute on the machine running Hawk Console, after Y/N confirmation.
Python scripts use `venv_tools`; other types require the corresponding
shell on the execution host. Windows CMD requires Windows.

Quote names and file paths containing spaces. For local development,
approval and enablement are not required. n8n JSON is imported into
customer-managed n8n rather than executed by lhrunner.

#### Tools environment and storage

`setup_tools.bat` and `setup_tools.sh` install `requirements_tools.txt` into
`venv_tools`. Connector settings belong in `.env_tools`, including Prometheus,
Kubernetes kubeconfig, and Jira connection settings. Configure them on the
machine where execution occurs.

| Mode | Database setting | LanceDB settings |
|---|---|---|
| Signed-in Web UI / Hawk Console | `LH_SERVER_DATABASE_URL` | `LH_SERVER_LANCEDB_FILE_PATH`, `LH_SERVER_LANCEDB_TABLE_NAME` |
| `hawk --local` | `LH_CONSOLE_DATABASE_URL` | `LH_CONSOLE_LANCEDB_FILE_PATH`, `LH_CONSOLE_LANCEDB_TABLE_NAME` |

Local and server Tasks, histories, and RAG indexes are separate. Signed-in
Console operations use authenticated API calls; local mode uses local storage.

### LLM Provider References

-   LiteLLM: https://docs.litellm.ai/
-   Ollama: https://docs.ollama.com/
-   Amazon Bedrock Runtime: https://docs.aws.amazon.com/bedrock/latest/userguide/apis.html

### Workflow References

-   Temporal: https://temporal.io/
-   n8n: https://n8n.io/

### Data Processing References

-   Apache Spark: https://spark.apache.org/
-   scikit-learn: https://scikit-learn.org/
-   RustFS: https://www.rustfs.com/
-   LanceDB: https://lancedb.com/
-   DuckDB: https://duckdb.org/

---

Copyright
-------------------

Copyright (c) Dilshad Mustafa 2026. All Rights Reserved.

License
-------------

LogHawk is source-available software licensed under the **PolyForm Perimeter License 1.0.1**.

You may use, modify, and distribute LogHawk subject to the terms of the license, including its restriction on providing products or services that compete with LogHawk.

Please read the [`LICENSE`](LICENSE) file for the complete license terms.

Third-party components remain subject to their respective licenses. See [`NOTICE`](NOTICE) for additional copyright and attribution information.

Contributions are subject to the project's contribution terms. See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CLA.md`](CLA.md) for details.

About The Author
--------------------

Dilshad Mustafa is the creator and programmer of LogHawk AIOps suite of tools and Scabi framework and Cluster. He is a Senior Software Architect with 22+ years of experience in Software and Information Technology industry. He is experienced in DevOps, Cybersecurity, SRE, SecOps and Software Architecture, Development and Maintenance & Support. He has broad experience across various industry domains, Digital Rights DRM, Banking & Finance, Energy & Utilities, Retail, Pharma, Healthcare.

He completed his B.E. in Computer Science & Engineering from Annamalai University, India and completed his M.Sc. in Communication & Network Systems from Nanyang Technological University, Singapore and PG Program in Cybersecurity from Indian Institute of Technology, IIT Kanpur.

### Model tool-call batch auditing and correction

Every nonempty tool-call batch returned to the RCA loop is audited before batch validation. RCA Chat's live timeline and RCA History show **Model tool-call batch**. History's **Evidence & Inputs** records requested names, provider tool-call IDs and arguments, the offered tool names and validation acceptance/rejection details. Arguments obey **Redact sensitive values in collector evidence**. Audit capture is limited to 100 calls, 32,000 characters per call and 128,000 captured call characters per batch; truncation and omitted-call counts are explicit. These diagnostic limits do not authorize oversized tool arguments. `COMPLETED` means accepted for processing, not execution success; individual tool events establish outcomes. `REJECTED` means no tool in that batch executed. Batch audits do not count as collector executions or evidence citations. Earlier runs cannot recover details that were not saved.

An unavailable tool rejects the entire batch. When valid provider tool-call IDs and existing working-time/model-turn budgets permit, LogHawk supplies structured feedback with unavailable and offered names and allows **one correction per RCA request**. The correction consumes an ordinary model turn, does not reset no-progress tracking and does not bypass schemas, permissions or execution approvals. If correction is unavailable or the corrected batch still fails, saved evidence is retained and investigation finalization reports the blocker. This recovery does not add a model call outside the existing budgets.

### Current-check reconciliation at finalization

When a required current application checkpoint remains `pending`, LogHawk inspects saved collector executions before finalization. It applies the same deterministic application-outcome eligibility, collection-time and query-scope validation as a model-submitted checkpoint. If qualifying runs already exist, it records `attempted` with canonical Call IDs and an audit result attributed to `server_reconciliation`, including its UTC time. Completed and failed qualifying runs are distinguished by the existing collection-status display. Up to 20 qualifying Call IDs are retained in the checkpoint, with any additional qualifying-call count recorded in the reconciliation metadata. No model or collector call is added.

Reconciliation does not classify an unclassified request, override a skipped check, interpret numerical measurements, establish application recovery or remove a timeout/other investigation stop reason. It prevents missing model bookkeeping from describing existing collection as unperformed. The audit details explicitly state that application status was not interpreted. Existing saved assessments are not rewritten by this finalization change.

### Workflow notices are not evidence citations

Explanation input separates the user question and incident/collector evidence from `workflow_metadata`, marked `citable_as_incident_evidence=false`. Stop reasons, checkpoint states and internal field names such as `collection_notice` are process metadata, not evidence references. Explanations should describe relevant workflow limitations without invented citations and cite only supplied E-labels for evidence-backed claims. Pending bookkeeping does not prove that measurements are absent. The workflow guardrail also applies to explanation retry/regeneration without modifying saved evidence snapshots. Citation validation and retention of drafts needing citation review remain in place; prompts guide the model but cannot guarantee correct output.

### Preserving the investigation assessment in explanation input

The reasoning/explanation stage starts with the complete saved investigation assessment, translated to the model-facing evidence labels. It no longer applies a separate 1,536-character cap. The complete prompt, including system instructions, skills, evidence and assessment, is measured against `LH_LLM_REASONING_CONTEXT_LENGTH - LH_LLM_REASONING_MAX_TOKENS` using the existing token estimator and its safety allowance.

If the full prompt exceeds this input budget, LogHawk progressively removes whole next-step items, hypotheses, contradictions, additional observations and additional missing-evidence items, in that order. It preserves the complete conclusion and at least one observation and one missing-evidence item when present, including available citations. Claim text is not reduced to previews. Once that minimum is reached, existing evidence compaction and minimum-coverage checks apply; if the complete prompt still cannot fit, input preparation fails explicitly rather than silently dropping the conclusion. This prioritizes assessment findings but cannot guarantee that every supporting evidence record will fit.

RCA History's **LLM Usage** context-preparation details record `assessment_retention`: original/transmitted characters, whether assessment items were compacted, original/included/omitted item counts by section and references unavailable in the final model evidence view. Compacted input also explicitly reports assessment omissions to the model. References whose evidence is unavailable are flagged rather than presented as visible support. The original saved assessment is unchanged. This policy applies to new explanations and retry/regeneration; it adds no model or collector calls and does not guarantee that the explanation model will interpret the evidence correctly.

### Explanation findings consistency

The reasoning stage receives explicit instructions to preserve supported investigation findings and use supplied evidence for corrections, rather than replace them with a vague conclusion. It distinguishes historical failure propagation, dated current impact and unverified underlying root cause; identifies requests/second versus error proportions; and does not equate pod readiness or cumulative restart counts with application recovery or recent instability. Current-status timestamps must copy the exact supplied observation, including fractional seconds and timezone. The consistency prompt applies to initial explanation, retry and regeneration without rewriting saved evidence snapshots. These instructions guide the model; they do not prove factual correctness or bypass validation.

### Diagnosing current-status validation

In **RCA Request History > AI Explanations**, expand **Current-status validation** beneath the relevant attempt. Diagnostics retain the model's submitted `current_status`, exact validation error, supplied evidence labels, eligible application-observation labels/timestamps, accepted status, normalization warnings and whether UNKNOWN was supplied by the model or applied by the server after validation failed. On-demand conclusion reviews record their diagnostics against the same explanation attempt, with their own invocation ID. Successful validation checks structure, eligible references and observation time; it does not establish that the model interpreted the values correctly.

These are separate `current_status_validation` audit events, not collector executions or incident evidence. Diagnostics obey the request's sensitive-value redaction preference. Submitted status capture is bounded to 12,000 characters and validation errors to 4,000 characters; explicit capture/omission metadata records truncation. At most 100 eligible observations and 200 evidence labels are captured, with omitted counts. Existing unknown fallback and separately validated assessment retention remain intact. Prior attempts whose diagnostic output was discarded cannot recover those details retroactively. No additional model or collector calls are introduced.

### Requested runbook-search completion

When finishing, the Investigation model declares `runbook_search.requested` and a reason interpreting the user's question. This is audited workflow metadata, not incident evidence. It does not require RAG for every investigation, and intent interpretation remains model-dependent. For a declared requested search, LogHawk checks saved knowledge-search execution events rather than treating a counter, skill activation, collector discovery or model assertion as execution. A completed search with zero matches counts as an attempt; failed search executions retain an explicit guidance limitation. Argument rejections and duplicate-search rejections do not establish execution.

If no search executed and useful budgets remain, normal finalization gives at most one focused correction to search and then finish. It requires room for a search turn and a subsequent finalization turn, an available search allowance and remaining working time beyond the existing finalization reserve. It does not add calls outside mode/global budgets, reset no-progress tracking, or interrupt finish-only recovery. Once declared requested, the requirement cannot be downgraded merely to bypass search. If the correction is ignored, capacity is exhausted or forced finalization is needed, the assessment is retained with an explicit unperformed-runbook-search limitation and a partial workflow audit event. No automatic query is generated by the server. Existing requests without a search-requirement declaration are not retroactively classified.

### Prompt-set registry foundation

`PromptSetBuiltin` remains the read-only, file-backed collection under `src/loghawk/prompts/promptsetbuiltin/`. Its content hash identifies the installed built-in revision. Custom prompt sets are stored in the server database with an owner, description, clone-source identity, immutable content revisions and authoring audit events. Migration `0028_prompt_sets` adds `prompt_sets`, `prompt_set_revisions` and `prompt_set_events` on the server role only. Normal API database initialization applies pending migrations; creating these code files does not itself migrate a running database.

Administrator and Power User roles can create a complete copy of a built-in or custom revision. Administrators can manage any custom set; Power Users can manage only their own. All three authenticated roles can list and view sets. `PromptSetBuiltin` cannot be modified or deleted. Custom deletion is soft: it removes the set from future selection while keeping prior revisions and audit records; explicit historical revision reads remain available. Names are unique after Unicode normalization and case folding, and deleted names remain reserved to avoid confusing a new set with historical references.

A saved revision is `READY` when all cataloged prompt slots are present, nonblank and satisfy required markers, including the ordered `[loop]` and `[explanation]` markers. Missing/blank prompts or invalid markers are retained as `DRAFT` revisions with per-file feedback. Unknown paths, non-text content, invalid UTF-8, NUL characters and configured size-limit violations are rejected. Saving creates a new immutable revision; an optimistic base-revision check prevents overwriting another author's save. A newer draft does not remove an earlier ready revision from future runtime eligibility. The authoring workspace exposes these revisions, and RCA Chat can select a Ready revision for a new chat.

```env
# Prompt text UTF-8 bytes; separate from LLM context/output tokens.
LH_PROMPTSET_MAX_PROMPT_BYTES=65536
LH_PROMPTSET_MAX_COLLECTION_BYTES=524288
```

The collection limit is the sum of prompt text sizes, excluding JSON metadata. Errors state the actual byte count and configured limit. Limit values are returned by the registry for later UI size indicators. Packaged built-in prompts remain readable when authoring limits are lowered; cloning or saving custom content enforces the current limits. Existing immutable revisions are not rewritten after configuration changes. Restart the API server after changing these environment values.

### Prompt-set API and permissions

The authenticated `/api/v1/prompt-sets` API provides the authoring backend. The Web UI uses these endpoints for authoring and for selecting Ready revisions in RCA Chat.

| Endpoint | Purpose | Roles |
| --- | --- | --- |
| `GET /catalog` | Prompt catalog, required markers, current authoring byte limits and authoring permissions | Administrator, Power User, User |
| `GET /` | Search/list sets with `q`, `offset`, `limit` | Administrator, Power User, User |
| `GET /{id}` | View a set; optional `revision_id` selects an immutable revision | Administrator, Power User, User |
| `POST /validate` | Validate a complete prompt-content object without saving | Administrator, Power User |
| `POST /` | Create from PromptSetBuiltin or a specified source set/revision | Administrator, Power User |
| `POST /{id}/clone` | Clone the specified set/revision under a new name | Administrator, Power User |
| `POST /{id}/revisions` | Save a new immutable revision with `base_revision_id`, full `prompts` and optional `description` | Administrator: any custom set; Power User: own sets |
| `DELETE /{id}` | Soft-delete a custom set, retaining history | Administrator: any custom set; Power User: own sets |

PromptSetBuiltin uses the ID `promptsetbuiltin`; its content-based revision ID starts with `builtin-`. Custom IDs and revision IDs use the existing 32-character hexadecimal identifier format. Both API role checks and store ownership checks apply. No endpoint permits editing or deleting the built-in set. Revision content is a complete map of catalog paths to prompt text, not a partial patch; missing required slots produce DRAFT feedback. Unknown paths, wrong types and content-limit violations are rejected. Responses use 401 for missing/invalid authentication, 403 for disallowed authoring, 404 for unavailable sets/revisions, 409 for name or stale-revision conflicts, and 422 for input or content-limit errors. Prompt text is stored as authored content; these endpoints do not execute models, collectors or user-authored files.

### Prompt-set authoring workspace

Open **AI Skills & Prompt Sets > List Prompt Sets**. Search by name, description or owner. Cards show ownership, head revision and Ready/Draft status. **View / Edit**, **Clone** and **Delete** appear according to server-reported permissions. Users can view; Administrators can edit/delete any custom set; Power Users can edit/delete their own. PromptSetBuiltin is always read-only and cannot be deleted.

**Create Prompt Set** starts with a complete copy of PromptSetBuiltin or a selected source revision. Choose a unique name and description, create the set, then edit its individual prompts. The **Prompt Workspace** groups catalog slots into Collector tools, Investigation and Remediation. Search by title, purpose or path; select a prompt to read its usage, required markers, text and UTF-8 byte count. Prompt names/paths identify fixed application slots; adding arbitrary filenames does not create new behavior. Missing slots can be filled through their editor.

**Compare changes** shows saved and working text side by side. **Compare with latest** fetches the latest saved revision without replacing local edits. **Validate prompts** checks format and configured byte limits without saving. **Save revision** creates an immutable version: complete valid content becomes Ready; missing content or required markers becomes Draft. Oversized content cannot be saved. Validation establishes format, not the correctness of instructions. A conflict retains local edits and asks the author to compare with the latest saved revision. Unsaved changes prompt for confirmation before navigation.

**Revision History** opens immutable revisions and compares their content with the currently loaded version. It also displays clone provenance, content fingerprints and retained authoring events (up to the latest 100 revisions/events). Historical revisions are read-only; return to the latest revision to edit. Delete soft-deletes a custom set while retaining its history. Authoring does not execute models or collectors. RCA Chat can select a Ready revision as described below.

### Selecting a Prompt Set in RCA Chat

In **AI Investigation > RCA Chat**, choose **Prompt Set**, below Investigation mode and above Model routing. The default is **PromptSetBuiltin**. All authenticated roles can select a Ready revision. Use **Find more Prompt Sets** to search by name, description or owner and browse results pages. Sets without a Ready revision are not selectable. If a set's head revision is Draft, its option identifies that an earlier Ready revision will be used; selecting it displays the exact Ready revision number. **View Prompt Set** opens that revision.

The first message locks the set and revision for the chat. Follow-up messages create separate RCA request-history records but reuse the original saved prompt collection. **New Chat** resets the choice to PromptSetBuiltin and allows another selection. Returning to an active request in the same browser tab restores its set/revision alongside the existing request tracking. Follow-up reuse is checked against the authenticated request owner, originating client and investigation context.

For each new tool-enabled RCA request, LogHawk saves the complete selected collection: prompt text, individual SHA-256 hashes, collection hash, set identity and revision. The immutable copy is recorded as the **prompt_set_snapshot** control event in RCA Request History; compact selection metadata is also recorded in request settings under **prompt_set**. The collection includes all catalog slots, including remediation prompts, although this RCA integration does not switch the separate remediation-planning workflow to the RCA-selected set. Prompt text is authored configuration and is retained exactly; evidence redaction continues to apply to incident/collector evidence. Only instructions needed by a stage enter that model input; the entire collection is not added to every prompt. Existing model context and output-token limits still apply.

Investigation, collector recovery, raw-log correlation, explanation, retry/regeneration and optional conclusion review use the captured instructions relevant to their stage. Editing or soft-deleting a source set does not change an existing chat's saved prompts. New chats cannot select a deleted set. Retry/regeneration retains the saved prompt revision while continuing to use the existing selected-model and current reasoning-budget behavior. A missing or invalid prompt in a new snapshot produces an explicit error; no packaged prompt is silently substituted. Reusing a snapshot whose source request has been removed by retention fails explicitly and requires New Chat.

**Older requests:** Initially, LogHawk did not consistently save every prompt with each RCA request. Investigation prompts were progressively added to request snapshots, while several collector-tool and recovery prompts continued to load from packaged files. These requests retain their saved instructions and their existing packaged-prompt behavior for instructions they never captured. Their complete historical prompt collection cannot be reconstructed. Regenerating an old request does not rewrite it into a new Prompt Set snapshot; sending a new message creates a new request with a complete captured collection. Tool-disabled ordinary chat keeps its previous behavior and rejects explicit Prompt Set selections rather than ignoring them.

Restart the API server to load the Prompt Set runtime/API changes. The earlier prompt-set registry migration is applied by normal database initialization; this selection/snapshot integration adds no further schema migration.

### Optional raw-log correlation skills

In **AI Investigation > RCA Chat**, **Raw-log correlation skills** appears to the right of **Investigation skills**. The two cards stack on smaller screens. Both use searchable checklists and selected chips. Each category independently uses `LH_SKILLS_MAX_SELECTED` (default 3). Search by name, owner or instructions, filter All/My/Built-in, select checkboxes, remove chips with **×**, or choose **Clear — None**. No raw-log skill is selected by default. Empty selection leaves the existing Prompt Set correlation/correction instructions in use; it does not disable correlation.

The built-in **Raw-log Correlation v1.0** skill belongs to **SkillsBuiltin-RawLogCorrelation**, stored under `src/loghawk/skills/skillsbuiltin/raw_log_correlation/`. Its catalog names `packages/raw-log-correlation/SKILL.md`. The shared loader accepts an explicit category, keeping `investigation` as the default for existing callers. The Web UI lists selectable revisions through `/api/v1/skills?category=raw_log_correlation&ready_only=true`. Chat sends `rawlog_correlation_skill_selections`, an array of `{skill_id, revision_id}` pairs bounded by `LH_SKILLS_MAX_SELECTED`; an empty array means none. The legacy built-in-only list and `rawlog_correlation_skill_names` field remain supported for older clients. Skill names from the wrong category are rejected. Skills are instruction-only and grant no execution capability.

Choices lock after the first message. **New Chat** clears both skill selections. Active-request restoration in the same browser tab restores the saved raw-log selection, including names that no longer appear in the installed catalog. Each new request snapshots its explicitly selected skill instructions, versions and hashes. Follow-up requests retain the exact selected revision IDs, as investigation skills do; publishing a newer revision does not update those choices. New requests still reject deleted Skills. Older name-only requests retain their earlier behavior. Within a request, raw-log correlation and any bounded correction use its captured copies. Older requests without a raw-log skill snapshot retain their existing behavior. Selecting the skill does not create raw evidence or add model calls when eligible saved raw records are unavailable.

The skill teaches exact identifier values/types, JSON Pointer paths, service/outcome attribution, timestamp order, valid two- or three-event chains, distinguishing trace/request/span relationships, excluding unrelated requests, coverage limits and concise schema-compliant output. It cannot guarantee model correctness or establish causation merely from an identifier match. Raw-stage instructions are not added to the investigation or explanation model's skill instructions. Their text is included in existing raw-model input-budget calculations for both initial and correction calls; output-token, timeout and mode limits are unchanged. More selected skills can leave less room for raw events.

Request settings record `rawlog_correlation_skill_names` and `rawlog_correlation_skills` metadata. For nonempty selections, the `raw_log_skill_snapshot` control event retains the exact collection. Raw-model **LLM Usage > context_preparation > raw_log_skill_context** records the selected names, versions, package hashes and instruction character count. These control records are not incident evidence. Authored skill instructions are retained separately from evidence redaction. Explanation retry/regeneration does not rerun raw correlation.

**Non-JSON logs:** JSON/JSONL, CSV and Parquet can all produce structured records suitable for raw correlation when their timestamps and identifier fields are usable. Current `.log`/`.txt` imports wrap each line as `{"text":"original line"}`. They do not extract embedded timestamps or IDs, even when a `.log` line resembles JSON. Timestamp selection can exclude those rows before AI sees them. A substring such as `req-A` inside `/text` is not an exact identifier field and cannot be cited as though `/request_id` existed. This skill does not implement plain-text normalization; it reports that limitation. Separate ingestion/extraction work is required to handle that case.

Restart the API server to load the new skill category and request fields. No database migration or new environment setting is required for this integration.
