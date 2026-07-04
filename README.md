# MLOps Trading Signal Batch Job

This project implements the assessment batch job: it validates YAML and CSV inputs, computes a rolling mean over `close`, generates a binary signal, and writes machine-readable metrics plus detailed logs.

The first `window - 1` rows do not have a complete rolling window. They are excluded from the `signal_rate` calculation while `rows_processed` still reports every validated input row.

## Local run

Python 3.11 is recommended.

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies and run the required CLI:

```bash
python -m pip install -r requirements.txt
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

The process exits with code `0` on success and non-zero on failure. Both outcomes write `metrics.json`; the final metrics object is also printed to stdout.

## Docker run

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The image includes `data.csv` and `config.yaml`. Its default command produces `metrics.json` and `run.log` inside the container and prints the final metrics JSON to stdout.

To retain those files on the host, mount the current directory as an output folder and override the two output paths:

```bash
docker run --rm -v "${PWD}:/output" mlops-task python run.py --input data.csv --config config.yaml --output /output/metrics.json --log-file /output/run.log
```

## Example `metrics.json`

Runtime latency varies by machine; the signal result is deterministic for the supplied input and configuration.

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 52,
  "seed": 42,
  "status": "success"
}
```

On validation or processing failure, the output uses the required error schema:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```
