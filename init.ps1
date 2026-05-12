# init.ps1 — Bootstrap PUB Industrial Research Copilot (Windows PowerShell)
# Run once from the project root: .\init.ps1

$ErrorActionPreference = "Stop"

Write-Host "[1/6] Creating virtual environment..." -ForegroundColor Cyan
python -m venv .venv

Write-Host "[2/6] Activating virtual environment..." -ForegroundColor Cyan
.\.venv\Scripts\Activate.ps1

Write-Host "[3/6] Installing dependencies..." -ForegroundColor Cyan
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
Write-Host "  Dependencies installed." -ForegroundColor Green

Write-Host "[4/6] Copying environment template..." -ForegroundColor Cyan
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "  .env created. Edit it and fill in: ANTHROPIC_API_KEY, EXA_API_KEY, FIRECRAWL_API_KEY" -ForegroundColor Yellow
} else {
    Write-Host "  .env already exists, skipping." -ForegroundColor Yellow
}

Write-Host "[5/6] Initialising MLflow experiment..." -ForegroundColor Cyan
python -c @"
import mlflow
import os
uri = os.getenv('MLFLOW_TRACKING_URI', 'mlruns')
mlflow.set_tracking_uri(uri)
client = mlflow.tracking.MlflowClient()
existing = [e.name for e in client.search_experiments()]
if 'pub_research_alignment' not in existing:
    mlflow.create_experiment('pub_research_alignment')
    print('  MLflow experiment created: pub_research_alignment')
else:
    print('  MLflow experiment already exists.')
"@

Write-Host "[6/6] Running schema tests..." -ForegroundColor Cyan
pytest tests/test_schemas.py -v

Write-Host ""
Write-Host "Bootstrap complete!" -ForegroundColor Green
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Edit .env with your API keys"
Write-Host "  2. Generate research questions:  python -m policy_planning_copilot.question_gen.generator"
Write-Host "  3. Launch everything:            .\run.ps1"
Write-Host "     (starts Streamlit on :8501 + MLflow UI on :5001 together)"
