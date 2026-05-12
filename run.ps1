# run.ps1 — Start PUB Copilot dashboard + MLflow UI
# Usage: .\run.ps1
# Streamlit → http://localhost:8501
# MLflow UI  → http://localhost:5001

$ProjectRoot = $PSScriptRoot

# Launch MLflow UI in a hidden background window
Write-Host "[1/2] Starting MLflow UI on http://localhost:5001 ..." -ForegroundColor Cyan
$mlflowExe = "$ProjectRoot\.venv\Scripts\mlflow.exe"
$dbPath = "C:/Users/allti/AppData/Local/policy_planning_copilot/mlruns.db"
$mlflowProc = Start-Process `
    -FilePath $mlflowExe `
    -ArgumentList "ui", "--port", "5001", "--host", "127.0.0.1", "--backend-store-uri", "sqlite:///$dbPath", "--workers", "1" `
    -WorkingDirectory $ProjectRoot `
    -PassThru `
    -WindowStyle Hidden

Write-Host "  MLflow UI running (PID $($mlflowProc.Id))" -ForegroundColor Green

# Launch Streamlit in the foreground (blocking)
Write-Host "[2/2] Starting Streamlit dashboard on http://localhost:8501 ..." -ForegroundColor Cyan
Write-Host ""
Write-Host "  Dashboard → http://localhost:8501" -ForegroundColor Green
Write-Host "  MLflow UI → http://localhost:5001" -ForegroundColor Green
Write-Host ""
Write-Host "  Press Ctrl+C to stop both services." -ForegroundColor Yellow
Write-Host ""

$env:PYTHONPATH = $ProjectRoot

try {
    # Run from project root so load_dotenv() finds .env
    Push-Location $ProjectRoot
    & "$ProjectRoot\.venv\Scripts\streamlit.exe" run "$ProjectRoot\policy_planning_copilot\dashboard\app.py"
} finally {
    Pop-Location
    if (-not $mlflowProc.HasExited) {
        Stop-Process -Id $mlflowProc.Id -Force -ErrorAction SilentlyContinue
        Write-Host "MLflow UI stopped." -ForegroundColor Yellow
    }
}
