param(
    [string]$RunId = "smollm2-full-20261130-01",
    [string]$GpuId = "0",
    [int]$ObservationLimit = 128
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot
try {
    function Invoke-CheckedPython {
        param([string[]]$PythonArgs)
        & python @PythonArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Python command failed with exit code $LASTEXITCODE. Stopping before the next stage."
        }
    }

    $Quantizer = Join-Path $RepoRoot "quantizer\oaken\smollm2-360m-$RunId.json"
    $RunRoot = Join-Path $RepoRoot "result\runs\$RunId"
    $ObservationDir = Join-Path $RunRoot "observations"
    $AnalysisDir = Join-Path $RepoRoot "result\analysis\smollm2-360m\$RunId"
    $PlotPath = Join-Path $AnalysisDir "activation_observations.png"
    New-Item -ItemType Directory -Force -Path $ObservationDir | Out-Null
    New-Item -ItemType Directory -Force -Path $AnalysisDir | Out-Null

    Write-Host "Stage 1/3: matched WikiText PPL and zero-shot accuracy sweep (batch sizes 1, 2, 4, 8)."
    Invoke-CheckedPython @(
        "scripts/accuracy_oaken_smollm2.py",
        "--gpu-ids", $GpuId,
        "--batch-sizes", "1,2,4,8",
        "--run-id", $RunId
    )

    Write-Host "Stage 2/3: limited activation observations by workload."
    $Common = @(
        "oaken_preprocess_activation.py",
        "-m", "smollm2", "-s", "360m",
        "--gpu-start-idx", "0", "--gpu-count", "1",
        "--list_fracs", "0.04", "0.90", "0.06",
        "-b", "1", "--sample-rate", "1.0",
        "--observation-layer", "0", "--observation-tokens", "512"
    )

    $Workloads = @("wikitext", "piqa", "winogrande", "hellaswag")
    foreach ($Workload in $Workloads) {
        $Profile = Join-Path $ObservationDir "$Workload-profile.json"
        $Archive = Join-Path $ObservationDir "$Workload.npz"
        $CommandArgs = @($Common)
        $CommandArgs += @("-t", $Workload, "-o", $Profile, "--observation-output", $Archive)
        if ($Workload -eq "wikitext") {
            $CommandArgs += @("--dataset-split", "train", "--limit-sequences", "32")
        } else {
            $CommandArgs += @("--limit", "$ObservationLimit")
        }
        Write-Host "  Capturing $Workload observations."
        Invoke-CheckedPython $CommandArgs
    }

    Write-Host "Stage 3/3: render activation observations with the run's WikiText-calibrated thresholds."
    $PlotArgs = @(
        "scripts/plot_smollm2_observations.py",
        "--layer", "0",
        "--output", $PlotPath
    )
    foreach ($Workload in $Workloads) {
        $Archive = Join-Path $ObservationDir "$Workload.npz"
        $PlotArgs += @("--observation", "$Workload=$Archive")
        $PlotArgs += @("--quantizer", "$Workload=$Quantizer")
    }
    Invoke-CheckedPython $PlotArgs

    Write-Host "Regenerating metrics and evaluation plots from this run only."
    Invoke-CheckedPython @(
        "scripts/analyze_oaken_results.py",
        "--result-root", $RunRoot,
        "--output-dir", $AnalysisDir
    )

    Write-Host "Finished run $RunId. Main logs are under result\original and result\oaken."
    Write-Host "Observation plot: $PlotPath"
} finally {
    Pop-Location
}
