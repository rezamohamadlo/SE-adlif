param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
$intervalSeconds = 75 * 60
$taskName = 'SE-adLIF Manuscript v03 ECG Monitor'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../../..')).Path
$study = Split-Path $PSScriptRoot
$python = Join-Path $repo '.venv/Scripts/python.exe'
$log = Join-Path $PSScriptRoot 'monitor.log'
$models = @('SE_adLIF', 'MT_SE_adLIF', 'DTH_SE_adLIF', 'AMT_SE_adLIF',
    'MT_TC_SE_adLIF', 'SA_MT_SE_adLIF', 'LT_DTH_SE_adLIF')
$seeds = @(789, 1011)

function Write-Status([string]$Message) {
    $line = '{0:o} {1}' -f (Get-Date), $Message
    if (-not $CheckOnly) {
        Add-Content -LiteralPath $log -Value $line -Encoding utf8
    }
    Write-Output $line
}

function Get-QueueState {
    $finished = 0
    $costs = 0
    $waiting = foreach ($model in $models) {
        foreach ($seed in $seeds) {
            $run = Join-Path $study "$model/ECG/seed_$seed"
            if (Test-Path -LiteralPath (Join-Path $run 'completed.txt') -PathType Leaf) {
                $finished++
                if (Test-Path -LiteralPath (Join-Path $run 'COST_RESULTS.json') -PathType Leaf) {
                    $costs++
                }
                continue
            }
            $metrics = Get-ChildItem (Join-Path $run 'logs/mlp_snn/version_*/metrics.csv') -File -ErrorAction SilentlyContinue |
                Sort-Object LastWriteTime -Descending | Select-Object -First 1
            if ($metrics) {
                $row = Get-Content -LiteralPath $metrics.FullName -Tail 1
                "$model/$seed epoch_index=$($row.Split(',')[0]) metrics_at=$($metrics.LastWriteTime.ToString('o'))"
            }
        }
    }

    $active = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $command = ([string]$_.CommandLine).Replace('/', '\')
        $local = $command.IndexOf($repo, [StringComparison]::OrdinalIgnoreCase) -ge 0
        $launcher = $command -match '\s-m\s+scripts\.run_manuscript_v03(?:\s|$)'
        $worker = $command -match '\b(?:run|measure_run_costs)\.py(?:"|\s|$)' -and
            $command -match 'manuscript_v03_main_v1\\[^\\]+\\ECG\\seed_(?:789|1011)\b'
        $local -and ($launcher -or $worker)
    })

    [pscustomobject]@{
        Finished = $finished
        Costs = $costs
        Active = $active
        Details = ($waiting -join '; ')
        Total = $models.Count * $seeds.Count
    }
}

function Write-QueueState($State) {
    $pids = if ($State.Active.Count) { $State.Active.ProcessId -join ',' } else { 'none' }
    Write-Status "training_and_test=$($State.Finished)/$($State.Total) costs=$($State.Costs)/$($State.Total) active_pids=$pids $($State.Details)"
}

function Complete-Monitor {
    Write-Status 'Complete. All 14 runs have training/test markers and cost records.'
    Disable-ScheduledTask -TaskName $taskName | Out-Null
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'The project Python executable is missing.'
}
if ($CheckOnly) {
    Write-QueueState (Get-QueueState)
    return
}

try {
    $lock = [IO.File]::Open((Join-Path $PSScriptRoot '.monitor.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
} catch [IO.IOException] {
    if (($_.Exception.HResult -band 0xffff) -eq 32) { return }
    throw
}

try {
    $state = Get-QueueState
    Write-QueueState $state
    if ($state.Active.Count) { return }
    if ($state.Costs -eq $state.Total) {
        Complete-Monitor
        return
    }

    $arguments = @('-m', 'scripts.run_manuscript_v03', '--phase', 'additional-seeds', '--datasets', 'ECG')
    if ($state.Finished -eq $state.Total) {
        $arguments += '--measure-existing-costs'
    }
    $attempt = Get-Date -Format 'yyyyMMdd-HHmmssfff'
    $stdout = "resume-$attempt.stdout.log"
    $stderr = "resume-$attempt.stderr.log"
    Write-Status "No live queue process. Launching .venv/Scripts/python.exe $($arguments -join ' '). Output: $stdout and $stderr."
    $child = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $repo -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $PSScriptRoot $stdout) -RedirectStandardError (Join-Path $PSScriptRoot $stderr) -PassThru
    try {
        while (-not $child.WaitForExit($intervalSeconds * 1000)) {
            try {
                Write-QueueState (Get-QueueState)
            } catch {
                Write-Status "Status check failed while the resumed launcher is running: $($_.Exception.Message)"
            }
        }
        Write-Status "Resumed launcher PID $($child.Id) exited with code $($child.ExitCode)."
    } finally {
        $child.Dispose()
    }
    $state = Get-QueueState
    Write-QueueState $state
    if ($state.Costs -eq $state.Total -and -not $state.Active.Count) {
        Complete-Monitor
    }
} catch {
    Write-Status "Monitor check failed: $($_.Exception.Message)"
    throw
} finally {
    $lock.Dispose()
}
