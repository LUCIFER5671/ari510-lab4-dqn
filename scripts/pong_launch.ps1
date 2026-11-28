# Launch scripts/pong_train.py as a detached background process.
# It is created through WMI, so it is not a child of VS Code / this terminal and keeps running if they close.
# The training script itself keeps Windows from sleeping while it runs.
#
#   powershell -ExecutionPolicy Bypass -File scripts\pong_launch.ps1           # fresh 2M-step run
#   powershell -ExecutionPolicy Bypass -File scripts\pong_launch.ps1 -Resume   # continue from latest checkpoint
param([switch]$Resume)

$repo = Split-Path -Parent $PSScriptRoot
$runDir = Join-Path $repo "results\pong"
New-Item -ItemType Directory -Force $runDir | Out-Null

$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*pong_train.py*" }
if ($running) { Write-Host "pong_train.py is already running (PID $($running.ProcessId -join ', ')). Not starting another."; exit 1 }

$python = Join-Path $repo ".venv\Scripts\python.exe"
$flag = if ($Resume) { " --resume" } else { "" }
# console.log catches anything the script doesn't log itself (e.g. a crash traceback)
$cmd = "cmd.exe /c `"`"$python`" -u scripts\pong_train.py$flag >> results\pong\console.log 2>&1`""

$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $repo }
if ($r.ReturnValue -ne 0) { Write-Host "Launch failed (WMI return code $($r.ReturnValue))"; exit 1 }
Write-Host "Launched (cmd PID $($r.ProcessId)). Log: $runDir\train.log"
