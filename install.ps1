# install.ps1 - set up ik-local-ai-cli on Windows itself (experimental). For WSL2 and Linux use install.sh.
#
#   .\install.ps1 [install] [-ModelsDir D:\models] [-Yes]    Python environment, graphics cards, settings, the command
#   .\install.ps1 gpus                                       detect the graphics cards again
#   .\install.ps1 status                                     what is set up
#   .\install.ps1 service [install|remove|start|stop|restart|status]    the model provider in the background, from sign-in on
#   .\install.ps1 uninstall [-Purge] [-Yes]                  remove the environment, the command and the service (-Purge: your settings too)
#
# If Windows refuses to run scripts:  powershell -ExecutionPolicy Bypass -File .\install.ps1
# Run it as your normal user. It needs Python 3.11 or newer and git; it installs nothing outside your user folder.
param(
  [ValidateSet("install", "gpus", "status", "uninstall", "service")][string]$Command = "install",
  [ValidateSet("", "install", "remove", "start", "stop", "restart", "status")][string]$Action = "",
  [string]$ModelsDir = "", [switch]$Purge, [switch]$Yes
)
$ErrorActionPreference = "Stop"
$cli = Join-Path $PSScriptRoot "cli"
$venv = Join-Path $cli ".venv"
$py = Join-Path $venv "Scripts\python.exe"
$lock = Join-Path $cli "requirements.lock"

function Test-Python([string[]]$c) {
  $rest = @($c | Select-Object -Skip 1)
  try { & $c[0] @rest -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>$null; return $LASTEXITCODE -eq 0 } catch { return $false }
}

function Find-Python {
  $want = (Get-Content (Join-Path $PSScriptRoot ".python-version")).Trim()
  foreach ($c in @(@("py", "-$want"), @("py", "-3"), @("python"), @("python3"))) {
    if ((Get-Command $c[0] -ErrorAction SilentlyContinue) -and (Test-Python $c)) { return ,$c }
  }
  throw "Python 3.11 or newer is missing. Install it with:  winget install Python.Python.$want   and open a new terminal."
}

function Invoke-Checked([string]$what, [scriptblock]$run) {
  & $run
  if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = $cli
if ($Command -eq "install") {
  if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Warning "git is missing: updates of the app need it (winget install Git.Git)"
  }
  if (-not (Test-Path $py) -or -not (Test-Python @($py))) {
    $p = Find-Python
    $rest = @($p | Select-Object -Skip 1)
    Write-Host "Creating the Python environment in $venv"
    Invoke-Checked "Creating the environment" { & $p[0] @rest -m venv --clear $venv }
  }
  Write-Host "Installing the Python packages"
  Invoke-Checked "Installing the packages" { & $py -m pip install --quiet --disable-pip-version-check --require-hashes --only-binary ":all:" -r $lock }
}
if (-not (Test-Path $py)) { throw "The Python environment is missing. Run .\install.ps1 first." }

$rest = @($Command)
if ($Action) { $rest += $Action }
if ($ModelsDir) { $rest += @("--models-dir", $ModelsDir) }
if ($Purge) { $rest += "--purge" }
if ($Yes) { $rest += "--yes" }
& $py -m localai_cli.winsetup @rest
$code = $LASTEXITCODE
if ($Command -eq "uninstall" -and $code -eq 0) {
  Remove-Item -Recurse -Force $venv
  Write-Host "Removed $venv"
}
exit $code
