@echo off
rem cli\ik-local-ai-cli.cmd - start the ik-local-ai terminal UI, or run headless, on Windows. Set up by ..\install.ps1.
setlocal
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo The CLI environment is not installed. Run install.ps1 in the folder above. 1>&2
  exit /b 1
)
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
set PYTHONUTF8=1
rem on one line: cmd reads this file while it runs, and an update of the app may replace it
"%~dp0.venv\Scripts\python.exe" -m localai_cli %* & call exit /b %%errorlevel%%
