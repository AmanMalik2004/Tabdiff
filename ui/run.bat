@echo off
rem TabDiff Patient Lab: starts the React dev server if Node.js is installed,
rem otherwise opens the single-file version in your browser.
cd /d "%~dp0"
where npm >nul 2>nul
if errorlevel 1 (
  echo Node.js is not installed, so opening the single-file version instead.
  start "" "TabDiff-Lab-standalone.html"
  exit /b
)
if not exist node_modules (
  echo Installing dependencies, first time only...
  call npm install
)
echo Starting TabDiff Patient Lab. Keep this window open; close it to stop.
call npm run dev -- --open
