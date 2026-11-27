@echo off
rem Starts a small local web server for the TabDiff Patient Lab and opens it in your browser.
cd /d "%~dp0"
echo Starting TabDiff Patient Lab at http://localhost:8000
echo Keep this window open while you use the page. Close it to stop.
start "" http://localhost:8000/
python -m http.server 8000
