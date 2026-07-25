@echo off
REM Arranque headless en Windows (usar con NSSM / Task Scheduler para reinicio).
cd /d "%~dp0.."
python agent_main.py --log-file logs\agent.log
