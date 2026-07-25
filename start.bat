@echo off
setlocal
cd /d %~dp0

call "%USERPROFILE%\miniforge3\Scripts\activate.bat" lector
if errorlevel 1 (
	echo.
	echo No se pudo activar el entorno lector.
	pause
	exit /b 1
)

python gui.py
if errorlevel 1 (
	echo.
	echo GUI fallo al iniciar.
	pause
	exit /b 1
)

endlocal