@echo off
cd /d %~dp0
call "%USERPROFILE%\miniforge3\Scripts\activate.bat" lector
python gui.py