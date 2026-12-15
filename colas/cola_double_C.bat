@echo off
REM cola_double_C
REM Lanza sus entrenamientos uno detras de otro. Ejecutar desde cualquier sitio.
cd /d "%~dp0.."
echo.
echo ===== %date% %time%  Double DQN s2 =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --double --seed 2 --nombre final\s2
echo.
echo ===== %date% %time%  COLA TERMINADA =====
pause
