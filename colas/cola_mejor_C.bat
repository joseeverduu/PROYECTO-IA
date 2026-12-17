@echo off
REM cola_mejor_C
REM Lanza sus entrenamientos uno detras de otro. Ejecutar desde cualquier sitio.
cd /d "%~dp0.."
echo.
echo ===== %date% %time%  DQN s2 (guardando el mejor) =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --seed 2 --mejor --nombre best\s2
echo.
echo ===== %date% %time%  COLA TERMINADA =====
pause
