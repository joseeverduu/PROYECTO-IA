@echo off
REM cola_mejor_A
REM Lanza sus entrenamientos uno detras de otro. Ejecutar desde cualquier sitio.
cd /d "%~dp0.."
echo.
echo ===== %date% %time%  DQN s0 (guardando el mejor) =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --seed 0 --mejor --nombre best\s0
echo.
echo ===== %date% %time%  DQN s3 (guardando el mejor) =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --seed 3 --mejor --nombre best\s3
echo.
echo ===== %date% %time%  COLA TERMINADA =====
pause
