@echo off
REM cola_mejor_B
REM Lanza sus entrenamientos uno detras de otro. Ejecutar desde cualquier sitio.
cd /d "%~dp0.."
echo.
echo ===== %date% %time%  DQN s1 (guardando el mejor) =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --seed 1 --mejor --nombre best\s1
echo.
echo ===== %date% %time%  DQN s4 (guardando el mejor) =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --seed 4 --mejor --nombre best\s4
echo.
echo ===== %date% %time%  COLA TERMINADA =====
pause
