@echo off
REM cola_double_B
REM Lanza sus entrenamientos uno detras de otro. Ejecutar desde cualquier sitio.
cd /d "%~dp0.."
echo.
echo ===== %date% %time%  Double DQN s1 =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --double --seed 1 --nombre final\s1
echo.
echo ===== %date% %time%  Double DQN s4 =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --double --seed 4 --nombre final\s4
echo.
echo ===== %date% %time%  COLA TERMINADA =====
pause
