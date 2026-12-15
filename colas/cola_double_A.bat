@echo off
REM cola_double_A
REM Lanza sus entrenamientos uno detras de otro. Ejecutar desde cualquier sitio.
cd /d "%~dp0.."
echo.
echo ===== %date% %time%  Double DQN s0 =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --double --seed 0 --nombre final\s0
echo.
echo ===== %date% %time%  Double DQN s3 =====
.venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn.yaml --double --seed 3 --nombre final\s3
echo.
echo ===== %date% %time%  COLA TERMINADA =====
pause
