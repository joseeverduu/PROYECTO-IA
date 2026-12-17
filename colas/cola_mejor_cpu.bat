@echo off
REM cola_mejor_cpu
REM Q-learning y DQN-MLP: 5 ventanas a la vez (una por semilla); cada una entrena los dos, uno detras de otro.
cd /d "%~dp0.."
for %%s in (0 1 2 3 4) do start "semilla %%s" cmd /k ".venv\Scripts\python.exe scripts\qlearning_train.py --seed %%s --mejor --nombre best\s%%s && .venv\Scripts\python.exe scripts\dqn_train.py --config configs\dqn_mlp.yaml --seed %%s --mejor --nombre best\s%%s"
