# Aprender a conducir un tramo de CarRacing: de la tabla a la imagen

Proyecto final de **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH).
Autor: Jose Verdú Pascual.

Un coche de **CarRacing-v3** (Gymnasium, acciones discretas) aprende a recorrer un tramo con cinco curvas
del circuito de la semilla 1002 (casillas 105 a 207). Comparamos, «en escalera», cinco métodos de
aprendizaje por refuerzo:

| Método | Qué ve | Qué aprende |
|---|---|---|
| Q-learning | 4 características discretizadas (625 estados) | tabla Q |
| DQN-MLP | las mismas 4 características, sin discretizar | red Q (MLP) |
| DQN | 4 imágenes 84×84 apiladas | red Q convolucional |
| Double DQN | igual que DQN | igual, con el objetivo de Double DQN |
| PPO | igual que DQN | política y valor (actor-crítico) |

📄 **Memoria:** [`memoria/memoria.pdf`](memoria/memoria.pdf)

## Instalación

Probado en Windows 11 con Python 3.12 (comandos para la terminal de Windows).

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` instala PyTorch con CUDA 12.6. Si la instalación de `Box2D` falla, hace falta
*Microsoft C++ Build Tools*.

**Hardware.** Se entrenó en un portátil con una GPU NVIDIA RTX 4060. Q-learning y DQN-MLP van en CPU;
DQN, Double DQN y PPO usan la GPU (`dispositivo: cuda` en `configs/dqn.yaml` y `configs/ppo.yaml`).
DQN con imagen necesita unos 5,6 GB de RAM para la memoria de repetición. Tiempo por entrenamiento:
unos 30 min (Q-learning, DQN-MLP), 55 min (PPO) y 3–3,5 h (DQN, Double DQN).

## Estructura

```
configs/      hiperparámetros: tramo.yaml (entorno, recompensa, semillas de test) y uno por método
src/          código: envs/ (el tramo como entorno), agents/ (los agentes), evaluacion.py, utils/
scripts/      un script por tarea, agrupados por carpeta (los que tienen opciones admiten --help)
  qlearning_scripts/   entrenar, test y barrido de Q-learning
  dqn_scripts/         entrenar, test y barrido de DQN-MLP, DQN y Double DQN
  ppo_scripts/         entrenar y test de PPO
  evaluacion_scripts/  referencias (aleatorio y heurístico) y generalización
  figuras_scripts/     figuras y tablas de la memoria
  comprobar_scripts/   comprobaciones del entorno y conducir a mano
results/
  baselines/        aleatorio y heurístico
  metodos/<método>/ final/, best/ (mejor modelo), barrido/, pilotos/, comprobacion/ (DQN)
  generalizacion/   final/ y best/: tablas de los 50 circuitos nuevos
  figuras/          figuras y tablas de la memoria (PNG, CSV y .tex)
memoria/      memoria.tex y memoria.pdf
```

## Semillas

| Uso | Semillas |
|---|---|
| Entrenamiento (5 agentes por método) | 0–4 |
| Validación: test en línea y elección del mejor modelo | 20000–20009 |
| Test final (100 episodios, una sola vez) | 10000–10099 |
| Circuitos nuevos (generalización) | 5000–5049 |

## Cómo reproducir los experimentos

Todos los comandos se lanzan desde la raíz del repositorio, con el entorno activado. En los scripts de
test, `--carpeta` admite comodines (`.../s*`).

**1. Referencias de comparación** (aleatorio y heurístico)
```bash
python scripts/evaluacion_scripts/evaluar_baselines.py
```

**2. Barridos** (3 semillas por combinación; `--procesos` = entrenamientos a la vez)
```bash
python scripts/qlearning_scripts/qlearning_barrido.py --procesos 10          # rejilla 5x5 de alpha e intervalos
python scripts/dqn_scripts/dqn_barrido.py --tanda lr --procesos 10      # DQN-MLP: tasa de aprendizaje
python scripts/dqn_scripts/dqn_barrido.py --tanda objetivo --procesos 10   # DQN-MLP: copia de la red objetivo
```
Con `--solo-analizar` se rehacen las tablas y figuras del barrido sin entrenar.

**3. Entrenar el modelo final** (repetir con `--seed 0` a `4`, cambiando también el número final de `--nombre`)
```bash
python scripts/qlearning_scripts/qlearning_train.py --seed 0 --nombre final/a0.05_i5_s0
python scripts/dqn_scripts/dqn_train.py --config configs/dqn_mlp.yaml --seed 0 --nombre final/s0
python scripts/dqn_scripts/dqn_train.py --config configs/dqn.yaml --seed 0 --nombre final/s0
python scripts/dqn_scripts/dqn_train.py --config configs/dqn.yaml --double --seed 0 --nombre final/s0
python scripts/ppo_scripts/ppo_train.py --config configs/ppo.yaml --seed 0 --nombre final/s0
```

**4. Entrenar guardando también el mejor modelo** (`--mejor`; misma semilla = mismo entrenamiento.
En PPO el modelo final ya es el mejor)
```bash
python scripts/qlearning_scripts/qlearning_train.py --seed 0 --mejor --nombre best/s0
python scripts/dqn_scripts/dqn_train.py --config configs/dqn_mlp.yaml --seed 0 --mejor --nombre best/s0
python scripts/dqn_scripts/dqn_train.py --config configs/dqn.yaml --seed 0 --mejor --nombre best/s0
```

**5. Test** (100 episodios con las semillas de test; `--mejor` para el mejor modelo)
```bash
python scripts/qlearning_scripts/qlearning_test.py --carpeta results/metodos/qlearning/final/a0.05_i5_s*
python scripts/qlearning_scripts/qlearning_test.py --carpeta results/metodos/qlearning/best/s* --mejor
python scripts/dqn_scripts/dqn_test.py --carpeta results/metodos/dqn_mlp/final/s*
python scripts/dqn_scripts/dqn_test.py --carpeta results/metodos/dqn/best/s* --mejor
python scripts/ppo_scripts/ppo_test.py --carpeta results/metodos/ppo/final/s*
```
El resto (DQN final, Double DQN) igual, cambiando la carpeta.

**6. Generalización** (vuelta completa a 50 circuitos nuevos, agentes s0–s2)
```bash
python scripts/evaluacion_scripts/generalizacion.py --metodo heuristico
python scripts/evaluacion_scripts/generalizacion.py --metodo qlearning --carpeta results/metodos/qlearning/final/a0.05_i5_s[0-2]
python scripts/evaluacion_scripts/generalizacion.py --metodo dqn_mlp --carpeta results/metodos/dqn_mlp/best/s[0-2] --mejor
python scripts/evaluacion_scripts/generalizacion.py --metodo ppo --carpeta results/metodos/ppo/final/s[0-2]
python scripts/evaluacion_scripts/generalizacion_resumen.py
```

**7. Figuras y tablas de la memoria**
```bash
python scripts/figuras_scripts/figuras.py            # todas
python scripts/figuras_scripts/figuras.py F3 T2      # solo algunas
```
La memoria se compila desde `memoria/` con `latexmk -pdf memoria.tex` (hace falta una distribución de
LaTeX, como MiKTeX): lee las figuras y tablas directamente de `results/figuras/`.

## Modelos incluidos

Para que el repositorio no pase de unos 50 MB, solo se incluyen estos modelos (43 archivos, 49 MB):

- **Q-learning y DQN-MLP:** todos (final y mejor modelo de las 5 semillas, y los pilotos).
- **DQN:** final s2 y mejor modelo s4. **Double DQN:** final s2. **PPO:** final s0–s3.

Son los necesarios para ver conducir al agente de éxito mediano de cada método, rehacer todas las
figuras y repetir la generalización de PPO. El resto de modelos con imagen (DQN, Double DQN y PPO s4)
no están, pero sí todos sus resultados (historiales, tests y tablas en CSV); se pueden reentrenar con
los comandos de arriba.

## Ver conducir a un agente

```bash
python scripts/qlearning_scripts/qlearning_test.py --carpeta results/metodos/qlearning/final/a0.05_i5_s4 --ver
python scripts/dqn_scripts/dqn_test.py --carpeta results/metodos/dqn_mlp/best/s2 --mejor --ver
python scripts/dqn_scripts/dqn_test.py --carpeta results/metodos/dqn/best/s4 --mejor --ver
python scripts/ppo_scripts/ppo_test.py --carpeta results/metodos/ppo/final/s3 --ver
python scripts/evaluacion_scripts/generalizacion.py --metodo ppo --carpeta results/metodos/ppo/final/s0 --ver 3   # circuito nuevo n.º 3
python scripts/comprobar_scripts/conducir_manual.py    # conducir tú mismo el tramo con el teclado
```

Otros scripts de apoyo, en `scripts/comprobar_scripts/`: `ver_circuitos.py` (elegir el circuito y el tramo), `ver_salidas.py` y
`ver_dispersion.py` (variación de la salida), `probar_wrapper.py`, `probar_epsilon.py` y
`medir_velocidad.py` (comprobaciones del entorno).

## Uso de IA

Se usó Claude Opus 5.5 (Anthropic) como ayuda en el código, las figuras y la redacción de la memoria. El
detalle está en la sección 8 de la memoria.
