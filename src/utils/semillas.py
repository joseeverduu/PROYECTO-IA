"""Fijar todas las semillas (Python, NumPy y PyTorch) para que los entrenamientos sean reproducibles.

La guía pide semillas de entorno, NumPy y PyTorch. El entorno se siembra en cada reset (ver los
agentes); aquí se fijan los generadores globales, que usa PyTorch al inicializar los pesos de las redes.

Nota: en GPU algunas operaciones no son deterministas al 100 % (p. ej. sumas en paralelo en el
cálculo del gradiente). Con cudnn.deterministic se evita la fuente principal; pueden quedar diferencias
numéricas mínimas entre dos ejecuciones con la misma semilla en GPU. En CPU es exactamente reproducible.
"""
import random

import numpy as np
import torch


def fijar_semillas(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)                 # también siembra la GPU
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True  # las convoluciones eligen siempre el mismo algoritmo
    torch.backends.cudnn.benchmark = False
