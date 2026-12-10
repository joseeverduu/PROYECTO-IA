"""Agente aleatorio (baseline): elige una de las 5 acciones al azar, sin mirar la observación.

Es el "suelo" de la comparación: cualquier método que aprenda tiene que superarlo con claridad.
"""
import numpy as np


class AgenteAleatorio:
    def __init__(self, n_acciones: int = 5, seed: int | None = None):
        self.n_acciones = n_acciones
        self.rng = np.random.default_rng(seed)

    def elegir_accion(self, observacion) -> int:
        return int(self.rng.integers(self.n_acciones))
