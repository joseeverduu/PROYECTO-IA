"""Replay buffer: memoria circular de transiciones (s, a, r, s', terminado) para DQN.

  * Guarda las últimas 'capacidad' transiciones; al llenarse, cada nueva sustituye a la más antigua.
  * Para entrenar se saca un lote AL AZAR: mezcla momentos y episodios distintos, así los datos de
    cada actualización no están correlacionados (en un mismo tramo de recta todos los pasos se parecen)
    y cada experiencia se reutiliza varias veces.
  * Los arrays se reservan de golpe con numpy (más rápido que una lista/deque de tuplas) y las
    observaciones se guardan en su tipo original: uint8 para las imágenes (4 veces menos memoria que
    float32). Memoria con imágenes: capacidad x 2 x 4x84x84 bytes, unos 5,6 GB para 100.000.
"""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacidad: int, forma_observacion: tuple, dtype_observacion, seed: int = 0):
        self.capacidad = capacidad
        self.obs = np.zeros((capacidad, *forma_observacion), dtype=dtype_observacion)
        self.obs_siguiente = np.zeros((capacidad, *forma_observacion), dtype=dtype_observacion)
        self.acciones = np.zeros(capacidad, dtype=np.int64)
        self.recompensas = np.zeros(capacidad, dtype=np.float32)
        self.terminados = np.zeros(capacidad, dtype=np.float32)   # 1 si el episodio TERMINÓ (no si se truncó)
        self.posicion = 0         # dónde se escribe la próxima transición
        self.tamano = 0           # cuántas hay guardadas
        self.rng = np.random.default_rng(seed)

    def guardar(self, obs, accion, recompensa, obs_siguiente, terminado: bool) -> None:
        i = self.posicion
        self.obs[i] = obs
        self.acciones[i] = accion
        self.recompensas[i] = recompensa
        self.obs_siguiente[i] = obs_siguiente
        self.terminados[i] = float(terminado)
        self.posicion = (i + 1) % self.capacidad                  # circular
        self.tamano = min(self.tamano + 1, self.capacidad)

    def muestrear(self, tamano_lote: int) -> tuple:
        """Lote al azar de transiciones guardadas (con reemplazo, como es habitual: con miles de
        transiciones guardadas, que salga dos veces la misma en un lote es rarísimo y no importa)."""
        indices = self.rng.integers(0, self.tamano, size=tamano_lote)
        return (self.obs[indices], self.acciones[indices], self.recompensas[indices],
                self.obs_siguiente[indices], self.terminados[indices])

    def __len__(self) -> int:
        return self.tamano
