"""Redes neuronales que aproximan Q(s, ·): reciben un estado y devuelven un valor Q por acción.

  * MLP: para el vector de 4 características (DQN-MLP).
  * CNN: para las 4 imágenes de 84x84 apiladas (DQN y Double DQN con imagen). Es la arquitectura del
    artículo de DQN (Mnih et al., 2015, "Human-level control through deep reinforcement learning").

Cada red incluye su propia normalización de la entrada, así se guarda con los pesos y no se olvida:
  * MLP: divide cada característica por una escala típica (las entradas quedan en torno a ±1; si
    la velocidad (~20-40) entrara sin escalar, dominaría a las demás (~0,1-1) y la red aprendería peor)
    y después la RECORTA a ±'limite'. Fuera de la pista el lateral crece sin parar (hasta ~15
    semianchos); sin recorte, la red extrapola valores Q cada vez mayores en esos estados que nunca
    ha aprendido bien y, como cada estado aprende del siguiente, los valores divergen (lo vimos en el
    piloto: Q de 10^12). Es lo mismo que hace la discretización de Q-learning con los valores que se
    salen del rango: caen en el intervalo del extremo.
  * CNN: pasa los píxeles de 0-255 (uint8) a 0-1.
"""
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_entradas: int, n_acciones: int, ocultas=(128, 128), escala=None, limite=None):
        """
        :param ocultas: neuronas de cada capa oculta, p. ej. (128, 128) = dos capas de 128.
        :param escala: valor por el que se divide cada entrada (None = sin escalar).
        :param limite: tras escalar, cada entrada se recorta a [-limite, limite] (None = sin recorte).
        """
        super().__init__()
        self.limite = limite
        escala = torch.ones(n_entradas) if escala is None else torch.as_tensor(escala, dtype=torch.float32)
        self.register_buffer("escala", escala)        # se guarda con el modelo, pero no se entrena
        capas, anterior = [], n_entradas
        for n in ocultas:
            capas += [nn.Linear(anterior, n), nn.ReLU()]
            anterior = n
        capas.append(nn.Linear(anterior, n_acciones))  # salida lineal: un valor Q por acción
        self.red = nn.Sequential(*capas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / self.escala
        if self.limite is not None:
            x = x.clamp(-self.limite, self.limite)
        return self.red(x)


class CNN(nn.Module):
    """Red convolucional de DQN (Nature 2015). Entrada (lote, 4, 84, 84) uint8 -> (lote, n_acciones)."""

    def __init__(self, n_canales: int, n_acciones: int):
        super().__init__()
        self.convoluciones = nn.Sequential(
            nn.Conv2d(n_canales, 32, kernel_size=8, stride=4), nn.ReLU(),   # 84x84 -> 20x20
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),          # 20x20 -> 9x9
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),          # 9x9  -> 7x7
            nn.Flatten(),
        )
        self.cabeza = nn.Sequential(nn.Linear(64 * 7 * 7, 512), nn.ReLU(), nn.Linear(512, n_acciones))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cabeza(self.convoluciones(x.float() / 255.0))


def crear_red(config_red: dict, forma_observacion: tuple, n_acciones: int) -> nn.Module:
    """Crea la red indicada en la sección 'red' del YAML ('mlp' o 'cnn')."""
    if config_red["tipo"] == "mlp":
        return MLP(forma_observacion[0], n_acciones, tuple(config_red["ocultas"]), config_red.get("escala"),
                   config_red.get("limite"))
    if config_red["tipo"] == "cnn":
        return CNN(forma_observacion[0], n_acciones)
    raise ValueError(f"Tipo de red desconocido: {config_red['tipo']} (usa 'mlp' o 'cnn')")
