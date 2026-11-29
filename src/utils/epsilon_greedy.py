"""Política epsilon-greedy con decaimiento de epsilon.

Decide en cada momento si el agente EXPLORA (acción al azar) o EXPLOTA (la acción con mayor Q),
y hace que epsilon (la probabilidad de explorar) baje con el tiempo.

Inspirada en la interfaz de libAI.epsilon_greedy que se usó en las prácticas (EpsilonGreedyGeom...),
pero escrita desde cero y con dos añadidos: generador de números aleatorios propio con semilla
(reproducibilidad) y desempate aleatorio entre acciones con el mismo valor Q.

Uso típico:
    eps = EpsilonGreedy(epsilon_max=1.0, epsilon_min=0.05, total=2000,
                        percentage_target=0.25, tipo="lineal", seed=0)
    accion = eps.elegir_accion(q_valores)   # explora o explota
    eps.step()                              # baja epsilon (por episodio o por paso, según se llame)
"""
import numpy as np

TIPOS = ("lineal", "geometrica")


class EpsilonGreedy:
    def __init__(self, epsilon_max: float = 1.0, epsilon_min: float = 0.05, total: int = 1000,
                 percentage_target: float = 0.25, tipo: str = "lineal", seed: int | None = None):
        """
        :param epsilon_max: valor inicial de epsilon (1.0 = siempre explora al principio).
        :param epsilon_min: valor mínimo; epsilon no baja de aquí.
        :param total: duración total del entrenamiento en las unidades en que se llame a step()
                      (episodios en Q-learning, pasos en DQN).
        :param percentage_target: fracción de 'total' en la que epsilon llega a epsilon_min.
        :param tipo: forma del decaimiento: "lineal" o "geometrica".
        :param seed: semilla del generador aleatorio propio (None = no reproducible).
        """
        if not 0.0 <= epsilon_min <= epsilon_max <= 1.0:
            raise ValueError("Se necesita 0 <= epsilon_min <= epsilon_max <= 1")
        if total < 1:
            raise ValueError("'total' debe ser al menos 1")
        if not 0.0 < percentage_target <= 1.0:
            raise ValueError("'percentage_target' debe estar en (0, 1]")
        if tipo not in TIPOS:
            raise ValueError(f"'tipo' debe ser uno de {TIPOS}")
        if tipo == "geometrica" and epsilon_min <= 0.0:
            raise ValueError("El decaimiento geométrico necesita epsilon_min > 0")

        self.epsilon_max = epsilon_max
        self.epsilon_min = epsilon_min
        self.total = total
        self.percentage_target = percentage_target
        self.tipo = tipo
        # número de llamadas a step() hasta llegar a epsilon_min
        self.n_objetivo = max(1, round(percentage_target * total))
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------ valor de epsilon
    def valor_en(self, k: int) -> float:
        """Epsilon tras k llamadas a step(). Fórmula cerrada: no acumula errores de redondeo."""
        if k >= self.n_objetivo:
            return self.epsilon_min
        fraccion = k / self.n_objetivo                     # de 0 a 1 a lo largo del decaimiento
        if self.tipo == "lineal":
            # recta de epsilon_max a epsilon_min
            return self.epsilon_max - (self.epsilon_max - self.epsilon_min) * fraccion
        # geométrica: multiplica por la misma razón r en cada paso -> eps_max * r^k,
        # con r elegido para que en n_objetivo pasos llegue justo a epsilon_min
        return self.epsilon_max * (self.epsilon_min / self.epsilon_max) ** fraccion

    def step(self) -> None:
        """Avanza una unidad (episodio o paso) y actualiza epsilon."""
        self.k += 1
        self.epsilon = self.valor_en(self.k)

    def reset(self) -> None:
        """Vuelve al principio del decaimiento (epsilon = epsilon_max)."""
        self.k = 0
        self.epsilon = self.valor_en(0)

    # ------------------------------------------------------------------ decisiones
    def random_action(self) -> bool:
        """True con probabilidad epsilon: toca explorar."""
        return bool(self.rng.random() < self.epsilon)

    def elegir_accion(self, q_valores) -> int:
        """Acción epsilon-greedy a partir de los valores Q del estado actual.

        Con probabilidad epsilon devuelve una acción al azar; si no, la de mayor Q.
        Si varias acciones empatan en el máximo (p. ej. una tabla Q recién creada, toda a ceros),
        se elige al azar entre ellas: np.argmax devolvería siempre la primera (la acción 0),
        y el agente tendería a repetir esa acción sin motivo.
        """
        q_valores = np.asarray(q_valores, dtype=float)
        if self.random_action():
            return int(self.rng.integers(len(q_valores)))
        return self.accion_voraz(q_valores)

    def accion_voraz(self, q_valores) -> int:
        """Acción de mayor Q (epsilon = 0), con desempate aleatorio. Es la que se usa en evaluación."""
        q_valores = np.asarray(q_valores, dtype=float)
        mejores = np.flatnonzero(q_valores == q_valores.max())
        return int(self.rng.choice(mejores))

    def __repr__(self) -> str:
        return (f"EpsilonGreedy(tipo={self.tipo}, epsilon={self.epsilon:.3f}, k={self.k}, "
                f"{self.epsilon_max}->{self.epsilon_min} en {self.n_objetivo} de {self.total})")
