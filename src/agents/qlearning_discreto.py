"""Q-learning tabular con discretización del vector de características.

Sigue la estructura de QLearningD de la práctica (qlearning_2_partA): una clase con discretizar,
actualizar, train, test, save_model y read_model. Diferencias respecto a la práctica:
  * Solo 'terminated' anula el valor futuro: si el episodio se corta por tiempo ('truncated'), el
    estado siguiente sigue valiendo algo y se usa max Q(s') (la práctica hacía done = terminated or truncated).
  * Desempate aleatorio entre acciones con el mismo Q (np.argmax elegiría siempre la acción 0).
  * Todo el azar sale de semillas (salidas del coche, exploración y desempates): es reproducible.
  * Parámetros en un YAML (configs/qlearning.yaml), no escritos en el código.
  * Tabla Q como array de numpy de tamaño fijo (no un defaultdict): se guarda en un .npz y permite
    contar qué estados se han visitado.
  * El test usa la evaluación común (src/evaluacion.py), igual que los demás agentes.
"""
import os

import numpy as np
from tqdm import tqdm

from src.envs.tramo_wrapper import NOMBRES_CARACTERISTICAS
from src.evaluacion import evaluar
from src.utils.epsilon_greedy import EpsilonGreedy


class QLearningD:
    def __init__(self, environment, params: dict, seed: int = 0):
        """
        :param environment: TramoWrapper con observacion="caracteristicas".
        :param params: diccionario con las secciones de configs/qlearning.yaml
                       (hiperparametros, discretizacion, test_en_linea).
        :param seed: semilla del entrenamiento.
        """
        self.env = environment
        self.n_acciones = environment.action_space.n
        self.seed = seed
        h = params["hiperparametros"]
        self.alpha = h["alpha"]
        self.gamma = h["gamma"]
        self.epsilon_max = h["epsilon_max"]
        self.epsilon_min = h["epsilon_min"]
        self.epsilon_porcentaje = h["epsilon_porcentaje"]
        self.epsilon_tipo = h["epsilon_tipo"]
        t = params["test_en_linea"]
        self.test_cada = t["test_cada"]
        self.episodios_test = t["episodios_test"]
        self.semilla_test = t["semilla_test"]

        # Cortes de cada característica: n intervalos -> n-1 cortes repartidos por igual en su rango
        d = params["discretizacion"]
        n = d["intervalos"]
        self.cortes = [np.linspace(*d["rangos"][nombre], n - 1) for nombre in NOMBRES_CARACTERISTICAS]
        forma = tuple(len(c) + 1 for c in self.cortes)              # (7, 7, 7, 7)
        self.q = np.zeros(forma + (self.n_acciones,))               # Q(s, a), empieza a ceros
        self.visitas = np.zeros(forma, dtype=np.int64)              # veces que se ha pasado por cada estado
        self._voraz = EpsilonGreedy(0.0, 0.0, total=1, seed=seed)   # solo para desempatar en el test

    # ------------------------------------------------------------------ discretización
    def discretizar(self, observacion) -> tuple:
        """[lateral, error_rumbo, velocidad, curvatura] -> tupla de índices de intervalo, p. ej. (3, 2, 4, 3)."""
        return tuple(int(np.digitize(x, c)) for x, c in zip(observacion, self.cortes))

    # ------------------------------------------------------------------ actualización
    def actualizar(self, estado, accion, recompensa, estado_siguiente, terminated: bool) -> None:
        """Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]

        Si el episodio ha TERMINADO (meta, fuera de pista...) no hay futuro: el objetivo es solo r.
        Si solo se ha truncado por tiempo, el futuro existe y se usa max Q(s').
        """
        if terminated:
            objetivo = recompensa
        else:
            objetivo = recompensa + self.gamma * np.max(self.q[estado_siguiente])
        self.q[estado][accion] += self.alpha * (objetivo - self.q[estado][accion])

    # ------------------------------------------------------------------ entrenamiento
    def train(self, total_episodes: int, barra: bool = True, intermedios: str | None = None) -> list[dict]:
        """Entrena y devuelve el historial: una fila por episodio (más el test en línea cada N).
        barra=False quita la barra de progreso (para lanzar muchos entrenamientos en paralelo).
        intermedios: carpeta donde guardar la tabla en cada test en línea (para elegir luego la mejor)."""
        epsilon_greedy = EpsilonGreedy(self.epsilon_max, self.epsilon_min, total=total_episodes,
                                       percentage_target=self.epsilon_porcentaje,
                                       tipo=self.epsilon_tipo, seed=self.seed)
        historial = []
        test = {"test_retorno": np.nan, "test_exito": np.nan}
        pbar = tqdm(range(total_episodes), desc="Q-learning train", disable=not barra)
        for episodio in pbar:
            # Semilla propia por episodio: salidas distintas, reproducibles y nunca las de test
            obs, info = self.env.reset(seed=1_000_000 * (self.seed + 1) + episodio)
            estado = self.discretizar(obs)
            while True:
                accion = epsilon_greedy.elegir_accion(self.q[estado])     # explora o explota
                obs, recompensa, terminated, truncated, info = self.env.step(accion)
                estado_siguiente = self.discretizar(obs)
                self.actualizar(estado, accion, recompensa, estado_siguiente, terminated)
                self.visitas[estado] += 1
                estado = estado_siguiente
                if terminated or truncated:
                    break

            fila = {"episodio": episodio, "epsilon": epsilon_greedy.epsilon, "retorno": info["retorno"],
                    "llega_meta": info["llega_meta"], "motivo_fin": info["motivo_fin"],
                    "pasos": info["pasos"], "casillas_pisadas": info["casillas_pisadas"]}
            # Test en línea: unos episodios voraces para la curva de aprendizaje
            if (episodio + 1) % self.test_cada == 0:
                filas = evaluar(self.env, self.politica_voraz, self.episodios_test, self.semilla_test)
                test = {"test_retorno": float(np.mean([f["retorno"] for f in filas])),
                        "test_exito": float(np.mean([f["llega_meta"] for f in filas]))}
                fila.update(test)
                if intermedios:
                    self.save_model(os.path.join(intermedios, f"ep{episodio}.npz"))
            historial.append(fila)
            epsilon_greedy.step()                                       # baja epsilon (por episodio)
            pbar.set_postfix(epsilon=f"{fila['epsilon']:.2f}", retorno=f"{fila['retorno']:.0f}",
                             test=f"{test['test_retorno']:.0f}", exito_test=f"{test['test_exito']:.0%}")
        return historial

    # ------------------------------------------------------------------ test
    def politica_voraz(self, observacion) -> int:
        """La acción de mayor Q (sin explorar). Es la política que se evalúa."""
        return self._voraz.accion_voraz(self.q[self.discretizar(observacion)])

    def test(self, total_episodes: int, semilla_inicial: int) -> list[dict]:
        """Evaluación voraz con la evaluación común (ninguna actualización de Q)."""
        self._voraz = EpsilonGreedy(0.0, 0.0, total=1, seed=self.seed)   # desempates reproducibles
        return evaluar(self.env, self.politica_voraz, total_episodes, semilla_inicial)

    # ------------------------------------------------------------------ guardar / cargar
    def save_model(self, filename: str) -> None:
        np.savez(filename, q=self.q, visitas=self.visitas)

    def read_model(self, filename: str) -> None:
        datos = np.load(filename)
        if datos["q"].shape != self.q.shape:
            raise ValueError(f"La tabla guardada tiene forma {datos['q'].shape} y la configuración "
                             f"espera {self.q.shape}: usa el mismo YAML con el que se entrenó.")
        self.q, self.visitas = datos["q"], datos["visitas"]

    def estados_visitados(self) -> tuple[int, int]:
        """(estados por los que ha pasado alguna vez, estados totales)."""
        return int(np.count_nonzero(self.visitas)), int(self.visitas.size)
