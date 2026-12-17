"""DQN (Mnih et al., 2015) y Double DQN (van Hasselt et al., 2016), escritos con PyTorch.

Misma estructura que nuestro Q-learning (y que la práctica de DQN de clase): una clase con train, test,
save_model y read_model. Sirve para los tres DQN del proyecto, cambiando solo la configuración:
  * DQN-MLP: observación "caracteristicas" + red "mlp"   (configs/dqn_mlp.yaml)
  * DQN:     observación "imagen" + red "cnn"            (configs/dqn.yaml)
  * Double DQN: cualquiera de los dos con double: true   (solo cambia el cálculo del objetivo)

Diferencias con Q-learning tabular:
  * Q(s, ·) es una red neuronal (no hay tabla ni discretización): ver src/agents/redes.py.
  * Se aprende de lotes al azar de un replay buffer (src/agents/replay_buffer.py), no del último paso.
  * El objetivo r + gamma * max Q(s', ·) se calcula con una RED OBJETIVO, copia de la red online que
    solo se actualiza cada 'objetivo_cada' pasos (si no, el objetivo se mueve con cada actualización).
  * Todo se cuenta en PASOS (presupuesto, epsilon, red objetivo, test en línea), no en episodios.
Diferencias con la práctica de clase (sklearn MLPRegressor): PyTorch, CNN para imágenes, GPU,
pérdida de Huber, recorte del gradiente, distinción terminated/truncated y Double DQN.
"""
import copy
import os

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from src.agents.redes import crear_red
from src.agents.replay_buffer import ReplayBuffer
from src.evaluacion import evaluar
from src.utils.epsilon_greedy import EpsilonGreedy
from src.utils.semillas import fijar_semillas


class DQN:
    def __init__(self, environment, params: dict, seed: int = 0):
        """
        :param environment: TramoWrapper (observación "caracteristicas" o "imagen", según la red).
        :param params: diccionario con las secciones de configs/dqn*.yaml
                       (hiperparametros, red, test_en_linea, dispositivo).
        :param seed: semilla del entrenamiento (pesos iniciales, exploración, lotes y salidas del coche).
        """
        fijar_semillas(seed)
        self.env = environment
        self.seed = seed
        self.n_acciones = environment.action_space.n
        h = params["hiperparametros"]
        self.lr = h["lr"]
        self.gamma = h["gamma"]
        self.tamano_lote = h["tamano_lote"]
        self.aprender_desde = h["aprender_desde"]       # pasos al azar antes de empezar a entrenar
        self.entrenar_cada = h["entrenar_cada"]         # una actualización de la red cada N pasos
        self.objetivo_cada = h["objetivo_cada"]         # copiar online -> objetivo cada N pasos
        self.max_norma_gradiente = h["max_norma_gradiente"]
        self.double = h["double"]
        self.epsilon_max, self.epsilon_min = h["epsilon_max"], h["epsilon_min"]
        self.epsilon_porcentaje, self.epsilon_tipo = h["epsilon_porcentaje"], h["epsilon_tipo"]
        t = params["test_en_linea"]
        self.test_cada = t["test_cada_pasos"]
        self.episodios_test = t["episodios_test"]
        self.semilla_test = t["semilla_test"]

        # Dispositivo: la CNN va mucho más rápida en GPU; el MLP (4 entradas) va igual o mejor en CPU
        dispositivo = params.get("dispositivo", "auto")
        if dispositivo == "auto":
            dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.dispositivo = torch.device(dispositivo)

        forma = environment.observation_space.shape
        self.online = crear_red(params["red"], forma, self.n_acciones).to(self.dispositivo)
        self.objetivo = copy.deepcopy(self.online)              # red objetivo: copia congelada
        self.objetivo.requires_grad_(False)
        self.optimizador = torch.optim.Adam(self.online.parameters(), lr=self.lr)
        self.perdida = nn.SmoothL1Loss()                        # pérdida de Huber
        self.capacidad_buffer = h["buffer"]
        self.buffer = None              # se crea al entrenar (con imágenes ocupa GB: no hace falta para testear)
        self.rng = np.random.default_rng(seed)                  # acciones al azar al explorar

    # ------------------------------------------------------------------ red
    def _tensor(self, x) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x), device=self.dispositivo)

    @torch.no_grad()
    def valores_q(self, observacion) -> np.ndarray:
        """Q(s, ·) de la red online para una observación: un valor por acción."""
        return self.online(self._tensor(observacion)[None]).squeeze(0).cpu().numpy()

    def actualizar(self) -> tuple[float, float]:
        """Una actualización de la red online con un lote al azar del buffer. Devuelve (pérdida, Q medio)."""
        obs, acciones, recompensas, obs_sig, terminados = (self._tensor(x) for x in self.buffer.muestrear(self.tamano_lote))
        q = self.online(obs).gather(1, acciones[:, None]).squeeze(1)          # Q(s, a) de las acciones tomadas
        with torch.no_grad():
            if self.double:
                # Double DQN: la red ONLINE elige la mejor acción en s' y la red OBJETIVO dice cuánto vale
                mejores = self.online(obs_sig).argmax(dim=1, keepdim=True)
                q_sig = self.objetivo(obs_sig).gather(1, mejores).squeeze(1)
            else:
                # DQN: la red objetivo elige Y evalúa (max) -> tiende a sobreestimar
                q_sig = self.objetivo(obs_sig).max(dim=1).values
            # Si el episodio TERMINÓ no hay futuro; si solo se truncó por tiempo, sí (como en Q-learning)
            y = recompensas + self.gamma * (1.0 - terminados) * q_sig
        perdida = self.perdida(q, y)
        self.optimizador.zero_grad()
        perdida.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.max_norma_gradiente)   # evita pasos enormes
        self.optimizador.step()
        return float(perdida.item()), float(q.mean().item())

    # ------------------------------------------------------------------ entrenamiento
    def train(self, total_pasos: int, barra: bool = True, intermedios: str | None = None) -> list[dict]:
        """Entrena durante 'total_pasos' pasos (acaba el episodio en curso) y devuelve el historial:
        una fila por episodio, con el test en línea en la fila del episodio en que toca.
        intermedios: carpeta donde guardar la red en cada test en línea (para elegir luego la mejor)."""
        epsilon = EpsilonGreedy(self.epsilon_max, self.epsilon_min, total=total_pasos,
                                percentage_target=self.epsilon_porcentaje, tipo=self.epsilon_tipo, seed=self.seed)
        espacio = self.env.observation_space
        self.buffer = ReplayBuffer(self.capacidad_buffer, espacio.shape, espacio.dtype, seed=self.seed)
        historial, paso, episodio, proximo_test = [], 0, 0, self.test_cada
        test = {"test_retorno": np.nan, "test_exito": np.nan}
        pbar = tqdm(total=total_pasos, desc="DQN train", disable=not barra)
        while paso < total_pasos:
            # Semilla propia por episodio: salidas distintas, reproducibles y nunca las de test
            obs, info = self.env.reset(seed=1_000_000 * (self.seed + 1) + episodio)
            perdidas, qs = [], []
            while True:
                # epsilon-greedy: al azar mientras se llena el buffer y, después, con probabilidad epsilon
                if paso < self.aprender_desde or epsilon.random_action():
                    accion = int(self.rng.integers(self.n_acciones))
                else:
                    accion = int(np.argmax(self.valores_q(obs)))
                obs_sig, recompensa, terminated, truncated, info = self.env.step(accion)
                self.buffer.guardar(obs, accion, recompensa, obs_sig, terminated)
                obs = obs_sig
                paso += 1
                epsilon.step()                                               # epsilon baja por PASO
                if paso >= self.aprender_desde and paso % self.entrenar_cada == 0:
                    perdida, q_medio = self.actualizar()
                    perdidas.append(perdida)
                    qs.append(q_medio)
                if paso % self.objetivo_cada == 0:
                    self.objetivo.load_state_dict(self.online.state_dict())  # online -> objetivo
                if terminated or truncated:
                    break

            fila = {"episodio": episodio, "paso": paso, "epsilon": epsilon.epsilon, "retorno": info["retorno"],
                    "llega_meta": info["llega_meta"], "motivo_fin": info["motivo_fin"], "pasos": info["pasos"],
                    "casillas_pisadas": info["casillas_pisadas"],
                    "perdida": float(np.mean(perdidas)) if perdidas else np.nan,
                    "q_medio": float(np.mean(qs)) if qs else np.nan}
            # Test en línea cada 'test_cada' pasos (al acabar el episodio en que se cruza la marca)
            if paso >= proximo_test:
                test = self.test_en_linea()
                fila.update(test)
                proximo_test += self.test_cada
                if intermedios:
                    self.save_model(os.path.join(intermedios, f"ep{episodio}.pt"))
            historial.append(fila)
            pbar.update(info["pasos"])
            pbar.set_postfix(eps=f"{epsilon.epsilon:.2f}", ret=f"{fila['retorno']:.0f}",
                             test=f"{test['test_retorno']:.0f}", exito_test=f"{test['test_exito']:.0%}")
            episodio += 1
        pbar.close()
        return historial

    # ------------------------------------------------------------------ test
    def politica_voraz(self, observacion) -> int:
        """La acción de mayor Q (sin explorar). Es la política que se evalúa."""
        q = self.valores_q(observacion)
        accion = int(np.argmax(q))
        self._q_elegida = float(q[accion])          # para medir la sobreestimación (ver test)
        return accion

    def test(self, total_episodes: int, semilla_inicial: int) -> tuple[list[dict], dict]:
        """Evaluación voraz con la evaluación común (sin explorar ni aprender).

        Además mide la SOBREESTIMACIÓN: en cada paso compara el Q que la red predice para la acción
        elegida con el retorno descontado que de verdad se obtuvo desde ese paso hasta el final.
        Devuelve (filas de evaluar, {"q_predicho": ..., "retorno_real": ..., "sobreestimacion": ...}).
        """
        pares = {}                                  # episodio -> lista de (Q predicho, recompensa)

        def al_paso(i, recompensa, fin):
            pares.setdefault(i, []).append((self._q_elegida, recompensa))

        filas = evaluar(self.env, self.politica_voraz, total_episodes, semilla_inicial, al_paso=al_paso)
        q_pred, g_real = [], []
        for i, fila in enumerate(filas):
            if fila["motivo_fin"] == "tiempo":      # truncado: falta el futuro, el retorno real no es completo
                continue
            g = 0.0
            for q, r in reversed(pares[i]):         # retorno descontado desde cada paso: G_t = r_t + gamma G_t+1
                g = r + self.gamma * g
                q_pred.append(q)
                g_real.append(g)
        sobre = {"q_predicho": float(np.mean(q_pred)) if q_pred else np.nan,
                 "retorno_real": float(np.mean(g_real)) if g_real else np.nan}
        sobre["sobreestimacion"] = sobre["q_predicho"] - sobre["retorno_real"]
        return filas, sobre

    def test_en_linea(self) -> dict:
        filas, sobre = self.test(self.episodios_test, self.semilla_test)
        return {"test_retorno": float(np.mean([f["retorno"] for f in filas])),
                "test_exito": float(np.mean([f["llega_meta"] for f in filas])),
                "test_q_predicho": sobre["q_predicho"], "test_retorno_real": sobre["retorno_real"]}

    # ------------------------------------------------------------------ guardar / cargar
    def save_model(self, filename: str) -> None:
        torch.save(self.online.state_dict(), filename)

    def read_model(self, filename: str) -> None:
        self.online.load_state_dict(torch.load(filename, map_location=self.dispositivo))
        self.objetivo.load_state_dict(self.online.state_dict())
