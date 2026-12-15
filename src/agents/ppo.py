"""PPO (Schulman et al., 2017, "Proximal Policy Optimization Algorithms"), escrito con PyTorch.

Misma estructura que nuestros Q-learning y DQN: una clase con train, test, save_model y read_model.

Diferencias con DQN:
  * Aprende una POLÍTICA (probabilidad de cada acción) y un valor V(s), no valores Q.
    La red tiene un cuerpo común (la CNN de DQN, o un MLP) y dos cabezas: política (5) y valor (1).
  * Explora sorteando la acción según sus probabilidades (no hay epsilon). En el test, la más probable.
  * No hay replay buffer ni red objetivo: juega 'pasos_por_entorno' pasos en 'n_entornos' entornos a la
    vez (un proceso cada uno), aprende de esa tanda durante unas épocas y la tira (aprende "en política").
  * Ventaja con GAE (Schulman et al., 2016): cuánto mejor fue la acción que lo esperado por V(s).
  * Pérdida recortada: la nueva política no puede alejarse mucho de la que jugó (ratio en [1-clip, 1+clip]).
  * Para aprender, la recompensa se divide entre 'escala_recompensa' (100). Nuestros retornos son de ~1000
    (en Atari se recortan a +-1): sin escalar, la pérdida del valor es enorme, domina el gradiente común
    (recortado a 0,5) y la política apenas aprende (comprobado: 0 % de éxito en 400k pasos sin escalar,
    80-100 % escalando). Solo afecta al aprendizaje: retornos y métricas se miden en la escala original.
Hiperparámetros por defecto: los de PPO en Atari (tabla 5 del artículo; también los de las
implementaciones de referencia, p. ej. CleanRL / RL Zoo), que usan la misma CNN e imágenes 84x84x4.
"""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from tqdm import tqdm

from src.evaluacion import evaluar
from src.utils.semillas import fijar_semillas


def _capa(capa: nn.Module, ganancia: float = np.sqrt(2)) -> nn.Module:
    """Inicialización ortogonal, la habitual en PPO (detalle de las implementaciones de referencia)."""
    nn.init.orthogonal_(capa.weight, ganancia)
    nn.init.zeros_(capa.bias)
    return capa


class ActorCritico(nn.Module):
    """Cuerpo común + cabeza de política (logits de las 5 acciones) + cabeza de valor V(s)."""

    def __init__(self, config_red: dict, forma_observacion: tuple, n_acciones: int):
        super().__init__()
        self.tipo = config_red["tipo"]
        if self.tipo == "cnn":                                    # la CNN de DQN (Mnih et al., 2015)
            self.cuerpo = nn.Sequential(
                _capa(nn.Conv2d(forma_observacion[0], 32, 8, stride=4)), nn.ReLU(),
                _capa(nn.Conv2d(32, 64, 4, stride=2)), nn.ReLU(),
                _capa(nn.Conv2d(64, 64, 3, stride=1)), nn.ReLU(), nn.Flatten(),
                _capa(nn.Linear(64 * 7 * 7, 512)), nn.ReLU())
            salida = 512
        else:                                                     # MLP sobre las 4 características
            escala = torch.as_tensor(config_red.get("escala", [1.0] * forma_observacion[0]), dtype=torch.float32)
            self.register_buffer("escala", escala)
            self.limite = config_red.get("limite")
            capas, anterior = [], forma_observacion[0]
            for n in config_red["ocultas"]:
                capas += [_capa(nn.Linear(anterior, n)), nn.Tanh()]
                anterior = n
            self.cuerpo = nn.Sequential(*capas)
            salida = anterior
        self.politica = _capa(nn.Linear(salida, n_acciones), 0.01)   # al principio, casi uniforme
        self.valor = _capa(nn.Linear(salida, 1), 1.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.tipo == "cnn":
            x = x.float() / 255.0
        else:
            x = x.float() / self.escala
            if self.limite is not None:
                x = x.clamp(-self.limite, self.limite)            # ver redes.py: evita extrapolar fuera de pista
        h = self.cuerpo(x)
        return self.politica(h), self.valor(h).squeeze(-1)


class PPO:
    def __init__(self, environment, params: dict, seed: int = 0, crear_entorno=None):
        """
        :param environment: un TramoWrapper (para el test).
        :param params: secciones de configs/ppo.yaml (hiperparametros, red, test_en_linea, dispositivo).
        :param seed: semilla del entrenamiento (pesos iniciales, sorteo de acciones y salidas del coche).
        :param crear_entorno: función sin argumentos que crea un TramoWrapper (solo para entrenar: se
                              lanza una copia por proceso).
        """
        fijar_semillas(seed)
        self.env = environment
        self.crear_entorno = crear_entorno
        self.seed = seed
        self.n_acciones = environment.action_space.n
        h = params["hiperparametros"]
        self.n_entornos = h["n_entornos"]
        self.pasos_por_entorno = h["pasos_por_entorno"]
        self.epocas = h["epocas"]
        self.tamano_lote = h["tamano_lote"]
        self.lr = h["lr"]
        self.recocido = h["recocido"]                     # lr y clip bajan linealmente hasta 0
        self.gamma = h["gamma"]
        self.lambda_gae = h["lambda_gae"]
        self.clip = h["clip"]
        self.coef_entropia = h["coef_entropia"]
        self.coef_valor = h["coef_valor"]
        self.max_norma_gradiente = h["max_norma_gradiente"]
        self.escala_recompensa = h["escala_recompensa"]
        t = params["test_en_linea"]
        self.test_cada = t["test_cada_pasos"]
        self.episodios_test = t["episodios_test"]
        self.semilla_test = t["semilla_test"]

        dispositivo = params.get("dispositivo", "auto")
        if dispositivo == "auto":
            dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.dispositivo = torch.device(dispositivo)
        self.forma = environment.observation_space.shape
        self.dtype_obs = environment.observation_space.dtype
        self.red = ActorCritico(params["red"], self.forma, self.n_acciones).to(self.dispositivo)
        self.optimizador = torch.optim.Adam(self.red.parameters(), lr=self.lr, eps=1e-5)

    def _tensor(self, x) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x), device=self.dispositivo)

    # ------------------------------------------------------------------ entrenamiento
    def train(self, total_pasos: int, barra: bool = True) -> list[dict]:
        """Entrena 'total_pasos' pasos (sumando los de todos los entornos) y devuelve el historial:
        una fila por episodio terminado, con el test en línea en la fila en que toca."""
        import gymnasium as gym
        n, T = self.n_entornos, self.pasos_por_entorno
        envs = gym.vector.AsyncVectorEnv([self.crear_entorno] * n,
                                         autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
        # Semilla propia por entorno: salidas distintas, reproducibles y nunca las de validación ni test.
        # Los reset automáticos siguientes continúan el generador de cada entorno.
        obs, _ = envs.reset(seed=[1_000_000 * (self.seed + 1) + i for i in range(n)])
        rng = torch.Generator(device="cpu").manual_seed(self.seed)

        b_obs = np.zeros((T, n, *self.forma), dtype=self.dtype_obs)
        b_acc = torch.zeros((T, n), dtype=torch.long)
        b_logp = torch.zeros((T, n))
        b_val = torch.zeros((T, n))
        b_rec = torch.zeros((T, n))
        b_fin = torch.zeros((T, n))

        actualizaciones = int(np.ceil(total_pasos / (n * T)))
        historial, paso, episodio, proximo_test = [], 0, 0, self.test_cada
        test = {"test_retorno": np.nan, "test_exito": np.nan}
        pbar = tqdm(total=actualizaciones * n * T, desc="PPO train", disable=not barra)
        for k in range(actualizaciones):
            fraccion = 1.0 - k / actualizaciones if self.recocido else 1.0
            for g in self.optimizador.param_groups:
                g["lr"] = self.lr * fraccion
            clip = self.clip * fraccion

            # --- 1) jugar T pasos en los n entornos con la política actual
            for t in range(T):
                b_obs[t] = obs
                with torch.no_grad():
                    logits, valor = self.red(self._tensor(obs))
                    accion = Categorical(logits=logits).sample()
                    b_logp[t] = Categorical(logits=logits).log_prob(accion).cpu()
                b_val[t] = valor.cpu()
                b_acc[t] = accion.cpu()
                obs, recompensa, terminated, truncated, info = envs.step(accion.cpu().numpy())
                recompensa = recompensa.astype(np.float32) / self.escala_recompensa   # ver docstring
                # Si se cortó por TIEMPO, el futuro existe: se suma gamma * V(estado final) (como en DQN)
                cortados = truncated & ~terminated
                if cortados.any():
                    with torch.no_grad():
                        _, v_final = self.red(self._tensor(np.stack(info["final_obs"][cortados])))
                    recompensa[cortados] += self.gamma * v_final.cpu().numpy()
                b_rec[t] = torch.as_tensor(recompensa)
                b_fin[t] = torch.as_tensor((terminated | truncated).astype(np.float32))
                paso += n
                if "_final_info" in info:
                    fi = info["final_info"]
                    for i in np.flatnonzero(info["_final_info"]):
                        historial.append({"episodio": episodio, "paso": paso, "retorno": float(fi["retorno"][i]),
                                          "llega_meta": bool(fi["llega_meta"][i]), "motivo_fin": fi["motivo_fin"][i],
                                          "pasos": int(fi["pasos"][i]),
                                          "casillas_pisadas": int(fi["casillas_pisadas"][i])})
                        episodio += 1

            # --- 2) ventaja con GAE (de atrás hacia delante)
            with torch.no_grad():
                _, v_siguiente = self.red(self._tensor(obs))
            v_siguiente = v_siguiente.cpu()
            ventajas = torch.zeros((T, n))
            acumulada = torch.zeros(n)
            for t in reversed(range(T)):
                sigue = 1.0 - b_fin[t]
                v_sig = v_siguiente if t == T - 1 else b_val[t + 1]
                delta = b_rec[t] + self.gamma * v_sig * sigue - b_val[t]
                acumulada = delta + self.gamma * self.lambda_gae * sigue * acumulada
                ventajas[t] = acumulada
            objetivos_v = ventajas + b_val

            # --- 3) aprender de la tanda: varias épocas en minilotes, con la pérdida recortada
            f_obs = b_obs.reshape(n * T, *self.forma)
            f_acc, f_logp = b_acc.reshape(-1), b_logp.reshape(-1)
            f_ven, f_obj = ventajas.reshape(-1), objetivos_v.reshape(-1)
            for _ in range(self.epocas):
                orden = torch.randperm(n * T, generator=rng)
                for ini in range(0, n * T, self.tamano_lote):
                    idx = orden[ini:ini + self.tamano_lote]
                    logits, valor = self.red(self._tensor(f_obs[idx.numpy()]))
                    dist = Categorical(logits=logits)
                    logp = dist.log_prob(f_acc[idx].to(self.dispositivo))
                    ratio = torch.exp(logp - f_logp[idx].to(self.dispositivo))
                    ven = f_ven[idx].to(self.dispositivo)
                    ven = (ven - ven.mean()) / (ven.std() + 1e-8)          # ventajas normalizadas
                    perdida_politica = -torch.min(ratio * ven, ratio.clamp(1 - clip, 1 + clip) * ven).mean()
                    perdida_valor = 0.5 * ((valor - f_obj[idx].to(self.dispositivo)) ** 2).mean()
                    entropia = dist.entropy().mean()
                    perdida = perdida_politica + self.coef_valor * perdida_valor - self.coef_entropia * entropia
                    self.optimizador.zero_grad()
                    perdida.backward()
                    nn.utils.clip_grad_norm_(self.red.parameters(), self.max_norma_gradiente)
                    self.optimizador.step()

            # --- 4) test en línea cada 'test_cada' pasos (en la fila del último episodio terminado)
            if paso >= proximo_test and historial:
                test = self.test_en_linea()
                historial[-1].update(test)
                proximo_test += self.test_cada
            if historial:
                historial[-1].setdefault("entropia", float(entropia.detach()))
            pbar.update(n * T)
            ultimos = historial[-20:]
            pbar.set_postfix(ret=f"{np.mean([f['retorno'] for f in ultimos]) if ultimos else np.nan:.0f}",
                             ent=f"{float(entropia.detach()):.2f}", test=f"{test['test_retorno']:.0f}",
                             exito_test=f"{test['test_exito']:.0%}")
        pbar.close()
        envs.close()
        return historial

    # ------------------------------------------------------------------ test
    @torch.no_grad()
    def politica_voraz(self, observacion) -> int:
        """La acción más probable (sin sortear). Es la política que se evalúa."""
        logits, _ = self.red(self._tensor(observacion)[None])
        return int(logits.argmax(dim=1).item())

    def test(self, total_episodes: int, semilla_inicial: int) -> list[dict]:
        return evaluar(self.env, self.politica_voraz, total_episodes, semilla_inicial)

    def test_en_linea(self) -> dict:
        filas = self.test(self.episodios_test, self.semilla_test)
        return {"test_retorno": float(np.mean([f["retorno"] for f in filas])),
                "test_exito": float(np.mean([f["llega_meta"] for f in filas]))}

    # ------------------------------------------------------------------ guardar / cargar
    def save_model(self, filename: str) -> None:
        torch.save(self.red.state_dict(), filename)

    def read_model(self, filename: str) -> None:
        self.red.load_state_dict(torch.load(filename, map_location=self.dispositivo))
