"""Wrapper de CarRacing-v3 para nuestro tramo.

Envuelve el entorno CarRacing-v3 de Gymnasium (física, circuito y acciones discretas son suyos) y
define encima NUESTRO problema:

  * Tramo: el coche aparece, parado, en la casilla K (inicio) del circuito de una semilla fija y
    la meta es la casilla M. Todo se lee de configs/tramo.yaml.
  * Salida variable: en cada episodio el coche aparece algo desplazado y girado al azar (según la
    semilla del reset), para que el test voraz no repita siempre el mismo recorrido.
  * Recompensa propia (por frame): -0.1 por tiempo, +10 por casilla nueva del tramo, -2 por frame
    con las 4 ruedas fuera de la pista, -100 y fin tras 1,5 s seguidos fuera (o al salir del mapa)
    y +300 al llegar a la meta habiendo pisado al menos el 90 % de las casillas del tramo.
  * Frame-skip: cada acción del agente se repite 4 frames; la recompensa del paso es la suma.
  * Dos observaciones posibles:
      - "imagen": 4 imágenes 84x84 en gris apiladas (uint8), para DQN / Double DQN.
      - "caracteristicas": vector [desplazamiento lateral, error de rumbo, velocidad, curvatura],
        para Q-learning discretizado. En este modo no se dibuja la imagen (unas 100 veces más rápido).

Uso:
    from src.envs.tramo_wrapper import cargar_config, crear_entorno
    env = crear_entorno(cargar_config(), observacion="imagen")
    obs, info = env.reset()
    obs, recompensa, terminated, truncated, info = env.step(accion)
"""
from collections import deque

import cv2
import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces
from gymnasium.envs.box2d.car_dynamics import Car
from gymnasium.envs.box2d.car_racing import PLAYFIELD, STATE_H, STATE_W, TRACK_WIDTH, CarRacing

FPS = 50                      # frames por segundo de CarRacing
OBSERVACIONES = ("imagen", "caracteristicas")
NOMBRES_CARACTERISTICAS = ("lateral", "error_rumbo", "velocidad", "curvatura")


def cargar_config(ruta: str = "configs/tramo.yaml") -> dict:
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def crear_entorno(config: dict, observacion: str = "imagen", render_mode: str | None = None,
                  optimizar_render: bool = True) -> "TramoWrapper":
    """Crea CarRacing-v3 en modo discreto y lo envuelve con nuestro tramo.

    Se crea la clase CarRacing directamente (no con gym.make) para que no lleve el límite de
    1000 frames de Gymnasium: el truncamiento lo controla el wrapper (episodio.max_pasos).
    """
    base = CarRacing(continuous=False, render_mode=render_mode)
    return TramoWrapper(base, config, observacion, optimizar_render)


class TramoWrapper(gym.Wrapper):
    def __init__(self, env: CarRacing, config: dict, observacion: str = "imagen",
                 optimizar_render: bool = True):
        super().__init__(env)
        if observacion not in OBSERVACIONES:
            raise ValueError(f"observacion debe ser una de {OBSERVACIONES}")
        self.observacion = observacion
        self.base = env.unwrapped

        # --- tramo
        self.semilla = config["circuito"]["semilla"]
        self.inicio = config["circuito"]["inicio"]
        self.meta = config["circuito"]["meta"]
        if not self.inicio < self.meta:
            raise ValueError("La casilla de inicio debe ser menor que la de meta")
        self.n_tramo = self.meta - self.inicio + 1
        # --- recompensa
        r = config["recompensa"]
        self.r_frame = r["por_frame"]
        self.r_casilla = r["por_casilla_nueva"]
        self.r_fuera = r["por_frame_fuera"]
        self.r_salida = r["por_salida"]
        self.r_meta = r["por_meta"]
        # --- fin de episodio
        e = config["episodio"]
        self.frames_fuera_max = e["frames_fuera_max"] # 1,5 s seguidos fuera de la pista -> fin (opción mixta C).
        self.minimo_meta = int(np.ceil(e["porcentaje_meta"] * self.n_tramo))
        self.max_pasos = e["max_pasos"]
        # --- observación
        o = config["observacion"]
        self.frame_skip = o["frame_skip"]
        self.tam_imagen = o["tam_imagen"]
        self.frames_apilados = o["frames_apilados"]
        self.casillas_vista = o["casillas_vista"]
        # --- variación de la salida (si no está en el YAML, el coche sale siempre centrado)
        s = config.get("salida", {})
        self.lateral_max = s.get("lateral_max", 0.0)
        self.giro_max = np.radians(s.get("giro_max_grados", 0.0))
        self.rng_salida = np.random.default_rng()

        if observacion == "imagen":
            self.observation_space = spaces.Box(0, 255, (self.frames_apilados, self.tam_imagen,
                                                         self.tam_imagen), dtype=np.uint8)
        else:
            self.observation_space = spaces.Box(-np.inf, np.inf, (len(NOMBRES_CARACTERISTICAS),),
                                                dtype=np.float32)
        self.action_space = env.action_space            # Discrete(5): nada, dcha, izda, gas, freno

        # Dibujar la imagen de 96x96 es el ~99 % del coste de un frame. CarRacing la dibuja en
        # CADA frame, pero solo necesitamos la del último frame de cada paso (y ninguna en el modo
        # características). Sustituimos su dibujo interno por una imagen vacía y la dibujamos
        # nosotros solo cuando hace falta. La física no cambia en absoluto.
        self.optimizar_render = optimizar_render
        self._render_original = self.base._render
        if optimizar_render:
            vacia = np.zeros((STATE_H, STATE_W, 3), dtype=np.uint8)

            def render_sin_imagen(mode, *args, **kwargs):
                if mode == "state_pixels":
                    return vacia
                return self._render_original(mode, *args, **kwargs)   # "human" / "rgb_array" igual

            self.base._render = render_sin_imagen

    # ================================================================== reset / step
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Nuevo episodio: siempre el mismo circuito, con el coche parado en la casilla de inicio.

        'seed' NO cambia el circuito (es fijo). Siembra la variación de la salida (desplazamiento
        lateral y giro al azar, ver 'salida' en el YAML) y el muestreo aleatorio de acciones.
        Como en Gymnasium: reset(seed=s) reinicia el generador y los reset() siguientes sin semilla
        continúan su secuencia (cada episodio sale distinto, pero todo es reproducible).
        options={"centrado": True}: salida exactamente en el centro y recta (sin variación).
        """
        if seed is not None:
            self.action_space.seed(seed)
            self.rng_salida = np.random.default_rng(seed)
        self.env.reset(seed=self.semilla)

        # Coche a la casilla de inicio (en lugar de la salida estándar del circuito)
        _, angulo, x, y = self.base.track[self.inicio]
        desplazamiento = self.rng_salida.uniform(-1, 1) * self.lateral_max * TRACK_WIDTH
        giro = self.rng_salida.uniform(-1, 1) * self.giro_max
        if options and options.get("centrado"):
            desplazamiento, giro = 0.0, 0.0
        # (cos(angulo), sin(angulo)) es la dirección perpendicular a la pista en esa casilla
        self.base.car.destroy()
        self.base.car = Car(self.base.world, angulo + giro,
                            x + desplazamiento * np.cos(angulo), y + desplazamiento * np.sin(angulo))
        self.base.t = 1.0      # salta la animación de zoom del primer segundo (solo afecta al dibujo)

        self.casillas_tramo = [self.base.road[i] for i in range(self.inicio, self.meta + 1)]
        for casilla in self.casillas_tramo:
            casilla.road_visited = False
        self._preparar_geometria()

        # Un frame sin acción para que el contacto de las ruedas y la imagen reflejen la nueva posición
        self.base.step(None)
        self.pasos, self.frames = 0, 0
        self.frames_fuera, self.frames_fuera_total, self.salidas = 0, 0, 0
        self.pisadas = self._contar_pisadas()      # las de debajo del coche al empezar: sin recompensa
        self.idx_cercana = self.inicio
        self.retorno = 0.0

        if self.observacion == "imagen":
            frame = self._imagen_procesada()
            self.pila = deque([frame] * self.frames_apilados, maxlen=self.frames_apilados)
        return self._observacion(), self._info(motivo=None)

    def step(self, accion):
        recompensa, terminated, motivo = 0.0, False, None
        for _ in range(self.frame_skip):
            _, _, terminated_base, _, _ = self.env.step(accion)   # la recompensa original se ignora
            self.frames += 1
            r, terminated, motivo = self._recompensa_frame(terminated_base)
            recompensa += r
            if terminated:
                break
        self.pasos += 1
        truncated = not terminated and self.pasos >= self.max_pasos
        if truncated:
            motivo = "tiempo"
        self.retorno += recompensa

        if self.observacion == "imagen":
            self.pila.append(self._imagen_procesada())
        return self._observacion(), recompensa, terminated, truncated, self._info(motivo)

    # ================================================================== recompensa
    def _recompensa_frame(self, terminated_base: bool) -> tuple[float, bool, str | None]:
        """Recompensa de UN frame y si el episodio termina (con su motivo)."""
        r = self.r_frame

        pisadas = self._contar_pisadas()
        r += self.r_casilla * (pisadas - self.pisadas)
        self.pisadas = pisadas

        bajo_ruedas = self._casillas_bajo_ruedas()
        if not bajo_ruedas:                                     # las 4 ruedas fuera de la pista
            if self.frames_fuera == 0:
                self.salidas += 1
            self.frames_fuera += 1
            self.frames_fuera_total += 1
            r += self.r_fuera
            if self.frames_fuera >= self.frames_fuera_max: ## 1,5 s seguidos fuera de la pista -> fin (opción mixta C).
                return r + self.r_salida, True, "fuera_pista"
        else:
            self.frames_fuera = 0                               # el contador es de frames SEGUIDOS

        if terminated_base:                                     # CarRacing ha terminado por su cuenta
            x, y = self.base.car.hull.position
            if abs(x) > PLAYFIELD or abs(y) > PLAYFIELD:
                return r + self.r_salida, True, "fuera_mapa"
            return r, True, "fin_carracing"

        if self.meta in bajo_ruedas:
            if self.pisadas >= self.minimo_meta:
                return r + self.r_meta, True, "meta"
            return r, True, "meta_sin_minimo"                   # ha atajado: llega, pero no cuenta
        return r, False, None

    def _contar_pisadas(self) -> int:
        """Casillas del tramo pisadas alguna vez en este episodio (CarRacing las marca al contacto)."""
        return sum(casilla.road_visited for casilla in self.casillas_tramo)

    def _casillas_bajo_ruedas(self) -> set[int]:
        """Índices de las casillas que tocan ahora las ruedas (vacío = fuera de pista)."""
        return {casilla.idx for rueda in self.base.car.wheels for casilla in rueda.tiles}

    # ================================================================== observaciones
    def _observacion(self) -> np.ndarray:
        if self.observacion == "imagen":
            return np.stack(self.pila)                          # (4, 84, 84) uint8
        return self._caracteristicas()

    def _imagen_procesada(self) -> np.ndarray:
        """Imagen actual de 96x96 en color -> gris y 84x84 (uint8)."""
        rgb = self._render_original("state_pixels")
        gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gris, (self.tam_imagen, self.tam_imagen), interpolation=cv2.INTER_AREA)

    def _preparar_geometria(self) -> None:
        """Centros, dirección y giro de cada casilla, para calcular las características."""
        self.centros = np.array([c[2:4] for c in self.base.track], dtype=np.float64)
        siguientes = np.roll(self.centros, -1, axis=0)
        tramos = siguientes - self.centros
        self.rumbos = np.arctan2(tramos[:, 1], tramos[:, 0])          # dirección de la pista
        self.giros = _envolver(np.roll(self.rumbos, -1) - self.rumbos)  # + = izquierda

    def _casilla_cercana(self, pos: np.ndarray) -> int:
        """Casilla más cercana al coche, buscando cerca de la anterior (la pista puede pasar
        cerca de sí misma en otro punto y no queremos saltar allí)."""
        n = len(self.centros)
        ventana = np.arange(self.idx_cercana - 10, self.idx_cercana + 30) % n
        distancias = np.sum((self.centros[ventana] - pos) ** 2, axis=1)
        self.idx_cercana = int(ventana[np.argmin(distancias)])
        return self.idx_cercana

    def _caracteristicas(self) -> np.ndarray:
        """[lateral, error_rumbo, velocidad, curvatura] (ver NOMBRES_CARACTERISTICAS).

        lateral:     distancia al centro de la pista / semiancho de la pista (+ = a la izquierda;
                     |lateral| > ~1,2 significa que el coche ya está fuera).
        error_rumbo: ángulo entre hacia dónde apunta el coche y hacia dónde va la pista, en rad
                     (+ = el coche apunta más a la izquierda que la pista).
        velocidad:   módulo de la velocidad del coche (unidades de Box2D por segundo).
        curvatura:   giro total de la pista en las próximas 'casillas_vista' casillas, en rad
                     (+ = curva a la izquierda, - = a la derecha, ~0 = recta).
        """
        coche = self.base.car.hull
        pos = np.array(coche.position)
        i = self._casilla_cercana(pos)
        rumbo_pista = self.rumbos[i]
        tangente = np.array([np.cos(rumbo_pista), np.sin(rumbo_pista)])
        relativo = pos - self.centros[i]
        lateral = (tangente[0] * relativo[1] - tangente[1] * relativo[0]) / TRACK_WIDTH

        adelante = coche.GetWorldVector((0, 1))                 # hacia dónde apunta el morro
        error_rumbo = _envolver(np.arctan2(adelante[1], adelante[0]) - rumbo_pista)

        velocidad = float(np.hypot(*coche.linearVelocity))
        delante = np.arange(i, i + self.casillas_vista) % len(self.giros)
        curvatura = float(np.sum(self.giros[delante]))
        return np.array([lateral, error_rumbo, velocidad, curvatura], dtype=np.float32)

    # ================================================================== información
    def _info(self, motivo: str | None) -> dict:
        x, y = self.base.car.hull.position
        return {
            "motivo_fin": motivo,              # meta / fuera_pista / fuera_mapa / meta_sin_minimo / tiempo
            "llega_meta": motivo == "meta",
            "pasos": self.pasos,
            "frames": self.frames,
            "tiempo_s": self.frames / FPS,
            "casillas_pisadas": self.pisadas,
            "casillas_tramo": self.n_tramo,
            "salidas_pista": self.salidas,
            "frames_fuera_total": self.frames_fuera_total,
            "velocidad": float(np.hypot(*self.base.car.hull.linearVelocity)),
            "retorno": self.retorno,
            "posicion": (float(x), float(y)),
        }


def _envolver(angulo):
    """Lleva un ángulo (o array de ángulos) al intervalo (-pi, pi]."""
    return np.angle(np.exp(1j * np.asarray(angulo)))
