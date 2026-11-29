"""Controlador hecho a mano (baseline): conduce con reglas fijas a partir del vector de características.

No aprende nada. Sirve de referencia: un buen método de aprendizaje por refuerzo debería acercarse a él
o superarlo. Usa la observación "caracteristicas" del wrapper: [lateral, error_rumbo, velocidad, curvatura].

Reglas, por orden de prioridad (las acciones son excluyentes, como para el agente):
  1. Si va demasiado rápido para lo que viene -> frenar.
  2. Si se desvía del centro o apunta fuera de la pista -> girar para corregir.
  3. Si va más lento de lo deseado -> gas.
  4. Si no -> nada (sigue por inercia).

Parámetros ajustados con una pequeña búsqueda en rejilla sobre el tramo de configs/tramo.yaml.
"""
import numpy as np

# Acciones de CarRacing discreto
NADA, DERECHA, IZQUIERDA, GAS, FRENO = 0, 1, 2, 3, 4

PARAMETROS = {
    "k_lateral": 0.5,          # peso del desplazamiento lateral en la corrección
    "k_rumbo": 1.0,            # peso del error de rumbo en la corrección
    "umbral_giro": 0.2,        # corrección mínima para girar
    "velocidad_recta": 60.0,   # velocidad objetivo en recta
    "velocidad_curva": 25.0,   # velocidad objetivo cuando viene una curva
    "umbral_curva": 0.5,       # |curvatura| (rad en las próximas casillas) a partir de la cual hay curva
    "margen_freno": 5.0,       # cuánto por encima de la velocidad objetivo empieza a frenar
}


class ControladorHeuristico:
    def __init__(self, params: dict | None = None):
        self.p = {**PARAMETROS, **(params or {})}

    def elegir_accion(self, caracteristicas: np.ndarray) -> int:
        lateral, error_rumbo, velocidad, curvatura = caracteristicas
        p = self.p
        # + = el coche está a la izquierda del centro o apunta a la izquierda -> hay que girar a la dcha
        correccion = p["k_lateral"] * lateral + p["k_rumbo"] * error_rumbo
        v_objetivo = p["velocidad_curva"] if abs(curvatura) > p["umbral_curva"] else p["velocidad_recta"]

        if velocidad > v_objetivo + p["margen_freno"]:
            return FRENO
        if correccion > p["umbral_giro"]:
            return DERECHA
        if correccion < -p["umbral_giro"]:
            return IZQUIERDA
        if velocidad < v_objetivo:
            return GAS
        return NADA
