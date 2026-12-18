"""Generalización: ¿saben conducir los agentes en circuitos que NUNCA han visto?

Los agentes se entrenaron en un único tramo (circuito de la semilla 1002, casillas 105-207). Aquí cada
agente da UNA vuelta completa a cada uno de 50 circuitos nuevos de CarRacing-v3 (semillas 5000-5049:
circuitos aleatorios pero reproducibles; ninguno es el de entrenamiento). Sin entrenar nada más.

Misma evaluación que en el tramo, adaptada a una vuelta entera:
  * salida en la casilla 0 (la salida normal de CarRacing) y meta 5 casillas antes de cerrar la vuelta;
  * misma recompensa, mismas reglas de fin (1,5 s fuera de pista, meta con el 90 % de casillas pisadas);
  * tiempo máximo PROPORCIONAL a la longitud: el mismo tiempo por casilla que en el tramo
    (500 pasos / 103 casillas ~ 4,9 pasos por casilla); con 40 s no daría tiempo a una vuelta entera;
  * la salida del coche varía igual que en el test (semilla 10000 + número de circuito).
Además del éxito se mide qué % de la vuelta recorre: dice hasta dónde llega aunque falle.

Guarda <metodo>_<carpeta>.csv (una fila por circuito) en results/generalizacion/final/csv/ o, con --mejor (usa
modelo_mejor en vez del modelo final), en results/generalizacion/best/csv/. Al acabar imprime el resumen.

Uso:  python scripts/evaluacion_scripts/generalizacion.py --metodo ppo --carpeta "results/metodos/ppo/final/s[0-2]"
      python scripts/evaluacion_scripts/generalizacion.py --metodo qlearning --carpeta "results/metodos/qlearning/final/a0.05_i5_s[0-2]"
      python scripts/evaluacion_scripts/generalizacion.py --metodo dqn --carpeta "results/metodos/dqn/best/s[0-2]" --mejor      (igual dqn_mlp)
      python scripts/evaluacion_scripts/generalizacion.py --metodo heuristico          (referencia: ¿es difícil el circuito?)
      python scripts/evaluacion_scripts/generalizacion.py --metodo ppo --carpeta results/metodos/ppo/final/s0 --circuitos 2   (prueba)
      python scripts/evaluacion_scripts/generalizacion.py --metodo ppo --carpeta results/metodos/ppo/final/s0 --ver 3   (ver el circuito 3)
"""
import argparse
import copy
import glob
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from gymnasium.envs.box2d.car_racing import CarRacing

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agents.dqn import DQN  # noqa: E402
from src.agents.heuristico import ControladorHeuristico  # noqa: E402
from src.agents.ppo import PPO  # noqa: E402
from src.agents.qlearning_discreto import QLearningD  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402
from src.evaluacion import evaluar  # noqa: E402

PRIMER_CIRCUITO = 5000          # semillas de los circuitos nuevos: 5000, 5001, ...
SALIDA = "results/generalizacion"
ANTES_DE_CERRAR = 5            # la meta queda 5 casillas antes de cerrar la vuelta (ver config_vuelta)


def config_vuelta(config_tramo: dict, semilla_circuito: int) -> dict:
    """Configuración del tramo cambiada a una vuelta completa al circuito de 'semilla_circuito'."""
    pista = CarRacing(continuous=False)
    pista.reset(seed=semilla_circuito)
    n = len(pista.track)
    pista.close()
    c = copy.deepcopy(config_tramo)
    pasos_por_casilla = c["episodio"]["max_pasos"] / (c["circuito"]["meta"] - c["circuito"]["inicio"] + 1)
    # Meta 5 casillas antes de cerrar la vuelta: CarRacing termina el episodio por su cuenta al contar
    # TODAS las casillas pisadas (y cuenta dos veces las de la salida), así que no se llegaría a la última.
    c["circuito"].update(semilla=semilla_circuito, inicio=0, meta=n - 1 - ANTES_DE_CERRAR)
    c["episodio"]["max_pasos"] = round(pasos_por_casilla * n)
    return c


def cargar_agente(metodo: str, carpeta: str | None, mejor: bool = False):
    """Devuelve (política voraz, tipo de observación, nombre) del agente guardado en 'carpeta'."""
    if metodo == "heuristico":
        return ControladorHeuristico().elegir_accion, "caracteristicas", "heuristico"
    config = cargar_config(os.path.join(carpeta, "config.yaml"))
    modelo = os.path.join(carpeta, "modelo_mejor" if mejor else "modelo")
    if metodo != "qlearning":
        clase, seccion = (PPO, "ppo") if metodo == "ppo" else (DQN, "dqn")       # dqn y dqn_mlp: la misma clase
        c = config[seccion]
        if not torch.cuda.is_available():
            c["dispositivo"] = "cpu"
        env = crear_entorno(config["tramo"], observacion=c["observacion"])
        agente = clase(env, c, seed=c["semilla"])
        agente.read_model(modelo + ".pt")
        observacion = c["observacion"]
    else:
        c = config["qlearning"]
        env = crear_entorno(config["tramo"], observacion="caracteristicas")
        agente = QLearningD(env, c, seed=c["semilla"])
        agente.read_model(modelo + ".npz")
        observacion = "caracteristicas"
    env.close()     # la política solo usa la red / la tabla: luego se conduce en los circuitos nuevos
    return agente.politica_voraz, observacion, f"{metodo}_{Path(carpeta).name}"


def probar(metodo: str, carpeta: str | None, config_tramo: dict, circuitos: int, ver: int | None = None,
           mejor: bool = False):
    """Una vuelta a cada circuito y guarda el CSV. Con 'ver' = número de circuito (0-49): solo esa vuelta,
    en una ventana, sin guardar nada (misma salida del coche que en el experimento)."""
    politica, observacion, nombre = cargar_agente(metodo, carpeta, mejor)
    filas = []
    for i in (range(circuitos) if ver is None else [ver]):
        semilla_circuito = PRIMER_CIRCUITO + i
        c = config_vuelta(config_tramo, semilla_circuito)
        env = crear_entorno(c, observacion=observacion, render_mode=None if ver is None else "human")
        fila = evaluar(env, politica, episodios=1, semilla_inicial=config_tramo["evaluacion"]["semilla_inicial"] + i)[0]
        env.close()
        n = c["circuito"]["meta"] + 1                     # casillas de la vuelta (hasta la meta)
        fila.update(circuito=semilla_circuito, casillas_vuelta=n, pct_vuelta=100 * fila["casillas_pisadas"] / n)
        filas.append(fila)
        print(f"  {nombre}  circuito {semilla_circuito} ({n} casillas): {fila['motivo_fin']:15s} "
              f"{fila['pct_vuelta']:5.1f} % de la vuelta en {fila['tiempo_s']:.1f} s")
    if ver is not None:
        return None
    df = pd.DataFrame(filas)
    salida = os.path.join(SALIDA, "best" if mejor else "final", "csv")
    os.makedirs(salida, exist_ok=True)
    df.to_csv(os.path.join(salida, f"{nombre}.csv"), index=False)
    print(f"{nombre}: vueltas completadas {df['llega_meta'].mean():.0%} | % de vuelta medio "
          f"{df['pct_vuelta'].mean():.1f} | fallos {df[~df['llega_meta']]['motivo_fin'].value_counts().to_dict()}\n")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generalización a circuitos nuevos (vuelta completa).")
    parser.add_argument("--metodo", choices=("ppo", "qlearning", "dqn_mlp", "dqn", "heuristico"), required=True)
    parser.add_argument("--carpeta", nargs="+", default=[None],
                        help="carpetas de los agentes (admite comodines); no hace falta con heuristico")
    parser.add_argument("--circuitos", type=int, default=50)
    parser.add_argument("--ver", type=int, default=None, metavar="N",
                        help="ver la vuelta al circuito N (0-49) en una ventana, sin guardar")
    parser.add_argument("--mejor", action="store_true", help="usar el mejor modelo (modelo_mejor) y no el final")
    args = parser.parse_args()

    config_tramo = cargar_config()
    carpetas = [None] if args.metodo == "heuristico" else \
        sorted({c for patron in args.carpeta for c in (glob.glob(patron) or [patron])})
    for carpeta in carpetas:
        probar(args.metodo, carpeta, config_tramo, args.circuitos, args.ver, args.mejor)
    if args.ver is None:
        print(f"Resultados en {SALIDA}/{'best' if args.mejor else 'final'}/")


if __name__ == "__main__":
    main()
