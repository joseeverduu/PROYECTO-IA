"""Test (evaluación voraz) de un Q-learning ya entrenado, con la evaluación común a todos los agentes.

Lee la tabla Q y la configuración de la carpeta que creó qlearning_train.py, juega los episodios de
test (semillas de configs/tramo.yaml, las mismas que los baselines) y guarda en esa carpeta:
    test_episodios.csv   una fila por episodio
    test_resumen.json    media ± desviación, tasa de éxito, tiempo a meta...

Uso:  python scripts/qlearning_test.py --carpeta results/qlearning/s0
      python scripts/qlearning_test.py --carpeta results/qlearning/s0 --ver     (verlo conducir, 3 episodios)
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.qlearning_discreto import QLearningD  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402
from src.evaluacion import guardar, imprimir, resumir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Test de Q-learning discretizado.")
    parser.add_argument("--carpeta", default="results/qlearning/s0", help="carpeta creada por qlearning_train.py")
    parser.add_argument("--ver", action="store_true", help="ver al agente conducir (no guarda resultados)")
    parser.add_argument("--episodios", type=int, default=None, help="sustituye a los del YAML del tramo")
    parser.add_argument("--validacion", action="store_true",
                        help="evaluar con las semillas de VALIDACIÓN (para decisiones intermedias) y no con las de test")
    args = parser.parse_args()

    config = cargar_config(os.path.join(args.carpeta, "config.yaml"))   # la usada al entrenar
    config_q, config_tramo = config["qlearning"], config["tramo"]
    ev = dict(config_tramo["evaluacion"])
    nombre_salida = "test"
    if args.validacion:
        # Las semillas de test se reservan para la nota final; las decisiones (piloto, barrido) se
        # toman con las de validación, las mismas del test en línea.
        ev["semilla_inicial"] = config_q["test_en_linea"]["semilla_test"]
        nombre_salida = "validacion"

    env = crear_entorno(config_tramo, observacion="caracteristicas",
                        render_mode="human" if args.ver else None)
    agente = QLearningD(env, config_q, seed=config_q["semilla"])
    agente.read_model(os.path.join(args.carpeta, "modelo.npz"))

    episodios = args.episodios or (3 if args.ver else ev["episodios"])
    print(f"{nombre_salida.capitalize()} de {args.carpeta}: {episodios} episodios voraces, "
          f"semillas desde {ev['semilla_inicial']}\n")
    filas = agente.test(episodios, ev["semilla_inicial"])
    resumen = resumir(filas)
    imprimir("Q-learning", resumen)
    if args.ver:
        for f in filas:
            print(f"  episodio {f['episodio']}: {f['motivo_fin']} en {f['tiempo_s']:.2f} s, retorno {f['retorno']:.1f}")
    else:
        guardar(filas, resumen, args.carpeta, nombre_salida)
        print(f"\nResultados guardados en {args.carpeta}/{nombre_salida}_episodios.csv y {nombre_salida}_resumen.json")
    env.close()


if __name__ == "__main__":
    main()
