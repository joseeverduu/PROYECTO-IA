"""Test (evaluación voraz) de uno o varios DQN / DQN-MLP / Double DQN ya entrenados.

Igual que qlearning_test.py: para cada carpeta creada por dqn_train.py carga la red y la configuración,
juega los episodios de test (semillas de configs/tramo.yaml, las mismas que todos los agentes) y guarda:
    test_episodios.csv   una fila por episodio
    test_resumen.json    métricas + sobreestimación (Q predicho frente a retorno descontado real)
Con VARIAS carpetas (distintas semillas de entrenamiento) guarda además, en la carpeta que las contiene,
el resultado del MÉTODO (media ± desviación entre semillas): test_semillas.csv y test_resumen_semillas.json.

Uso:  python scripts/dqn_scripts/dqn_test.py --carpeta results/metodos/dqn_mlp/final/s0
      python scripts/dqn_scripts/dqn_test.py --carpeta "results/metodos/dqn_mlp/final/s*"          (todas las semillas)
      python scripts/dqn_scripts/dqn_test.py --carpeta results/metodos/dqn_mlp/final/s0 --ver --validacion  (verlo conducir)
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agents.dqn import DQN  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402
from src.evaluacion import guardar, guardar_resumen_metodo, imprimir, resumir  # noqa: E402


def probar(carpeta: str, args) -> tuple[dict | None, str]:
    """Test de UN agente (una carpeta). Devuelve (su resumen o None si solo se ha visto, nombre del método)."""
    config = cargar_config(os.path.join(carpeta, "config.yaml"))   # la usada al entrenar
    config_dqn, config_tramo = config["dqn"], config["tramo"]
    metodo = ("Double " if config_dqn["hiperparametros"]["double"] else "") + \
             ("DQN-MLP" if config_dqn["red"]["tipo"] == "mlp" else "DQN")
    ev = dict(config_tramo["evaluacion"])
    nombre_salida = "test"
    if args.validacion:
        ev["semilla_inicial"] = config_dqn["test_en_linea"]["semilla_test"]
        nombre_salida = "validacion"
    if args.mejor:
        nombre_salida += "_mejor"
    if not torch.cuda.is_available():
        config_dqn["dispositivo"] = "cpu"

    env = crear_entorno(config_tramo, observacion=config_dqn["observacion"],
                        render_mode="human" if args.ver else None)
    agente = DQN(env, config_dqn, seed=config_dqn["semilla"])
    agente.read_model(os.path.join(carpeta, "modelo_mejor.pt" if args.mejor else "modelo.pt"))

    episodios = args.episodios or (3 if args.ver else ev["episodios"])
    print(f"\n{nombre_salida.capitalize()} de {carpeta} ({metodo}): {episodios} episodios voraces, "
          f"semillas desde {ev['semilla_inicial']}")
    filas, sobre = agente.test(episodios, ev["semilla_inicial"])
    env.close()
    resumen = resumir(filas)
    resumen.update(sobre)
    imprimir(f"semilla {config_dqn['semilla']}", resumen)
    print(f"{'':12s}   sobreestimación: Q predicho {sobre['q_predicho']:.1f} - retorno real "
          f"{sobre['retorno_real']:.1f} = {sobre['sobreestimacion']:+.1f}")
    if args.ver:
        for f in filas:
            print(f"  episodio {f['episodio']}: {f['motivo_fin']} en {f['tiempo_s']:.2f} s, retorno {f['retorno']:.1f}")
        return None, metodo
    guardar(filas, resumen, carpeta, nombre_salida)
    resumen["semilla_entrenamiento"] = config_dqn["semilla"]
    return resumen, metodo


def main() -> None:
    parser = argparse.ArgumentParser(description="Test de DQN / DQN-MLP / Double DQN.")
    parser.add_argument("--carpeta", nargs="+", default=["results/metodos/dqn_mlp/final/s0"],
                        help="una o varias carpetas creadas por dqn_train.py (admite comodines: .../s*)")
    parser.add_argument("--ver", action="store_true", help="ver al agente conducir (no guarda resultados)")
    parser.add_argument("--episodios", type=int, default=None, help="sustituye a los del YAML del tramo")
    parser.add_argument("--validacion", action="store_true",
                        help="evaluar con las semillas de VALIDACIÓN (decisiones intermedias) y no con las de test")
    parser.add_argument("--mejor", action="store_true",
                        help="probar el mejor modelo (modelo_mejor) y no el final; guarda test_mejor_*")
    args = parser.parse_args()

    carpetas = sorted({c for patron in args.carpeta for c in (glob.glob(patron) or [patron])})
    resultados = [probar(c, args) for c in carpetas]
    if args.ver or len(carpetas) < 2:
        if not args.ver:
            print(f"\nResultados guardados en {carpetas[0]}/")
        return
    resumenes = [r for r, _ in resultados]
    guardar_resumen_metodo(resultados[0][1], carpetas, resumenes, ("validacion" if args.validacion else "test") + ("_mejor" if args.mejor else ""),
                           metricas_extra=("q_predicho", "retorno_real", "sobreestimacion"))


if __name__ == "__main__":
    main()


# python scripts\dqn_scripts\dqn_test.py --carpeta results\metodos\dqn_mlp\pilotos\piloto2_s0 --ver --validacion --episodios 2
