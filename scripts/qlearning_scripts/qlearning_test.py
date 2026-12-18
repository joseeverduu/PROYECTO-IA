"""Test (evaluación voraz) de uno o varios Q-learning ya entrenados, con la evaluación común a todos los agentes.

Para cada carpeta creada por qlearning_train.py: lee la tabla Q y la configuración, juega los episodios
de test (semillas de configs/tramo.yaml, las mismas que los baselines) y guarda en esa carpeta:
    test_episodios.csv   una fila por episodio
    test_resumen.json    media ± desviación, tasa de éxito, tiempo a meta...

Con VARIAS carpetas (los agentes de distintas semillas de entrenamiento) guarda además, en la carpeta
que las contiene, el resultado del MÉTODO (media ± desviación entre semillas, la fila de la tabla final):
    test_semillas.csv           una fila por semilla de entrenamiento
    test_resumen_semillas.json  media ± desviación entre semillas, y el coste de entrenamiento

Uso:  python scripts/qlearning_scripts/qlearning_test.py --carpeta results/metodos/qlearning/final/a0.05_i5_s0
      python scripts/qlearning_scripts/qlearning_test.py --carpeta "results/metodos/qlearning/final/a0.05_i5_s*"   (las 5 semillas)
      python scripts/qlearning_scripts/qlearning_test.py --carpeta results/metodos/qlearning/final/a0.05_i5_s0 --ver --validacion
"""
import argparse
import glob
import json
import os
import platform
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agents.qlearning_discreto import QLearningD  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402
from src.evaluacion import guardar, imprimir, resumir, resumir_semillas  # noqa: E402


def probar(carpeta: str, args) -> dict | None:
    """Test de UN agente (una carpeta). Devuelve su resumen (None si solo se ha visto conducir)."""
    config = cargar_config(os.path.join(carpeta, "config.yaml"))   # la usada al entrenar
    config_q, config_tramo = config["qlearning"], config["tramo"]
    ev = dict(config_tramo["evaluacion"])
    nombre_salida = "test"
    if args.validacion:
        # Las semillas de test se reservan para la nota final; las decisiones (piloto, barrido) se
        # toman con las de validación, las mismas del test en línea.
        ev["semilla_inicial"] = config_q["test_en_linea"]["semilla_test"]
        nombre_salida = "validacion"
    if args.mejor:
        nombre_salida += "_mejor"

    env = crear_entorno(config_tramo, observacion="caracteristicas",
                        render_mode="human" if args.ver else None)
    agente = QLearningD(env, config_q, seed=config_q["semilla"])
    agente.read_model(os.path.join(carpeta, "modelo_mejor.npz" if args.mejor else "modelo.npz"))

    episodios = args.episodios or (3 if args.ver else ev["episodios"])
    print(f"\n{nombre_salida.capitalize()} de {carpeta}: {episodios} episodios voraces, "
          f"semillas desde {ev['semilla_inicial']}")
    filas = agente.test(episodios, ev["semilla_inicial"])
    env.close()
    resumen = resumir(filas)
    imprimir(f"semilla {config_q['semilla']}", resumen)
    if args.ver:
        for f in filas:
            print(f"  episodio {f['episodio']}: {f['motivo_fin']} en {f['tiempo_s']:.2f} s, retorno {f['retorno']:.1f}")
        return None
    guardar(filas, resumen, carpeta, nombre_salida)
    resumen["semilla_entrenamiento"] = config_q["semilla"]
    return resumen


def nombre_cpu() -> str:
    """Nombre del procesador (en Windows, platform.processor() solo da un código)."""
    try:
        import winreg
        clave = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(clave, "ProcessorNameString")[0].strip()
    except OSError:
        return platform.processor()


def coste(carpeta: str) -> dict:
    ruta = os.path.join(carpeta, "coste.json")
    if not os.path.exists(ruta):
        return {}
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test de Q-learning discretizado.")
    parser.add_argument("--carpeta", nargs="+", default=["results/metodos/qlearning/final/a0.05_i5_s0"],
                        help="una o varias carpetas creadas por qlearning_train.py (admite comodines: ..._s*)")
    parser.add_argument("--ver", action="store_true", help="ver al agente conducir (no guarda resultados)")
    parser.add_argument("--episodios", type=int, default=None, help="sustituye a los del YAML del tramo")
    parser.add_argument("--validacion", action="store_true",
                        help="evaluar con las semillas de VALIDACIÓN (para decisiones intermedias) y no con las de test")
    parser.add_argument("--mejor", action="store_true",
                        help="probar el mejor modelo (modelo_mejor) y no el final; guarda test_mejor_*")
    args = parser.parse_args()

    # Los comodines (*) los expandimos aquí: la consola de Windows no lo hace
    carpetas = sorted({c for patron in args.carpeta for c in (glob.glob(patron) or [patron])})
    resumenes = [probar(c, args) for c in carpetas]
    if args.ver or len(carpetas) < 2:
        if not args.ver:
            print(f"\nResultados guardados en {carpetas[0]}/")
        return

    # ---------------------------------------------------------- resultado del método (entre semillas)
    nombre_salida = ("validacion" if args.validacion else "test") + ("_mejor" if args.mejor else "")
    destino = os.path.commonpath([os.path.abspath(c) for c in carpetas])
    filas = []
    for c, r in zip(carpetas, resumenes):
        cst = coste(c)
        filas.append({"carpeta": os.path.basename(c), "semilla_entrenamiento": r["semilla_entrenamiento"],
                      **{k: v for k, v in r.items() if k not in ("motivos_fin", "semilla_entrenamiento")},
                      "minutos_entrenamiento": cst.get("minutos"), "pasos_entrenamiento": cst.get("pasos")})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(destino, f"{nombre_salida}_semillas.csv"), index=False)

    resumen = resumir_semillas(resumenes)
    resumen["episodios_por_semilla"] = resumenes[0]["episodios"]
    resumen["tasa_exito_todos_los_episodios"] = float((tabla["tasa_exito"] * tabla["episodios"]).sum()
                                                      / tabla["episodios"].sum())
    resumen["minutos_entrenamiento_media"] = float(tabla["minutos_entrenamiento"].mean())
    resumen["pasos_entrenamiento_media"] = float(tabla["pasos_entrenamiento"].mean())
    resumen["hardware"] = f"{nombre_cpu()} ({os.cpu_count()} hilos), 1 núcleo por entrenamiento, sin GPU"
    with open(os.path.join(destino, f"{nombre_salida}_resumen_semillas.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    r = resumen
    tiempo = (f"{r['tiempo_meta_media_media']:.2f} ± {r['tiempo_meta_media_std']:.2f} s"
              if r["tiempo_meta_media_media"] is not None else "-")
    print(f"\n=== Q-learning: {r['semillas']} semillas de entrenamiento x {r['episodios_por_semilla']} episodios "
          f"de {nombre_salida} (media ± desviación ENTRE semillas) ===")
    print(f"éxito {r['tasa_exito_media']:.1%} ± {r['tasa_exito_std']:.1%} | "
          f"retorno {r['retorno_media_media']:.1f} ± {r['retorno_media_std']:.1f} | tiempo a meta {tiempo} | "
          f"vel. media {r['velocidad_media_media']:.1f} | salidas {r['salidas_pista_media_media']:.2f}")
    print(f"coste: {r['minutos_entrenamiento_media']:.1f} min y {r['pasos_entrenamiento_media']:.0f} pasos "
          f"por entrenamiento")
    print(f"\nGuardado en {destino}/{nombre_salida}_semillas.csv y {nombre_salida}_resumen_semillas.json")


if __name__ == "__main__":
    main()

# python scripts\qlearning_scripts\qlearning_test.py --carpeta results\metodos\qlearning\final\a0.05_i5_s2 --ver --episodios 1
