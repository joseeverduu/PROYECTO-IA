"""Barrido de hiperparámetros de DQN-MLP (o DQN): tasa de aprendizaje y frecuencia de la red objetivo.

Se barre UN hiperparámetro cada vez ("uno a uno"), con el otro fijo en el valor del YAML:
    --tanda lr         5 valores de lr, con objetivo_cada del YAML
    --tanda objetivo   5 valores de objetivo_cada, con el lr del YAML
Orden de uso: primero la tanda lr; se pone el mejor lr en el YAML; después la tanda objetivo.
La combinación (mejor lr, objetivo_cada del YAML) ya está hecha en la tanda lr y no se repite.

Cada entrenamiento es el mismo de dqn_train.py. Al final se leen los historiales y se calcula con el
TEST EN LÍNEA (semillas de validación, nunca las de test), igual que en el barrido de Q-learning:
    nota_exito       éxito medio del test en línea en el último 20 % del entrenamiento (con ella se elige)
    nota_retorno     lo mismo con el retorno
    tendencia        nota menos la del 20 % anterior. Claramente > 0: seguía mejorando
    pasos_umbral     primer paso en que la media de los últimos 5 tests llega al 50 % de éxito
    sobreestimacion  Q predicho - retorno descontado real, en el último 20 %
Las reglas están en la sección 'metricas' del YAML y se fijaron antes del barrido.

Entrenamientos en paralelo (un proceso por entrenamiento, 1 núcleo cada uno). Es reanudable: si se
corta, al volver a lanzarlo se salta los entrenamientos ya terminados.

Guarda en results/metodos/dqn_mlp/barrido/:
    combinaciones/lr<lr>_c<objetivo_cada>_s<semilla>/   cada entrenamiento (historial, curvas, log...)
    runs.csv               una fila por entrenamiento
    configuraciones.csv    una fila por combinación (media y desviación de sus semillas), ordenada
    barrido.png            nota de éxito y de retorno frente a cada valor barrido
    curvas.png             éxito del test en línea de cada combinación a lo largo del entrenamiento

Uso:  python scripts/dqn_scripts/dqn_barrido.py --tanda lr --procesos 12
      python scripts/dqn_scripts/dqn_barrido.py --tanda objetivo --procesos 12     (tras poner el mejor lr en el YAML)
      python scripts/dqn_scripts/dqn_barrido.py --solo-analizar
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # cada proceso, un hilo (hay muchos en paralelo)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dqn_train import entrenar  # noqa: E402
from src.envs.tramo_wrapper import cargar_config  # noqa: E402

VALORES = {
    "lr": [0.00005, 0.0001, 0.00025, 0.0005, 0.001],
    "objetivo": [500, 1000, 2500, 5000, 10000],
}
SEMILLAS = [0, 1, 2]


def nombre_run(lr: float, objetivo_cada: int, semilla: int) -> str:
    return f"lr{lr:g}_c{objetivo_cada}_s{semilla}"


def terminado(carpeta: Path) -> bool:
    return (carpeta / "historial.csv").exists() and (carpeta / "coste.json").exists()


def lanzar_uno(config: dict, config_tramo: dict, carpeta: str) -> str:
    """Un entrenamiento (se ejecuta en un proceso aparte). Lo que imprime va a log.txt."""
    os.makedirs(carpeta, exist_ok=True)
    with open(os.path.join(carpeta, "log.txt"), "w", encoding="utf-8") as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        entrenar(config, config_tramo, carpeta, mostrar=False, barra=False)
    return carpeta


# ====================================================================== métricas de un entrenamiento
def metricas_run(historial: pd.DataFrame, total_pasos: int, m: dict) -> dict:
    """Nota, tendencia, pasos hasta el umbral y sobreestimación a partir del test en línea."""
    test = historial.dropna(subset=["test_exito"])
    f = m["fraccion_final"]
    final = test[test["paso"] > total_pasos * (1 - f)]
    anterior = test[(test["paso"] > total_pasos * (1 - 2 * f)) & (test["paso"] <= total_pasos * (1 - f))]
    media_movil = test["test_exito"].rolling(m["ventana_umbral"]).mean()
    alcanzado = test.loc[media_movil >= m["umbral_exito"], "paso"]
    return {
        "nota_exito": final["test_exito"].mean(),
        "nota_retorno": final["test_retorno"].mean(),
        "tendencia": final["test_exito"].mean() - anterior["test_exito"].mean(),
        "pasos_umbral": float(alcanzado.iloc[0]) if len(alcanzado) else np.nan,
        "sobreestimacion": (final["test_q_predicho"] - final["test_retorno_real"]).mean(),
    }


def analizar(carpeta_barrido: Path, base: dict) -> pd.DataFrame | None:
    m = base["metricas"]
    filas, curvas = [], {}
    for carpeta in sorted((carpeta_barrido / "combinaciones").glob("*")):
        if not (carpeta.is_dir() and terminado(carpeta)):
            continue
        with open(carpeta / "config.yaml", encoding="utf-8") as fh:
            c = yaml.safe_load(fh)["dqn"]
        with open(carpeta / "coste.json", encoding="utf-8") as fh:
            coste = json.load(fh)
        historial = pd.read_csv(carpeta / "historial.csv")
        h = c["hiperparametros"]
        clave = (h["lr"], h["objetivo_cada"])
        filas.append({"run": carpeta.name, "lr": clave[0], "objetivo_cada": clave[1], "semilla": c["semilla"],
                      **metricas_run(historial, c["pasos"], m), "minutos": coste["minutos"]})
        test = historial.dropna(subset=["test_exito"])
        curvas.setdefault(clave, []).append(pd.Series(test["test_exito"].values, index=test["paso"].values))
    if not filas:
        print("No hay entrenamientos terminados todavía.")
        return None

    runs = pd.DataFrame(filas)
    runs.to_csv(carpeta_barrido / "runs.csv", index=False)
    configs = (runs.groupby(["lr", "objetivo_cada"])
               .agg(semillas=("semilla", "count"),
                    nota_exito=("nota_exito", "mean"), nota_exito_std=("nota_exito", "std"),
                    nota_retorno=("nota_retorno", "mean"), nota_retorno_std=("nota_retorno", "std"),
                    tendencia=("tendencia", "mean"),
                    pasos_umbral=("pasos_umbral", "mean"), semillas_con_umbral=("pasos_umbral", "count"),
                    sobreestimacion=("sobreestimacion", "mean"), minutos=("minutos", "mean"))
               .reset_index()
               .sort_values(["nota_exito", "nota_retorno"], ascending=False))
    configs.to_csv(carpeta_barrido / "configuraciones.csv", index=False)

    lr_base, c_base = base["hiperparametros"]["lr"], base["hiperparametros"]["objetivo_cada"]
    tandas = [("lr", runs[runs.objetivo_cada == c_base], f"objetivo_cada = {c_base}"),
              ("objetivo_cada", runs[runs.lr == lr_base], f"lr = {lr_base:g}")]
    tandas = [t for t in tandas if t[1]["lr" if t[0] == "lr" else "objetivo_cada"].nunique() > 1]
    if tandas:
        dibujar_barrido(tandas, carpeta_barrido / "barrido.png", m)
    dibujar_curvas(curvas, configs, carpeta_barrido / "curvas.png", m)
    imprimir_resumen(configs, m)
    return configs


# ====================================================================== figuras
def dibujar_barrido(tandas: list, ruta: Path, m: dict) -> None:
    """Para cada hiperparámetro barrido: nota de éxito y de retorno frente a su valor (puntos = semillas)."""
    fig, axs = plt.subplots(2, len(tandas), figsize=(5.5 * len(tandas), 7.5), squeeze=False)
    for j, (param, runs, fijo) in enumerate(tandas):
        valores = sorted(runs[param].unique())
        x = np.arange(len(valores))
        for i, (col, etiqueta) in enumerate((("nota_exito", "éxito (test en línea)"),
                                             ("nota_retorno", "retorno (test en línea)"))):
            ax = axs[i][j]
            grupos = [runs.loc[runs[param] == v, col].values for v in valores]
            for k, g in enumerate(grupos):
                ax.scatter(np.full(len(g), x[k]), g, color="#9ecae1", s=25, zorder=2)
            medias = [g.mean() for g in grupos]
            ax.plot(x, medias, "o-", color="#08519c", lw=2, zorder=3, label="media de las semillas")
            ax.set_xticks(x, [f"{v:g}" for v in valores])
            ax.set_xlabel(param + ("  (tasa de aprendizaje de Adam)" if param == "lr" else "  (pasos entre copias)"))
            ax.set_ylabel(f"{etiqueta}\nmedia del último {m['fraccion_final']:.0%}")
            if col == "nota_exito":
                ax.set_ylim(-0.03, 1.03)
                ax.set_title(f"Barrido de {param} ({fijo})", fontsize=10)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.suptitle(f"Barrido de DQN-MLP: puntos claros = cada semilla ({int(tandas[0][1].semilla.nunique())} "
                 "semillas); validación, nunca el test", fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def dibujar_curvas(curvas: dict, configs: pd.DataFrame, ruta: Path, m: dict) -> None:
    claves = sorted(curvas)
    mejor = (configs.iloc[0]["lr"], configs.iloc[0]["objetivo_cada"])
    columnas = min(5, len(claves))
    filas = int(np.ceil(len(claves) / columnas))
    total = max(s.index.max() for lista in curvas.values() for s in lista)
    fig, axs = plt.subplots(filas, columnas, figsize=(3.4 * columnas, 2.6 * filas), sharex=True, sharey=True,
                            squeeze=False)
    for ax in axs.flat[len(claves):]:
        ax.axis("off")
    for ax, clave in zip(axs.flat, claves):
        ax.axvspan(total * (1 - m["fraccion_final"]), total, color="#eeeeee", zorder=0)
        ax.axhline(m["umbral_exito"], color="#999999", lw=0.8, ls="--", zorder=1)
        suavizadas = [s.rolling(m["ventana_umbral"], min_periods=1).mean() for s in curvas[clave]]
        for s in suavizadas:
            ax.plot(s.index, s.values, color="#9ecae1", lw=0.8, zorder=2)
        media = pd.concat([s.reset_index(drop=True) for s in suavizadas], axis=1).mean(axis=1)
        indice = suavizadas[0].index[:len(media)]
        ax.plot(indice, media.values[:len(indice)], color="#d94801" if clave == mejor else "#08519c", lw=2, zorder=3)
        ax.set_title(f"lr={clave[0]:g}, objetivo cada {clave[1]}", fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
    for ax in axs[-1]:
        ax.set_xlabel("paso de entrenamiento", fontsize=9)
    for fila in axs:
        fila[0].set_ylabel("éxito", fontsize=9)
    fig.suptitle(f"Éxito del test en línea (media móvil de {m['ventana_umbral']} tests). Fino: cada semilla; "
                 f"grueso: su media (naranja: la mejor). Gris: último {m['fraccion_final']:.0%} (la nota)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def imprimir_resumen(configs: pd.DataFrame, m: dict) -> None:
    print(f"\n{int(configs['semillas'].sum())} entrenamientos terminados, {len(configs)} combinaciones.")
    print(f"Ordenadas por éxito medio en el último {m['fraccion_final']:.0%} del entrenamiento (media de semillas):")
    cols = ["lr", "objetivo_cada", "semillas", "nota_exito", "nota_exito_std", "nota_retorno", "tendencia",
            "pasos_umbral", "sobreestimacion"]
    tabla = configs[cols].copy()
    tabla["lr"] = tabla["lr"].map("{:g}".format)               # 0.00005 no cabe en 3 decimales
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 150):
        print(tabla.to_string(index=False))
    mejor = configs.iloc[0]
    print(f"\nMejor: lr={mejor.lr:g}, objetivo cada {int(mejor.objetivo_cada)} pasos -> éxito {mejor.nota_exito:.0%}"
          f" ± {mejor.nota_exito_std:.0%}, retorno {mejor.nota_retorno:.0f}")
    if mejor.tendencia > 0.05:
        print(f"  OJO: su éxito seguía subiendo al final (+{mejor.tendencia:.0%}): el presupuesto puede quedarse corto.")


# ====================================================================== main
def main() -> None:
    parser = argparse.ArgumentParser(description="Barrido de DQN-MLP: lr y frecuencia de la red objetivo.")
    parser.add_argument("--config", default="configs/dqn_mlp.yaml")
    parser.add_argument("--tramo", default="configs/tramo.yaml")
    parser.add_argument("--tanda", choices=["lr", "objetivo"], help="qué hiperparámetro barrer")
    parser.add_argument("--valores", type=float, nargs="+", default=None, help="sustituye a los valores por defecto")
    parser.add_argument("--semillas", type=int, nargs="+", default=SEMILLAS)
    parser.add_argument("--pasos", type=int, default=None, help="sustituye a los del YAML (solo para pruebas)")
    parser.add_argument("--procesos", type=int, default=10, help="entrenamientos a la vez (1 núcleo cada uno)")
    parser.add_argument("--carpeta", default="results/metodos/dqn_mlp/barrido")
    parser.add_argument("--solo-analizar", action="store_true", help="no entrena: solo tablas y figuras")
    args = parser.parse_args()

    base = cargar_config(args.config)
    config_tramo = cargar_config(args.tramo)
    if args.pasos is not None:
        base["pasos"] = args.pasos
    carpeta_barrido = Path(args.carpeta)
    carpeta_barrido.mkdir(parents=True, exist_ok=True)

    if not args.solo_analizar:
        if args.tanda is None:
            parser.error("indica --tanda lr o --tanda objetivo (o --solo-analizar)")
        valores = args.valores or VALORES[args.tanda]
        pendientes = []
        for semilla in args.semillas:
            for v in valores:
                c = copy.deepcopy(base)
                c["semilla"] = semilla
                if args.tanda == "lr":
                    c["hiperparametros"]["lr"] = float(v)
                else:
                    c["hiperparametros"]["objetivo_cada"] = int(v)
                h = c["hiperparametros"]
                carpeta = carpeta_barrido / "combinaciones" / nombre_run(h["lr"], h["objetivo_cada"], semilla)
                if not terminado(carpeta):
                    pendientes.append((c, config_tramo, str(carpeta)))
        total = len(valores) * len(args.semillas)
        print(f"Tanda {args.tanda}: {len(valores)} valores x {len(args.semillas)} semillas = {total} entrenamientos "
              f"de {base['pasos']} pasos. Ya hechos: {total - len(pendientes)}. Pendientes: {len(pendientes)}. "
              f"Procesos: {args.procesos}.")
        t0 = time.perf_counter()
        hechos = 0
        with ProcessPoolExecutor(max_workers=args.procesos) as ejecutor:
            futuros = {ejecutor.submit(lanzar_uno, *p): p[2] for p in pendientes}
            for futuro in as_completed(futuros):
                hechos += 1
                horas = (time.perf_counter() - t0) / 3600
                try:
                    futuro.result()
                    estado = "ok"
                except Exception as e:                      # un fallo no para el resto del barrido
                    estado = f"ERROR: {e!r} (mira su log.txt)"
                resto = horas / hechos * (len(pendientes) - hechos)
                print(f"[{hechos}/{len(pendientes)}] {Path(futuros[futuro]).name} {estado} | "
                      f"{horas:.2f} h transcurridas, quedan ~{resto:.1f} h", flush=True)

    analizar(carpeta_barrido, base)
    print(f"\nResultados en {carpeta_barrido}/ (runs.csv, configuraciones.csv, barrido.png, curvas.png)")


if __name__ == "__main__":
    main()
