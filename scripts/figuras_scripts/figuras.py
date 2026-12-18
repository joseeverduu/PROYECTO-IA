"""Genera TODAS las figuras y tablas de la memoria a partir de los resultados ya guardados.

No entrena ni repite ningún test: lee los CSV y JSON de results/. Solo tres figuras usan el entorno unos
segundos: F1 (dibujar el tramo), F9 (repetir el primer episodio del test de 4 agentes) y A3 (repetir UN episodio de DQN para ver sus valores Q).

Guarda en results/figuras/, una carpeta por apartado; las figuras en PNG y las tablas en CSV y .tex (booktabs):
    1_entorno_y_diseno/
        F1_circuito         el circuito y el tramo (pequeña)
        F1_gymnasium        el circuito tal como lo dibuja Gymnasium, con la vista del coche en la salida
        F1_entorno          el tramo y lo que ve la red
        F2_bar_qlear        rejilla 5 x 5: alpha x intervalos
        F2_bar_dqn_mlp      un parámetro cada vez: lr y pasos entre copias de la red
        T1_hiperparametros  valores usados y su origen
    2_modelo_final/         (parte 1: cada método con el modelo del final del entreno)
        F3_aprendizaje      curvas de aprendizaje de los 5 métodos y los baselines
        F4_politica         política aprendida por Q-learning
        F5_test             éxito por semilla y motivos de fin en el test
        T2_final            métricas del test de todos los métodos
        T6_semillas_final   éxito en el test por semilla, modelos finales
    3_mejor_modelo/         (parte 2: el mejor modelo de cada semilla, elegido en validación; sin Double DQN)
        F7_test_mejor       igual que F5 con los mejores modelos
        F8_final_vs_mejor   éxito medio en el test: modelo final y mejor modelo (sin PPO: es el mismo)
        F9_recorrido        por dónde y a qué velocidad va el agente mediano de cada método
        T4_mejor            métricas del test de los mejores modelos
        T5_semillas         éxito en el test por semilla, final y mejor
    4_generalizacion/
        F6_generalizacion   vueltas completadas por método, con el modelo final y con el mejor
        T3_generalizacion   vueltas a 50 circuitos nuevos, una tabla por versión (final y best)
    anexo/
        A1_sensibilidad     comprobación de lr y de la copia de la red en DQN
        A3_coche_parado     valores Q de DQN cuando el coche se queda parado

La desviación es ENTRE semillas de entrenamiento: poblacional (ddof=0), como en src/evaluacion.py, salvo en
F2_bar_qlear, que muestra la del barrido tal cual (muestral, ddof=1).

Uso:  python scripts/figuras_scripts/figuras.py                  (todo)
      python scripts/figuras_scripts/figuras.py F3 T2            (solo esas)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
from matplotlib.collections import LineCollection

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluacion_scripts.generalizacion import cargar_agente  # noqa: E402
from src.agents.dqn import DQN  # noqa: E402
from src.agents.heuristico import ControladorHeuristico  # noqa: E402
from src.envs.tramo_wrapper import cargar_config, crear_entorno  # noqa: E402
from src.evaluacion import ACCION_DERECHA, ACCION_IZQUIERDA  # noqa: E402

R = Path("results")
SALIDA = R / "figuras"          # main() le añade la subcarpeta del apartado
ANCHO = 6.3                     # pulgadas: ancho del texto en un A4 con márgenes de 2,5 cm

# Un color y un trazo por método, los mismos en todas las figuras. Los cinco se distinguen también con daltonismo
# (comprobado para todas las parejas) y el trazo ayuda si se imprime en gris.
METODOS = {
    "Q-learning": dict(carpetas=[R / f"metodos/qlearning/final/a0.05_i5_s{s}" for s in range(5)], color="#f2a600", trazo="-"),
    "DQN-MLP": dict(carpetas=[R / f"metodos/dqn_mlp/final/s{s}" for s in range(5)], color="#008a17", trazo="-."),
    "DQN": dict(carpetas=[R / f"metodos/dqn/final/s{s}" for s in range(5)], color="#00b894", trazo="-"),
    "Double DQN": dict(carpetas=[R / f"metodos/double_dqn/final/s{s}" for s in range(5)], color="#ec4647", trazo="--"),
    "PPO": dict(carpetas=[R / f"metodos/ppo/final/s{s}" for s in range(5)], color="#257de0", trazo="-"),
}
# Test de cada agente: prefijo de sus archivos test_..., por semilla. En PPO el modelo final ya es el mejor.
TEST_FINAL = {n: [c / "test" for c in m["carpetas"]] for n, m in METODOS.items()}
TEST_MEJOR = {**{n: [R / f"metodos/{c}/best/s{s}/test_mejor" for s in range(5)]
                 for n, c in (("Q-learning", "qlearning"), ("DQN-MLP", "dqn_mlp"), ("DQN", "dqn"))},
              "PPO": TEST_FINAL["PPO"]}
BASELINES = {"Aleatorio": R / "baselines/aleatorio_resumen.json", "Heurístico": R / "baselines/heuristico_resumen.json"}
TINTA, GRIS, REJILLA = "#222222", "#6b6b6b", "#e4e4e4"

# Regla de eficiencia, fijada ANTES de los barridos (sección 'metricas' de los YAML)
UMBRAL, VENTANA = 0.5, 5        # primer paso en que la media de los últimos 5 tests en línea llega al 50 %

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRIS,
    "text.color": TINTA, "axes.labelcolor": TINTA, "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "lines.solid_capstyle": "round",
})


# ====================================================================== utilidades
def leer_json(ruta) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def leer_yaml(ruta) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def historial(carpeta) -> pd.DataFrame:
    h = pd.read_csv(Path(carpeta) / "historial.csv")
    if "paso" not in h:                          # Q-learning se cuenta en episodios: se pasa a pasos
        h["paso"] = h["pasos"].cumsum()
    return h


def tests_en_linea(carpeta) -> pd.DataFrame:
    return historial(carpeta).dropna(subset=["test_exito"])


def pasos_umbral(carpeta) -> float:
    t = tests_en_linea(carpeta)
    ok = t.loc[t["test_exito"].rolling(VENTANA).mean() >= UMBRAL, "paso"]
    return float(ok.iloc[0]) if len(ok) else np.nan


def en_rejilla(curvas: list, log: bool = False, n: int = 400):
    """Lleva las curvas (x, y) de varias semillas a los mismos pasos y devuelve x, media y desviación.
    Solo donde hay datos de TODAS las semillas."""
    ini, fin = max(x.iloc[0] for x, _ in curvas), min(x.iloc[-1] for x, _ in curvas)
    x = np.geomspace(ini, fin, n) if log else np.linspace(ini, fin, n)
    ys = np.array([np.interp(x, cx, cy) for cx, cy in curvas])
    return x, ys.mean(0), ys.std(0)


def guardar_figura(fig, nombre: str) -> None:
    fig.savefig(SALIDA / f"{nombre}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def num(x, dec: int = 1) -> str:
    """Número con coma decimal y punto de millares, como en español (1.273,5)."""
    if x is None or pd.isna(x):
        return "—"
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def media_std(v, dec: int = 1) -> str:
    v = [x for x in v if x is not None and not pd.isna(x)]
    return f"{num(np.mean(v), dec)} ± {num(np.std(v), dec)}" if v else "—"


def guardar_tabla(df: pd.DataFrame, nombre: str, columnas: str) -> None:
    df.to_csv(SALIDA / f"{nombre}.csv", index=False, encoding="utf-8-sig")     # utf-8-sig: Excel lee las tildes

    def tex(x) -> str:
        for a, b in (("%", r"\%"), ("_", r"\_"), ("±", r"$\pm$"), ("−", "$-$"), ("—", "--"), ("γ", r"$\gamma$"),
                     ("λ", r"$\lambda$"), ("ε", r"$\varepsilon$"), ("α", r"$\alpha$"), ("→", r"$\to$"), ("×", r"$\times$")):
            x = str(x).replace(a, b)
        return x
    lineas = [rf"\begin{{tabular}}{{{columnas}}}", r"\toprule", " & ".join(rf"\textbf{{{tex(c)}}}" for c in df) + r" \\",
              r"\midrule"] + [" & ".join(tex(v) for v in fila) + r" \\" for fila in df.values] + [r"\bottomrule", r"\end{tabular}"]
    (SALIDA / f"{nombre}.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(df.to_string(index=False))


# ====================================================================== figuras de la memoria
def F1_circuito() -> None:
    """Solo el circuito y el tramo, pequeño, para el apartado del entorno."""
    config = cargar_config()
    ini, fin = config["circuito"]["inicio"], config["circuito"]["meta"]
    env = crear_entorno(config, observacion="caracteristicas")
    env.reset(seed=0, options={"centrado": True})
    pista = np.array([c[2:4] for c in env.base.track])
    env.close()
    fig, ax = plt.subplots(figsize=(ANCHO * 0.5, 2.0))
    cerrada = np.vstack([pista, pista[:1]])
    ax.plot(*cerrada.T, color="#d9d9d9", lw=4, solid_capstyle="round", label="resto del circuito")
    ax.plot(*pista[ini:fin + 1].T, color="#257de0", lw=4, solid_capstyle="round", label="tramo (103 casillas)")
    centro = pista[ini:fin + 1].mean(0)
    for nombre, a, b in (("C5", 115, 130), ("C6", 131, 141), ("C7", 144, 156), ("C8", 178, 184), ("C9", 185, 199)):
        p = pista[(a + b) // 2]
        cuerda = (pista[a] + pista[b]) / 2 - p                     # hacia el interior de la curva: rótulo al exterior
        d = -cuerda / max(np.linalg.norm(cuerda), 1e-6)
        ax.text(*(p + 20 * d), nombre, ha="center", va="center", fontsize=7, clip_on=False)
    for i, texto, marca in ((ini, "salida", "o"), (fin, "meta", "s")):
        ax.plot(*pista[i], marca, color=TINTA, ms=6, mec="white", mew=1.2, zorder=5)
        d = pista[i] - centro
        ax.annotate(texto, pista[i], xytext=(8 if d[0] > 0 else -8, 7 if d[1] > 0 else -7), textcoords="offset points",
                    ha="left" if d[0] > 0 else "right", va="center", fontsize=7.5, fontweight="bold")
    ax.set_aspect("equal")
    ax.margins(0.08)                                           # sitio para los rótulos de las curvas
    ax.axis("off")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.04), ncol=2,
               handlelength=1.5, columnspacing=1)
    guardar_figura(fig, "F1_circuito")


def F1_gymnasium() -> None:
    """El circuito 1002 tal como lo dibuja Gymnasium, con el coche en la salida del tramo, y en un recuadro la vista
    normal del entorno (la que sigue al coche) en ese mismo momento."""
    import gymnasium.envs.box2d.car_racing as cr
    import pygame
    env = crear_entorno(cargar_config(), observacion="caracteristicas", render_mode="rgb_array")
    env.reset(seed=0, options={"centrado": True})
    b = env.base
    b.t = 1.0                                                  # sin la animación de zoom del primer segundo
    vista = b.render()[:350, 75:525]                           # sin la barra de indicadores de abajo
    # Vista de todo el circuito: el dibujo de la pista de Gymnasium, con otro zoom y sin girar con el coche
    W, H = 1400, 1100
    ventana = cr.WINDOW_W, cr.WINDOW_H
    cr.WINDOW_W, cr.WINDOW_H = W, H                            # para que no recorte lo que cae fuera de 600 x 400
    xy = np.array([c[2:4] for c in b.track])
    lo, hi = xy.min(0) - 25, xy.max(0) + 25
    zoom = min(W / (hi[0] - lo[0]), H / (hi[1] - lo[1]))
    trans = (W / 2 - (lo[0] + hi[0]) / 2 * zoom, H / 2 - (lo[1] + hi[1]) / 2 * zoom)
    b.surf = pygame.Surface((W, H))
    b._render_road(zoom, trans, 0)
    b.car.draw(b.surf, zoom, trans, 0, False)
    completo = np.transpose(pygame.surfarray.array3d(pygame.transform.flip(b.surf, False, True)), (1, 0, 2))
    coche = b.car.hull.position
    coche = (coche[0] * zoom + trans[0], H - (coche[1] * zoom + trans[1]))
    cr.WINDOW_W, cr.WINDOW_H = ventana
    env.close()

    fig, ax = plt.subplots(figsize=(ANCHO * 0.5, ANCHO * 0.5 * H / W))
    ax.imshow(completo)
    ax.plot(*coche, "o", ms=9, mfc="none", mec="white", mew=1.5)
    ax.axis("off")
    x0, y0, ancho = 0.45, 0.29, 0.30                         # dentro del circuito, donde no hay pista
    alto = ancho * 350 / 450 * W / H
    recuadro = ax.inset_axes([x0, y0, ancho, alto])
    recuadro.imshow(vista)
    recuadro.set_xticks([])
    recuadro.set_yticks([])
    for borde in recuadro.spines.values():
        borde.set_visible(True)
        borde.set_color("white")
        borde.set_linewidth(1.5)
    ax.annotate("", xy=coche, xytext=(x0 * W, (1 - y0 - alto) * H), arrowprops=dict(
        arrowstyle="-", color="white", lw=1))
    guardar_figura(fig, "F1_gymnasium")


def F1_entorno() -> None:
    config = cargar_config()
    ini, fin = config["circuito"]["inicio"], config["circuito"]["meta"]
    env = crear_entorno(config, observacion="imagen")
    obs, _ = env.reset(seed=0, options={"centrado": True})
    pista = np.array([c[2:4] for c in env.base.track])
    conductor = ControladorHeuristico()
    while env._casilla_cercana(np.array(env.base.car.hull.position)) < 141:      # hasta la entrada de la horquilla
        obs, *_ = env.step(conductor.elegir_accion(env._caracteristicas()))
    env.close()

    fig = plt.figure(figsize=(ANCHO, 2.5))
    rejilla = fig.add_gridspec(2, 3, width_ratios=[2.15, 1, 1], wspace=0.08, hspace=0.28)
    ax = fig.add_subplot(rejilla[:, 0])
    cerrada = np.vstack([pista, pista[:1]])
    ax.plot(*cerrada.T, color="#d9d9d9", lw=3, label="resto del circuito")
    ax.plot(*pista[ini:fin + 1].T, color="#257de0", lw=4, label="tramo (103 casillas)")
    centro = pista[ini:fin + 1].mean(0)
    for nombre, a, b in (("C5", 115, 130), ("C6", 131, 141), ("C7", 144, 156), ("C8", 178, 184), ("C9", 185, 199)):
        p = pista[(a + b) // 2]
        cuerda = (pista[a] + pista[b]) / 2 - p                     # hacia el interior de la curva: rótulo al exterior
        d = -cuerda / max(np.linalg.norm(cuerda), 1e-6)
        ax.annotate(nombre, p + 17 * d, ha="center", va="center", fontsize=7.5)
    for i, texto, marca in ((ini, "salida", "o"), (fin, "meta", "s")):
        ax.plot(*pista[i], marca, color=TINTA, ms=6, mec="white", mew=1.2, zorder=5)
        d = pista[i] - centro
        ax.annotate(texto, pista[i], xytext=(9 if d[0] > 0 else -9, 6 if d[1] > 0 else -6), textcoords="offset points",
                    ha="left" if d[0] > 0 else "right", va="center", fontsize=7.5, fontweight="bold")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Circuito 1002 y tramo elegido", pad=2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, handlelength=1.5)
    for k in range(4):
        a = fig.add_subplot(rejilla[k // 2, 1 + k % 2])
        a.imshow(obs[k], cmap="gray", vmin=0, vmax=255)
        a.set_title(f"$t-{3 - k}$" if k < 3 else "$t$", fontsize=8, pad=2)
        a.axis("off")
    guardar_figura(fig, "F1_entorno")


# Éxito: criterio con el que se eligió, fijado antes de barrer. Retorno: se muestra como comprobación.
METRICAS_BARRIDO = (("nota_exito", 100, "Éxito medio (%)\nen el último 20%", 100), ("nota_retorno", 1, "Retorno medio\nen el último 20%", 1200))


def F2_bar_qlear() -> None:
    """Los mapas de calor de scripts/qlearning_scripts/qlearning_barrido.py (mismo estilo y títulos), sin el de episodios hasta el 50 %."""
    c = pd.read_csv(R / "metodos/qlearning/barrido/configuraciones.csv")
    paneles = (("nota_exito", "Éxito medio en el último 20%", "{:.0%}"),
               ("nota_retorno", "Retorno medio en el último 20%", "{:.0f}"))
    with plt.style.context("default"):
        fig, ejes = plt.subplots(1, 2, figsize=(11.3, 5.2))
        for ax, (col, titulo, formato) in zip(ejes, paneles):
            media = c.pivot(index="alpha", columns="intervalos", values=col)
            std = c.pivot(index="alpha", columns="intervalos", values=f"{col}_std")
            fig.colorbar(ax.imshow(media.values, cmap="Blues", aspect="auto"), ax=ax, shrink=0.85)
            minimo, maximo = media.values.min(), media.values.max()
            for (i, j), v in np.ndenumerate(media.values):
                oscura = (v - minimo) / (maximo - minimo) > 0.55
                ax.text(j, i, f"{formato.format(v)}\n± {formato.format(std.values[i, j])}", ha="center", va="center",
                        fontsize=8.5, color="white" if oscura else "#1a1a1a")
            ax.set_xticks(range(media.shape[1]), media.columns)
            ax.set_yticks(range(media.shape[0]), [f"{a:g}" for a in media.index])
            ax.set(xlabel="intervalos por característica", ylabel="alpha (tasa de aprendizaje)")
            ax.set_title(titulo, fontsize=10)
        mejor = c.iloc[0]
        fig.suptitle("Barrido de Q-learning (media de 3 semillas, test en línea con semillas de validación). "
                     f"Mejor: alpha={mejor.alpha:g}, {int(mejor.intervalos)} intervalos", fontsize=11)
        fig.tight_layout()
        guardar_figura(fig, "F2_bar_qlear")


def F2_bar_dqn_mlp() -> None:
    fig, ejes = plt.subplots(2, 2, figsize=(ANCHO, 4), sharex="col", sharey="row")
    c, runs = (pd.read_csv(R / f"metodos/dqn_mlp/barrido/{n}.csv") for n in ("configuraciones", "runs"))
    columnas = (("lr", "objetivo_cada", 1000, 0.0005, "1. Cambia la tasa de aprendizaje", "lr de Adam (copia de la red cada 1.000 pasos)"),
                ("objetivo_cada", "lr", 0.0005, 1000, "2. Cambia la copia de la red", "pasos entre copias de la red (lr = 0,0005)"))
    for fila, (metrica, escala, nombre, maximo) in zip(ejes, METRICAS_BARRIDO):
        for ax, (col, fijo, valor, elegido, _, _) in zip(fila, columnas):
            d = c[np.isclose(c[fijo], valor)].sort_values(col)
            r = runs[np.isclose(runs[fijo], valor)]
            pos = {v: k for k, v in enumerate(d[col])}
            ax.plot([pos[v] for v in r[col]], escala * r[metrica], "o", color="#9dc8f7", ms=4.5, label="cada semilla")
            ax.plot(range(len(d)), escala * d[metrica], "-o", color="#2370cd", lw=1.8, ms=5, label="media (3 semillas)")
            ax.plot(pos[elegido], escala * d[d[col] == elegido][metrica], "o", ls="", ms=11, mfc="none", mec=TINTA, mew=1.3, label="elegido")
            ax.set_xticks(range(len(d)), [f"{v:.5f}".rstrip("0").replace(".", ",") if col == "lr" else num(v, 0) for v in d[col]])
            ax.set_ylim(-0.05 * maximo, 1.05 * maximo)
        fila[0].set_ylabel(nombre)
    for k, (*_, titulo, eje) in enumerate(columnas):
        ejes[0, k].set_title(titulo)
        ejes[1, k].set_xlabel(eje)
    ejes[1, 0].yaxis.set_major_formatter(lambda v, _: num(v, 0))
    fig.suptitle("DQN-MLP: barrido de un parámetro cada vez", fontsize=10, fontweight="bold")
    fig.align_ylabels(ejes[:, 0])
    fig.tight_layout(w_pad=1.2)
    fig.legend(*ejes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
    guardar_figura(fig, "F2_bar_dqn_mlp")


def F3_aprendizaje() -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(ANCHO, 2.75))
    for nombre, m in METODOS.items():
        entreno, test = [], []
        for c in m["carpetas"]:
            h = historial(c)
            r = h["retorno"].rolling(50).mean()
            entreno.append((h["paso"][r.notna()], r.dropna()))
            t = h.dropna(subset=["test_exito"])
            e = 100 * t["test_exito"].rolling(VENTANA, min_periods=1).mean()
            test.append((t["paso"], e))
        for ax, curvas in ((a1, entreno), (a2, test)):
            x, media, std = en_rejilla(curvas, log=True)
            tope = 100 if ax is a2 else np.inf
            ax.fill_between(x, np.maximum(media - std, 0 if ax is a2 else -np.inf), np.minimum(media + std, tope),
                            color=m["color"], alpha=0.13, lw=0)
            ax.plot(x, media, m["trazo"], color=m["color"], lw=1.8, label=nombre)
    base = {n: leer_json(r) for n, r in BASELINES.items()}
    for nombre, trazo in (("Heurístico", (0, (5, 2))), ("Aleatorio", (0, (1, 1.5)))):
        a1.axhline(base[nombre]["retorno_media"], color=TINTA, lw=1, ls=trazo, label=nombre)
        a2.axhline(100 * base[nombre]["tasa_exito"], color=TINTA, lw=1, ls=trazo)
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_xlim(1e4, 4.2e6)
        ax.set_xlabel("pasos de entrenamiento (escala logarítmica)")
    a1.set(title="Entrenamiento (con exploración)", ylabel="retorno por episodio")
    a2.set(title="Test en línea (política voraz)", ylabel="episodios que llegan a meta (%)", ylim=(-3, 103))
    fig.tight_layout(w_pad=1.2)
    fig.legend(*a1.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=7,
               columnspacing=1.1, handlelength=2, title="media de 5 semillas; banda: ± 1 desviación entre semillas",
               title_fontsize=7.5)
    guardar_figura(fig, "F3_aprendizaje")


def F4_politica(semilla: int = 4, velocidad: int = 1, minimo: int = 1000) -> None:
    """Corte de la tabla Q de 4 dimensiones: posición lateral x rumbo para cada curvatura, en el intervalo de velocidad 10-27
    (la media del test es 16,6). Se usa la semilla de éxito mediano (s4, 96 %). Los estados con menos de
    'minimo' visitas van en blanco: su acción apenas está aprendida."""
    carpeta = METODOS["Q-learning"]["carpetas"][semilla]
    datos = np.load(carpeta / "modelo.npz")
    mejor, visitas = datos["q"].argmax(-1), datos["visitas"]
    simbolos = {0: ("·", "#ececec", "nada"), ACCION_IZQUIERDA: ("←", "#b6d5f8", "izquierda"),
                ACCION_DERECHA: ("→", "#fbd0b8", "derecha"), 3: ("▲", "#b5e8dc", "gas"), 4: ("■", "#f7b9b9", "freno")}
    titulos = ["curva cerrada\na la derecha", "curva suave\na la derecha", "recta", "curva suave\na la izquierda",
               "curva cerrada\na la izquierda"]
    n = mejor.shape[0]
    fig, ejes = plt.subplots(1, 5, figsize=(ANCHO, 1.95), sharey=True)
    # características con + = izquierda: se invierte para que la izquierda quede a la izquierda del dibujo;
    # las curvas se ordenan de izquierda a derecha igual
    for ax, k in zip(ejes, reversed(range(n))):
        for lat in range(n):
            for rumbo in range(n):
                x, y = n - 1 - lat, rumbo
                if visitas[lat, rumbo, velocidad, k] >= minimo:
                    s, color, _ = simbolos[int(mejor[lat, rumbo, velocidad, k])]
                    ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc=color, ec="white", lw=1.2))
                    ax.text(x, y, s, ha="center", va="center", fontsize=8, family="DejaVu Sans")
                else:
                    ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc="white", ec=REJILLA, lw=0.6))
        ax.set(xlim=(-.5, n - .5), ylim=(-.5, n - .5), aspect="equal", title=titulos[k])
        ax.title.set_fontsize(7.5)
        ax.set_xticks([0, 2, 4], ["izda.", "centro", "dcha."], fontsize=6.5)
        ax.set_yticks([0, 2, 4], ["dcha.", "recto", "izda."], fontsize=6.5)
        ax.tick_params(length=0)
        ax.grid(False)
        ax.spines[:].set_visible(False)
    ejes[0].set_ylabel("el coche apunta a...")
    fig.supxlabel("posición del coche en la pista", fontsize=8, y=0.09)
    marcas = [plt.Rectangle((0, 0), 1, 1, fc=c) for _, c, _ in simbolos.values()] + \
             [plt.Rectangle((0, 0), 1, 1, fc="white", ec="#bbbbbb", lw=0.6)]
    fig.legend(marcas, [f"{s} {t}" for s, _, t in simbolos.values()] + [f"menos de {num(minimo, 0)} visitas"], loc="upper center",
               bbox_to_anchor=(0.5, 0.06), ncol=6, prop={"family": "DejaVu Sans", "size": 7}, handlelength=1.2)
    fig.subplots_adjust(wspace=0.08, bottom=0.2)
    guardar_figura(fig, "F4_politica")


def F5_test() -> None:
    _figura_test(TEST_FINAL, "F5_test")


def F7_test_mejor() -> None:
    _figura_test(TEST_MEJOR, "F7_test_mejor", ampliada=True)


def _figura_test(tests: dict, archivo: str, ampliada: bool = False) -> None:
    """ampliada: éxito desde el 80 % y, a la derecha, cuántos episodios fallan y por qué."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(ANCHO, 0.55 + 0.35 * len(tests)), sharey=True, width_ratios=[1, 1.15])
    motivos = {"meta": ("llega a meta", "#dfe3e8"), "tiempo": ("se acaba el tiempo", "#6a4ce2"),
               "fuera_pista": ("sale de la pista", "#f47230"),
               "meta_sin_minimo": ("llega con < 90 % de las casillas", "#7d7d7d")}
    if ampliada:
        del motivos["meta"]
    nombres = list(tests)[::-1]
    desvio = np.linspace(-0.26, 0.26, 5)           # las 5 semillas separadas en vertical: hay varias con el mismo valor
    for y, nombre in enumerate(nombres):
        episodios = [pd.read_csv(f"{t}_episodios.csv") for t in tests[nombre]]
        exito = [100 * e["llega_meta"].mean() for e in episodios]
        a1.plot([min(exito), max(exito)], [y, y], color="#cfcfcf", lw=1.2, zorder=1)
        a1.plot(exito, y + desvio, "o", color=METODOS[nombre]["color"], ms=5.5, mec="white", mew=0.8, zorder=3)
        a1.plot([np.mean(exito)] * 2, [y - 0.32, y + 0.32], color=TINTA, lw=1.6, zorder=2)
        todos = pd.concat(episodios)["motivo_fin"]     # 1 episodio de DQN (fin_carracing, 0,2 %) no se dibuja
        izquierda = 0.0
        for motivo, (_, color) in motivos.items():
            pct = (todos == motivo).sum() if ampliada else 100 * (todos == motivo).mean()
            a2.barh(y, pct, left=izquierda, height=0.55, color=color, edgecolor="white", lw=1)
            if pct >= (1 if ampliada else 6):
                a2.text(izquierda + pct / 2, y, f"{pct:.0f}", ha="center", va="center", fontsize=7,
                        color=TINTA if motivo in ("meta", "fuera_pista") else "white")
            izquierda += pct
        if ampliada:
            a2.text(izquierda + 0.5, y, f"{izquierda:.0f} fallos", va="center", fontsize=8, fontweight="bold")
    a1.axvline(100 * leer_json(BASELINES["Heurístico"])["tasa_exito"], color=TINTA, lw=1, ls=(0, (5, 2)), zorder=0)
    a1.set_yticks(range(len(nombres)), nombres)
    a1.set(xlim=(0, 104), title="Éxito de cada semilla (100 episodios)", xlabel="episodios que llegan a meta (%)")
    a2.set(xlim=(0, 100), title="Cómo acaban los 500 episodios", xlabel="episodios (%)")
    if ampliada:
        a1.set(xlim=(80, 101))
        a1.set_xticks(range(80, 101, 5))
        a2.set(xlim=(0, 26), title="Episodios fallados, de 500", xlabel="", xticks=[])
        a2.spines["bottom"].set_visible(False)
    a1.grid(axis="y", visible=False)
    a2.grid(False)
    for ax in (a1, a2):
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=1)
    linea = lambda **k: plt.Line2D([], [], **k)  # noqa: E731
    fig.legend([linea(marker="o", ls="", color=GRIS, ms=5), linea(color=TINTA, lw=1.6), linea(color=TINTA, lw=1, ls="--")],
               ["una semilla", "media", "heurístico"], loc="upper center", bbox_to_anchor=(0.3, 0.03), ncol=3,
               columnspacing=1, handlelength=1.5)
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for _, c in motivos.values()], [t for t, _ in motivos.values()],
               loc="upper center", bbox_to_anchor=(0.76, 0.03), ncol=2, columnspacing=1, handlelength=1.2)
    guardar_figura(fig, archivo)


def exito_por_semilla(tests: list) -> np.ndarray:
    return np.array([100 * leer_json(f"{t}_resumen.json")["tasa_exito"] for t in tests])


def F8_final_vs_mejor() -> None:
    """Dos columnas por método: éxito medio en el test (5 semillas) del modelo final y del mejor."""
    fig, ax = plt.subplots(figsize=(ANCHO, 2.7))
    nombres = [n for n in TEST_MEJOR if n != "PPO"]       # en PPO el modelo final ya es el mejor: nada que comparar
    for x, nombre in enumerate(nombres):
        for dx, tests, alpha in ((-0.2, TEST_FINAL, 0.4), (0.2, TEST_MEJOR, 1)):
            media = exito_por_semilla(tests[nombre]).mean()
            ax.bar(x + dx, media, width=0.37, color=METODOS[nombre]["color"], alpha=alpha, lw=0)
            ax.text(x + dx, media + 1.5, f"{num(media, 0)} %", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(nombres)), nombres, fontsize=9)
    ax.set(ylim=(0, 110), ylabel="episodios que llegan a meta (%)")
    ax.set_yticks(range(0, 101, 25))
    ax.grid(False)
    ax.tick_params(axis="x", length=0)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=GRIS, alpha=a, lw=0) for a in (0.4, 1)], ["modelo final", "mejor modelo"],
               loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2)
    guardar_figura(fig, "F8_final_vs_mejor")


def semilla_mediana(tests: list) -> int:
    """Semilla de éxito mediano en el test; los empates se ordenan por retorno medio."""
    resumenes = [leer_json(f"{t}_resumen.json") for t in tests]
    orden = sorted(range(len(tests)), key=lambda i: (resumenes[i]["tasa_exito"], resumenes[i]["retorno_media"]))
    return orden[len(orden) // 2]


def F9_recorrido(episodio: int = 0) -> None:
    """Por dónde va y a qué velocidad el agente mediano de cada método (mejor modelo), en el mismo episodio del test."""
    config = cargar_config()
    ini, fin = config["circuito"]["inicio"], config["circuito"]["meta"]
    recorridos = {}
    for nombre, tests in TEST_MEJOR.items():
        s = semilla_mediana(tests)
        carpeta = tests[s].parent
        metodo = {"Q-learning": "qlearning", "PPO": "ppo"}.get(nombre, "dqn")
        politica, observacion, _ = cargar_agente(metodo, str(carpeta), mejor=nombre != "PPO")
        env = crear_entorno(config, observacion=observacion)
        obs, info = env.reset(seed=config["evaluacion"]["semilla_inicial"] + episodio)
        puntos, acabado = [[*env.base.car.hull.position, info["velocidad"]]], False
        while not acabado:
            obs, _, terminado, cortado, info = env.step(politica(obs))
            puntos.append([*env.base.car.hull.position, info["velocidad"]])
            acabado = terminado or cortado
        centros, rumbos = env.centros[ini:fin + 1], env.rumbos[ini:fin + 1]
        env.close()
        guardado = pd.read_csv(f"{tests[s]}_episodios.csv").iloc[episodio]
        igual = guardado["motivo_fin"] == info["motivo_fin"] and guardado["pasos"] == len(puntos) - 1
        print(f"   {nombre} s{s}: {info['motivo_fin']} en {guardado['tiempo_s']:.1f} s; igual que en el test guardado: {igual}")
        recorridos[nombre] = (s, guardado["tiempo_s"], np.array(puntos))

    normal = np.column_stack([-np.sin(rumbos), np.cos(rumbos)]) * TRACK_WIDTH
    pista = np.vstack([centros + normal, (centros - normal)[::-1]])
    tope = max(p[:, 2].max() for *_, p in recorridos.values())
    fig, ejes = plt.subplots(2, 2, figsize=(ANCHO, 4.6), layout="constrained")
    for ax, (nombre, (s, tiempo, p)) in zip(ejes.flat, recorridos.items()):
        ax.fill(*pista.T, color="#e3e3e3", lw=0)
        linea = LineCollection(np.stack([p[:-1, :2], p[1:, :2]], axis=1), cmap="plasma", lw=2.2, capstyle="round")
        linea.set_array(p[1:, 2])
        linea.set_clim(0, tope)
        ax.add_collection(linea)
        ax.plot(*p[0, :2], "o", color=TINTA, ms=6, mec="white", mew=1)
        ax.plot(*p[-1, :2], "s", color=TINTA, ms=6, mec="white", mew=1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{nombre}: {num(tiempo, 1)} s", fontweight="bold", fontsize=9.5)
    fig.colorbar(linea, ax=ejes, shrink=0.6, pad=0.02).set_label("velocidad")
    fig.legend([plt.Line2D([], [], marker=m, ls="", color=TINTA, ms=6, mec="white") for m in "os"], ["salida", "meta"],
               loc="outside lower center", ncol=2)
    guardar_figura(fig, "F9_recorrido")


def F6_generalizacion() -> None:
    """Vueltas completadas en 50 circuitos nuevos: barra = media de las 3 semillas, puntos = cada semilla."""
    datos = {}
    for version in ("final", "best"):
        ruta = R / "generalizacion" / version / "csv/circuitos_todos.csv"
        if ruta.exists():
            d = pd.read_csv(ruta)
            datos[version] = {m: 100 * g.groupby("agente")["llega_meta"].mean().values for m, g in d.groupby("metodo")}
    fig, ax = plt.subplots(figsize=(ANCHO, 2.9))
    grupos = (("ven 4 características", ("Heurístico", "Q-learning", "DQN-MLP")), ("ven la imagen", ("DQN", "PPO")))
    y, marcas, rotulos = 0.0, [], []
    for grupo, metodos in grupos:
        arriba = y
        for metodo in metodos:
            color = METODOS[metodo]["color"] if metodo in METODOS else GRIS
            # el heurístico no se entrena y en PPO el modelo final ya es el mejor: una sola barra
            versiones = ("best",) if metodo in ("Heurístico", "PPO") else ("final", "best")
            for k, version in enumerate(versiones):
                exito = datos.get(version, {}).get(metodo)
                if exito is None:
                    continue
                yb = y + (k - (len(versiones) - 1) / 2) * 0.4
                ax.barh(yb, exito.mean(), height=0.34, color=color, alpha=0.4 if version == "final" else 1, lw=0)
                if len(exito) > 1:
                    ax.plot(exito, [yb] * len(exito), "o", color="white", mec=TINTA, mew=0.8, ms=4, zorder=3)
                claro = version == "final" or metodo in ("Q-learning", "DQN")       # texto oscuro sobre barra clara
                # si una semilla casi no completa vueltas, su punto taparía el número: se corre a la derecha
                ax.text(1.5 if min(exito) > 14 else min(exito) + 3, yb, f"{num(exito.mean(), 0)} %", va="center_baseline", fontsize=7.5, fontweight="bold",
                        color=TINTA if claro else "white")
            marcas.append(y)
            rotulos.append(metodo)
            y += 1
        ax.text(113, (arriba + y - 1) / 2, grupo, rotation=270, ha="center", va="center", fontsize=8)
        ax.plot([110, 110], [arriba - 0.4, y - 0.6], color=GRIS, lw=1, clip_on=False)
        y += 0.35
    ax.set_yticks(marcas, rotulos)
    ax.invert_yaxis()
    ax.set(xlim=(0, 115), xlabel="vueltas completadas en 50 circuitos nuevos (%)")
    ax.set_xticks(range(0, 101, 20))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    parche = lambda a: plt.Rectangle((0, 0), 1, 1, fc=GRIS, alpha=a, lw=0)  # noqa: E731
    fig.legend([parche(0.4), parche(1), plt.Line2D([], [], marker="o", ls="", color="white", mec=TINTA, mew=0.8, ms=4)],
               ["modelo final", "mejor modelo", "cada semilla (3)"], loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
    guardar_figura(fig, "F6_generalizacion")


# ====================================================================== figuras del anexo
def A1_sensibilidad() -> None:
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO, 2.4), sharey=True)
    s = R / "metodos/dqn/comprobacion"
    base = R / "metodos/dqn/final/s0"
    grupos = (("Tasa de aprendizaje (lr)", (("0,00005", s / "lr5e-05_s0"), ("0,0001 (usado)", base), ("0,00025", s / "lr0.00025_s0"))),
              ("Pasos entre copias de la red", (("1.000", s / "c1000_s0"), ("5.000 (usado)", base), ("10.000", s / "c10000_s0"))))

    def curva(carpeta):
        t = tests_en_linea(carpeta)
        return t["paso"] / 1e6, 100 * t["test_exito"].rolling(VENTANA, min_periods=1).mean()
    for ax, (titulo, runs) in zip(ejes, grupos):
        for i in range(1, 5):
            ax.plot(*curva(R / f"metodos/dqn/final/s{i}"), color="#d0d0d0", lw=1,
                    label="usado, otras 4 semillas" if i == 1 else None)
        for (etiqueta, carpeta), color, trazo in zip(runs, ("#f47230", TINTA, "#257de0"), ("--", "-", "-.")):
            ax.plot(*curva(carpeta), trazo, color=color, lw=1.7, label=etiqueta)
        ax.set(title=titulo, xlabel="millones de pasos", ylim=(-3, 103))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, columnspacing=1)
        ax.xaxis.set_major_formatter(lambda v, _: num(v, 1))
    ejes[0].set_ylabel("éxito del test en línea (%)")
    fig.tight_layout(w_pad=1.2)
    guardar_figura(fig, "A1_sensibilidad")


def A3_coche_parado(semilla_agente: int = 2, episodio: int = 4) -> None:
    carpeta = R / f"metodos/dqn/final/s{semilla_agente}"
    config = leer_yaml(carpeta / "config.yaml")
    if not torch.cuda.is_available():
        config["dqn"]["dispositivo"] = "cpu"
    env = crear_entorno(config["tramo"], observacion="imagen")
    agente = DQN(env, config["dqn"])
    agente.read_model(carpeta / "modelo.pt")
    obs, _ = env.reset(seed=config["tramo"]["evaluacion"]["semilla_inicial"] + episodio)
    filas, fin = [], False
    while not fin:
        q = agente.valores_q(obs)
        obs, _, terminado, cortado, info = env.step(int(q.argmax()))
        filas.append([*q, info["velocidad"]])
        fin = terminado or cortado
    env.close()
    print(f"   episodio {episodio} de DQN s{semilla_agente}: {info['motivo_fin']}, {info['casillas_pisadas']} casillas")
    datos = np.array(filas)
    quieto = int(np.max(np.nonzero(datos[:, 5] > 0.5)[0])) + 1       # primer paso a partir del cual ya no se mueve
    a, b = max(quieto - 35, 0), min(quieto + 35, len(datos))
    t = np.arange(a, b)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ANCHO * 0.75, 3), sharex=True, height_ratios=[1, 1.7])
    a1.plot(t, datos[a:b, 5], color=TINTA, lw=1.6)
    a1.set_ylabel("velocidad")
    estilos = {4: ("freno", "#ec4647", "-", 2.2), 3: ("gas", "#008a17", "-", 1.8), 0: ("nada", GRIS, ":", 1.4),
               ACCION_IZQUIERDA: ("izquierda", "#257de0", "--", 1.2), ACCION_DERECHA: ("derecha", "#f47230", "-.", 1.2)}
    for accion, (nombre, color, trazo, lw) in estilos.items():
        a2.plot(t, datos[a:b, accion], trazo, color=color, lw=lw, label=nombre)
    for ax in (a1, a2):
        ax.axvline(quieto, color=GRIS, lw=0.8, ls=(0, (4, 3)))
    a1.annotate("el coche se para", (quieto, datos[a:b, 5].max() * 0.85), xytext=(5, 0), textcoords="offset points", fontsize=7.5)
    a2.set(xlabel="paso del episodio", ylabel="valor Q")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=5, columnspacing=1, handlelength=1.8)
    fig.tight_layout(h_pad=0.5)
    guardar_figura(fig, "A3_coche_parado")


# ====================================================================== tablas
def T1_hiperparametros() -> None:
    q, mlp, dqn, ppo = (leer_yaml(f"configs/{n}.yaml") for n in ("qlearning", "dqn_mlp", "dqn", "ppo"))
    hq, hm, hd, hp = (c["hiperparametros"] for c in (q, mlp, dqn, ppo))
    atari, barrido = "bibliografía (DQN en Atari)", "barrido (5 valores × 3 semillas)"
    cnn_ppo = "bibliografía (PPO en Atari)"
    g = lambda v: f"{v:.6f}".rstrip("0").replace(".", ",")  # noqa: E731
    filas = [
        ("Q-learning", "tasa de aprendizaje α", g(hq["alpha"]), "barrido (5 × 5 valores, 3 semillas)"),
        ("Q-learning", "intervalos por característica", q["discretizacion"]["intervalos"], "barrido (5 × 5 valores, 3 semillas)"),
        ("Q-learning", "episodios", num(q["episodios"], 0), "piloto"),
        ("DQN-MLP", "lr", g(hm["lr"]), barrido),
        ("DQN-MLP", "pasos entre copias de la red", num(hm["objetivo_cada"], 0), barrido),
        ("DQN-MLP", "tamaño del lote", hm["tamano_lote"], "valor habitual, no barrido"),
        ("DQN-MLP", "pasos de entrenamiento", num(mlp["pasos"], 0), "piloto"),
        ("DQN y Double DQN", "lr", g(hd["lr"]), atari + " + comprobación"),
        ("DQN y Double DQN", "pasos entre copias de la red", num(hd["objetivo_cada"], 0), "intermedio de los publicados + comprobación"),
        ("DQN y Double DQN", "tamaño del lote", hd["tamano_lote"], atari),
        ("DQN y Double DQN", "pasos de entrenamiento", num(dqn["pasos"], 0), "piloto"),
        ("PPO", "lr (baja hasta 0)", g(hp["lr"]), cnn_ppo),
        ("PPO", "clip (baja hasta 0)", g(hp["clip"]), cnn_ppo),
        ("PPO", "entornos × pasos por tanda", f"{hp['n_entornos']} × {hp['pasos_por_entorno']}", cnn_ppo),
        ("PPO", "λ de GAE", g(hp["lambda_gae"]), cnn_ppo),
        ("PPO", "escala de la recompensa", f"1/{hp['escala_recompensa']}", "prueba propia"),
        ("PPO", "pasos de entrenamiento", num(ppo["pasos"], 0), "piloto"),
        ("Todos", "descuento γ", g(hq["gamma"]), "valor habitual, no barrido"),
        ("Todos menos PPO", "ε inicial → final", f"1 → {g(hq['epsilon_min'])}", "valor habitual, no barrido"),
    ]
    guardar_tabla(pd.DataFrame(filas, columns=["Método", "Hiperparámetro", "Valor", "Origen"]), "T1_hiperparametros", "llrl")


METRICAS_TEST = (("Éxito (%)", "tasa_exito", 100, 1), ("Retorno", "retorno_media", 1, 0), ("Tiempo hasta meta (s)", "tiempo_meta_media", 1, 1),
            ("Velocidad media", "velocidad_media", 1, 1), ("Salidas de pista por episodio", "salidas_pista_media", 1, 2),
            ("Cambios de volante por s", "cambios_volante_por_s", 1, 2), ("Distancia al centro en rectas", "lateral_rectas", 1, 2))


def T2_final() -> None:
    """Métricas en filas y métodos en columnas. El heurístico es un solo agente sin entrenar: va sin ±.
    El aleatorio no se incluye (0 % de éxito, retorno −198): se cita en el texto y sale en F3."""
    metricas = METRICAS_TEST
    tabla = {"Métrica": [m[0] for m in metricas] + ["Q predicho − retorno real", "Pasos hasta el 50 % (miles)",
                                                    "Pasos de entrenamiento (miles)", "Minutos por entrenamiento"]}
    for nombre in ("Heurístico",):
        r = leer_json(BASELINES[nombre])
        tabla[nombre] = [num(None if r.get(k) is None else f * r[k], dec) for _, k, f, dec in metricas] + ["—"] * 4
    for nombre, m in METODOS.items():
        rs = [leer_json(c / "test_resumen.json") for c in m["carpetas"]]
        costes = [leer_json(c / "coste.json") for c in m["carpetas"]]
        valores = [media_std([f * r[k] if r.get(k) is not None else None for r in rs], dec) for _, k, f, dec in metricas]
        semillas = pd.read_csv(m["carpetas"][0].parent / "test_semillas.csv")
        valores.append(media_std(semillas["sobreestimacion"], 0) if "sobreestimacion" in semillas else "—")
        umbral = [pasos_umbral(c) / 1000 for c in m["carpetas"]]
        assert not np.isnan(umbral).any(), f"{nombre}: alguna semilla no llega al umbral"
        valores += [media_std(umbral, 0), num(np.mean([c["pasos"] for c in costes]) / 1000, 0), num(np.mean([c["minutos"] for c in costes]), 0)]
        tabla[nombre] = valores
    guardar_tabla(pd.DataFrame(tabla), "T2_final", "l" + "r" * (len(tabla) - 1))


def T4_mejor() -> None:
    tabla = {"Métrica": [m[0] for m in METRICAS_TEST] + ["Q predicho − retorno real", "Paso del modelo elegido (miles)"]}
    for nombre, tests in TEST_MEJOR.items():
        rs = [leer_json(f"{t}_resumen.json") for t in tests]
        valores = [media_std([f * r[k] for r in rs], dec) for _, k, f, dec in METRICAS_TEST]
        valores.append(media_std([r["sobreestimacion"] for r in rs], 0) if "sobreestimacion" in rs[0] else "—")
        valores.append("final" if nombre == "PPO" else media_std([leer_json(t.parent / "mejor.json")["paso"] / 1000 for t in tests], 0))
        tabla[nombre] = valores
    guardar_tabla(pd.DataFrame(tabla), "T4_mejor", "l" + "r" * (len(tabla) - 1))


def T6_semillas_final() -> None:
    filas = []
    for nombre, tests in TEST_FINAL.items():
        e = exito_por_semilla(tests)
        filas.append([nombre, *(num(x, 0) for x in e), media_std(e)])
    guardar_tabla(pd.DataFrame(filas, columns=["Método", "s0", "s1", "s2", "s3", "s4", "Éxito (%)"]),
                  "T6_semillas_final", "lrrrrrr")


def T5_semillas() -> None:
    filas = []
    for nombre in TEST_MEJOR:
        for etiqueta, tests in (("final", TEST_FINAL[nombre]), ("mejor", TEST_MEJOR[nombre])):
            if nombre == "PPO" and etiqueta == "final":
                continue
            e = exito_por_semilla(tests)
            filas.append([nombre, "final = mejor" if nombre == "PPO" else etiqueta, *(num(x, 0) for x in e), media_std(e)])
    guardar_tabla(pd.DataFrame(filas, columns=["Método", "Modelo", "s0", "s1", "s2", "s3", "s4", "Éxito (%)"]),
                  "T5_semillas", "llrrrrrr")


def T3_generalizacion() -> None:
    """Una tabla por versión: modelos finales y mejores modelos (si ya se ha hecho el experimento)."""
    for version in ("final", "best"):
        ruta = R / "generalizacion" / version / "tabla_generalizacion.csv"
        if ruta.exists():
            _tabla_generalizacion(pd.read_csv(ruta), f"T3_generalizacion_{version}")


def _tabla_generalizacion(g: pd.DataFrame, nombre: str) -> None:
    filas = [(r["metodo"], int(r["agentes"]), int(r["vueltas"]),
              num(r["exito_media_%"]) + ("" if pd.isna(r["exito_std_%"]) else f" ± {num(r['exito_std_%'])}"),
              num(r["pct_vuelta_media"]), num(r["tiempo_vuelta_s (solo completadas)"])) for _, r in g.iterrows()]
    guardar_tabla(pd.DataFrame(filas, columns=["Método", "Agentes", "Vueltas", "Vueltas completadas (%)", "Vuelta recorrida (%)",
                                               "Tiempo por vuelta completada (s)"]), nombre, "lrrrrr")


APARTADOS = {
    "1_entorno_y_diseno": (F1_circuito, F1_gymnasium, F1_entorno, F2_bar_qlear, F2_bar_dqn_mlp, T1_hiperparametros),
    "2_modelo_final": (F3_aprendizaje, F4_politica, F5_test, T2_final, T6_semillas_final),
    "3_mejor_modelo": (F7_test_mejor, F8_final_vs_mejor, F9_recorrido, T4_mejor, T5_semillas),
    "4_generalizacion": (F6_generalizacion, T3_generalizacion),
    "anexo": (A1_sensibilidad, A3_coche_parado),
}


def main() -> None:
    global SALIDA
    base = SALIDA
    codigos = {f.__name__.split("_")[0] for funciones in APARTADOS.values() for f in funciones}     # F1, F2, T1...
    pedidas = {a.upper() for a in sys.argv[1:]} or codigos
    if pedidas - codigos:
        sys.exit(f"No existe: {', '.join(sorted(pedidas - codigos))}. Opciones: {', '.join(sorted(codigos))}")
    for apartado, funciones in APARTADOS.items():
        SALIDA = base / apartado
        for f in funciones:
            if f.__name__.split("_")[0] in pedidas:
                SALIDA.mkdir(parents=True, exist_ok=True)
                print(f"-> {apartado}/{f.__name__}")
                f()
    print(f"\nGuardado en {base}/")


if __name__ == "__main__":
    main()
