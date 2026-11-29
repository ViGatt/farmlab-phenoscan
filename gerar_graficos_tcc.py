# Gera gráficos pro TCC


import sys
import csv
import os
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent / "src"))
from config import PROCESSED_DIR, OUTPUTS_DIR, TALHOES, FASES_SAFRA

# =====================================================================
# CONFIGURAÇÕES GERAIS DE ESTILO
# =====================================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.8,
})

CORES_TALHOES = {
    "silagem_conv": "#1f77b4",
    "grao_40":      "#d62728",
    "grao_conv":    "#2ca02c",
    "silagem_40":   "#ff7f0e",
}

NOMES_TALHOES = {
    "silagem_conv": "Silagem Convencional",
    "grao_40":      "Grão 4.0 (Regenerativo)",
    "grao_conv":    "Grão Convencional",
    "silagem_40":   "Silagem 4.0 (Regenerativo)",
}

OUT_DIR = OUTPUTS_DIR / "graficos_tcc"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================================
# NUMERAÇÃO DE FIGURAS — ajuste conforme o último número usado nos
# capítulos anteriores do TCC (padrão: começa na Figura 6)
# =====================================================================
FIGURA_INICIO = 6   # ← altere aqui se necessário
FIG = {
    "serie_ndvi":       FIGURA_INICIO,
    "nuvens":           FIGURA_INICIO + 1,
    "metricas":         FIGURA_INICIO + 2,
    "curva_treino":     FIGURA_INICIO + 3,
    "anomalias_fase":   FIGURA_INICIO + 4,
}


# =====================================================================
# UTILITÁRIO: carrega .npz do talhão
# =====================================================================

def carregar_npz(talhao: str, modo: str = "safra") -> dict | None:
    caminho = PROCESSED_DIR / f"ndvi_{modo}_{talhao}.npz"
    if not caminho.exists():
        print(f"  [AVISO] Arquivo não encontrado: {caminho}")
        return None
    d = np.load(caminho, allow_pickle=True)
    return {
        "cubo":     d["cubo"],      # (N, H, W) — NDVI filled
        "desvio":   d["desvio"],    # (N, H, W)
        "datas":    d["datas"],     # (N,) strings 'YYYY-MM-DD'
        "nubladas": d["nubladas"],  # (N,) bool
        "em_safra": d["em_safra"],  # (N,) bool
    }


# =====================================================================
# GRÁFICO 1 — Série temporal de NDVI médio por talhão
# =====================================================================

def grafico_serie_temporal():
    print("Gerando Gráfico 1 — Série temporal NDVI...")
    fig, ax = plt.subplots(figsize=(12, 5))

    for talhao in TALHOES:
        d = carregar_npz(talhao, "safra")
        if d is None:
            continue

        datas_dt = [datetime.strptime(str(dt), "%Y-%m-%d") for dt in d["datas"]]
        # média espacial por data (ignora NaN)
        ndvi_medio = np.nanmean(d["cubo"].reshape(len(datas_dt), -1), axis=1)

        ax.plot(datas_dt, ndvi_medio,
                label=NOMES_TALHOES[talhao],
                color=CORES_TALHOES[talhao],
                marker="o", markersize=2)

    # faixas de fase fenológica
    cores_fase = ["#e8f4f8", "#d5e8d4", "#fff2cc", "#f8cecc"]
    for i, (fase, (inicio, fim)) in enumerate(FASES_SAFRA.items()):
        d0 = datetime.strptime(inicio, "%Y-%m-%d")
        d1 = datetime.strptime(fim,    "%Y-%m-%d")
        label_fase = fase.replace("_", " ").title()
        ax.axvspan(d0, d1, alpha=0.15,
                   color=cores_fase[i % len(cores_fase)],
                   label=f"Fase: {label_fase}")

    ax.set_xlabel("Data de Captura")
    ax.set_ylabel("NDVI Médio")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    out = OUT_DIR / "fig1_serie_temporal_ndvi.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Salvo: {out}")


# =====================================================================
# GRÁFICO 2 — Cobertura de nuvens ao longo do tempo
# =====================================================================

def grafico_cobertura_nuvens():
    print("Gerando Gráfico 2 — Cobertura de nuvens...")
    fig, ax = plt.subplots(figsize=(12, 4))

    for talhao in TALHOES:
        d = carregar_npz(talhao, "safra")
        if d is None:
            continue

        datas_dt = [datetime.strptime(str(dt), "%Y-%m-%d") for dt in d["datas"]]
        pct_nublado = d["nubladas"].astype(float) * 100  # 0 ou 100 por data

        # suaviza com média móvel de 5 datas para visualização
        janela = 5
        pct_suav = np.convolve(pct_nublado,
                               np.ones(janela) / janela,
                               mode="same")

        ax.plot(datas_dt, pct_suav,
                label=NOMES_TALHOES[talhao],
                color=CORES_TALHOES[talhao],
                alpha=0.8)

    ax.axhline(y=50, color="red", linestyle="--", linewidth=1,
               label="Limiar 50%")
    ax.set_xlabel("Data de Captura")
    ax.set_ylabel("Oclusão Atmosférica (%)")
    ax.set_ylim(-5, 105)
    ax.legend(loc="upper right", fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    out = OUT_DIR / "fig2_cobertura_nuvens.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Salvo: {out}")


# =====================================================================
# GRÁFICO 3 — Métricas finais do modelo U-Net
# =====================================================================

def grafico_metricas():
    print("Gerando Gráfico 3 — Métricas U-Net...")
    metricas = {
        "Dice Score\n(F1 Espacial)": 0.8372,
        "IoU\n(Jaccard)":            0.7474,
    }

    fig, ax = plt.subplots(figsize=(6, 4))
    nomes  = list(metricas.keys())
    valores = list(metricas.values())
    cores  = ["#2c7bb6", "#d7191c"]

    bars = ax.bar(nomes, valores, color=cores, width=0.4,
                  edgecolor="black", linewidth=0.8)
    for bar, val in zip(bars, valores):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontweight="bold")

    ax.axhline(y=0.70, color="gray", linestyle="--", linewidth=1,
               label="Limiar IoU aceitável (0,70)")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Valor da Métrica")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = OUT_DIR / "fig3_metricas_unet.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Salvo: {out}")


# =====================================================================
# GRÁFICO 4 — Curva de treinamento (lê CSV gerado pelo treino.py)
# =====================================================================

def grafico_curva_treinamento():
    log_path = OUTPUTS_DIR / "treinamento_log.csv"
    if not log_path.exists():
        print(f"  [AVISO] {log_path} não encontrado — Gráfico 4 ignorado.")
        return

    print("Gerando Gráfico 4 — Curva de treinamento...")
    epocas, t_loss, v_loss, v_dice, v_iou = [], [], [], [], []
    with open(log_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epocas.append(int(row["epoch"]))
            t_loss.append(float(row["train_loss"]))
            v_loss.append(float(row["val_loss"]))
            v_dice.append(float(row["val_dice"]))
            v_iou.append(float(row["val_iou"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epocas, t_loss, label="Treino",    color="#1f77b4")
    ax1.plot(epocas, v_loss, label="Validação", color="#d62728")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Loss (BCE + Dice)")
    ax1.set_title("(a) Curva de perda")
    ax1.legend()
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax2.plot(epocas, v_dice, label="Dice Score", color="#2ca02c")
    ax2.plot(epocas, v_iou,  label="IoU",        color="#ff7f0e")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Métrica")
    ax2.set_title("(b) Métricas de validação por época")
    ax2.legend()
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.tight_layout()
    out = OUT_DIR / "fig4_curva_treinamento.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Salvo: {out}")


# =====================================================================
# GRÁFICO 5 — Anomalias por fase fenológica (talhão de teste grao_40)
# =====================================================================

def grafico_anomalias_por_fase():
    print("Gerando Gráfico 5 — Anomalias por fase fenológica...")

    d = carregar_npz("grao_40", "safra")
    if d is None:
        print("  [ERRO] Não foi possível carregar grao_40.")
        return

    desvio   = d["desvio"]   # (N, H, W)
    datas    = d["datas"]    # (N,) strings
    em_safra = d["em_safra"] # (N,) bool

    fase_pct: dict[str, list] = {f: [] for f in FASES_SAFRA}

    for i, (data_str, na_safra) in enumerate(zip(datas, em_safra)):
        if not na_safra:
            continue
        dt = datetime.strptime(str(data_str), "%Y-%m-%d")
        # identifica fase
        fase_atual = list(FASES_SAFRA.keys())[0]
        for nome, (inicio, fim) in FASES_SAFRA.items():
            if datetime.strptime(inicio, "%Y-%m-%d") <= dt <= datetime.strptime(fim, "%Y-%m-%d"):
                fase_atual = nome
                break

        mapa = desvio[i]  # (H, W)
        total = mapa.size
        anomalos = np.sum(mapa < -1.5)
        pct = anomalos / total * 100 if total > 0 else 0
        fase_pct[fase_atual].append(pct)

    fases_nomes = list(FASES_SAFRA.keys())
    medias = [np.mean(fase_pct[f]) if fase_pct[f] else 0 for f in fases_nomes]
    labels = [f.replace("_", " ").title() for f in fases_nomes]

    fig, ax = plt.subplots(figsize=(8, 4))
    cores = ["#aec6cf", "#77dd77", "#fdfd96", "#ffb347"]
    bars  = ax.bar(labels, medias, color=cores[:len(labels)],
                   edgecolor="black", linewidth=0.8)
    for bar, val in zip(bars, medias):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.15,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Pixels Anômalos Médio (%)")
    fig.tight_layout()
    out = OUT_DIR / "fig5_anomalias_por_fase.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Salvo: {out}")


# =====================================================================
# MAIN
# =====================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("FarmLab PhenoScan — Gerador de Gráficos para TCC")
    print("=" * 60)

    grafico_serie_temporal()
    grafico_cobertura_nuvens()
    grafico_metricas()
    grafico_curva_treinamento()
    grafico_anomalias_por_fase()

    print()
    print(f"Concluído. Gráficos salvos em: {OUT_DIR.resolve()}")
    print()
    print("Gráficos gerados:")
    for f in sorted(OUT_DIR.glob("*.png")):
        print(f"  {f.name}")