"""Генерация рисунков вычислительного эксперимента (глава 5)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from extraction_model import GameEnvironment, ExtractionPlayer, PLAYER_TYPES

rcParams.update({"font.size": 11, "figure.dpi": 130, "axes.grid": True,
                 "grid.alpha": 0.3, "axes.axisbelow": True})
N = 5000
TYPES = list(PLAYER_TYPES)
# человекочитаемые русские названия психотипов
RU = {"cautious": "осторожный", "pvp": "боевой", "balanced": "сбалансированный",
      "looter": "накопитель", "explorer": "исследователь"}
COL = {"cautious": "#2a9d8f", "pvp": "#e76f51", "balanced": "#264653",
       "looter": "#e9c46a", "explorer": "#8ab17d"}
C_LABEL = "Доля лута, сохраняемого при гибели"


def aggregate(player_type, env, C=None, n=N):
    s, l, v = [], [], []
    for i in range(n):
        p = ExtractionPlayer(player_type, seed=i)
        if C is not None:
            p.C = C
        r = p.run(env)
        s.append(r["steps"]); l.append(r["loot"]); v.append(r["survived"])
    return np.mean(s), np.mean(l), np.mean(v)


# --- Рисунок 5.1: сравнение психотипов -------------------------------------
env = GameEnvironment("Medium Risk", 0.65, 1.0)
data = {t: aggregate(t, env) for t in TYPES}
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
titles = ["Средняя длительность рейда\n(число ходов)",
          "Средний вынесенный лут\n(условные единицы)",
          "Доля выживших рейдов"]
labels = [RU[t] for t in TYPES]
for j, title in enumerate(titles):
    vals = [data[t][j] for t in TYPES]
    ax[j].bar(labels, vals, color=[COL[t] for t in TYPES])
    ax[j].set_title(title); ax[j].tick_params(axis="x", rotation=35)
    if j == 2:
        ax[j].set_ylim(0, 1)
fig.tight_layout(); fig.savefig("fig_5_1_types.png", bbox_inches="tight"); plt.close(fig)

# --- Рисунки 5.2 и 5.3: влияние риска среды --------------------------------
levels = [("низкий", 0.45), ("средний", 0.65), ("высокий", 0.85)]
surv = {t: [] for t in TYPES}; loot = {t: [] for t in TYPES}
for _, D in levels:
    e = GameEnvironment("env", D, 1.0)
    for t in TYPES:
        _, l, v = aggregate(t, e)
        surv[t].append(v); loot[t].append(l)
x = np.arange(len(levels)); w = 0.16
for metric, fname, ylab, ttl in [
        (surv, "fig_5_2_survival_risk.png", "Доля выживших рейдов",
         "Выживаемость по уровням опасности среды"),
        (loot, "fig_5_3_loot_risk.png", "Средний вынесенный лут",
         "Средний лут по уровням опасности среды")]:
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for k, t in enumerate(TYPES):
        ax.bar(x + (k - 2) * w, metric[t], w, label=RU[t], color=COL[t])
    ax.set_xticks(x); ax.set_xticklabels([n for n, _ in levels])
    ax.set_xlabel("Уровень опасности игровой среды"); ax.set_ylabel(ylab); ax.set_title(ttl)
    ax.margins(y=0.18)
    ax.legend(ncol=5, fontsize=9, loc="upper center")
    fig.tight_layout(); fig.savefig(fname, bbox_inches="tight"); plt.close(fig)

# --- Рисунок 5.4: проверка гипотезы — развёртка по C -----------------------
Cs = np.linspace(0, 0.8, 9)
m_steps, m_loot, m_surv = [], [], []
for C in Cs:
    s, l, v = aggregate("balanced", env, C=C)
    m_steps.append(s); m_loot.append(l); m_surv.append(v)
fig, ax1 = plt.subplots(figsize=(8.5, 4.6))
ax1.plot(Cs, m_steps, "o-", color="#264653", label="Длительность рейда (ходы)")
ax1.plot(Cs, m_loot, "s-", color="#e9c46a", label="Вынесенный лут")
ax1.set_xlabel(C_LABEL + "\n(0 — теряешь всё при гибели, 1 — сохраняешь всё)")
ax1.set_ylabel("Ходы / лут")
ax2 = ax1.twinx()
ax2.plot(Cs, m_surv, "^--", color="#e76f51", label="Доля выживших рейдов")
ax2.set_ylabel("Доля выживших рейдов"); ax2.set_ylim(0, 1); ax2.grid(False)
l1, lab1 = ax1.get_legend_handles_labels(); l2, lab2 = ax2.get_legend_handles_labels()
ax1.legend(l1 + l2, lab1 + lab2, loc="center left", fontsize=9)
ax1.set_title("Влияние механик сохранения лута на стратегию игрока")
fig.tight_layout(); fig.savefig("fig_5_4_hypothesis_C.png", bbox_inches="tight"); plt.close(fig)

# --- Рисунок 5.5: разложение одного рейда ----------------------------------
rec = []
ExtractionPlayer("balanced", seed=12).run(env, record=rec)
t = [r["t"] for r in rec]
fig, ax = plt.subplots(2, 2, figsize=(10, 6))
ax[0, 0].plot(t, [r["V"] for r in rec], color="#264653")
ax[0, 0].set_title("Накопленный лут"); ax[0, 0].set_ylabel("условные единицы")
ax[0, 1].plot(t, [r["p_death"] for r in rec], label="реальный риск гибели", color="#e76f51")
ax[0, 1].plot(t, [r["p_eff"] for r in rec], "--", label="ощущаемый игроком риск", color="#2a9d8f")
ax[0, 1].set_title("Реальный и субъективный риск гибели"); ax[0, 1].legend(fontsize=9)
vc = [r["v_continue"] for r in rec]
ax[1, 0].plot(t, vc, color="#8ab17d")
ax[1, 0].axhline(0, color="grey", lw=0.8, ls=":")
ax[1, 0].scatter([t[-1]], [vc[-1]], color="#e76f51", zorder=5, label="момент эвакуации")
ax[1, 0].set_title("Привлекательность продолжения рейда"); ax[1, 0].legend(fontsize=9)
ax[1, 0].set_xlabel("Ход рейда")
ax[1, 1].plot(t, [r["p_continue"] for r in rec], color="#e9c46a")
ax[1, 1].set_title("Вероятность продолжить рейд"); ax[1, 1].set_ylim(0, 1.05)
ax[1, 1].set_xlabel("Ход рейда")
fig.suptitle("Динамика одного рейда (сбалансированный игрок)")
fig.tight_layout(); fig.savefig("fig_5_5_trajectory.png", bbox_inches="tight"); plt.close(fig)

print("Рисунки 5.1–5.5 сохранены")
