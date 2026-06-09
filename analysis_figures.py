"""Рисунки количественного анализа: C-эффект с ДИ и анализ чувствительности."""
import numpy as np
from dataclasses import replace
import matplotlib.pyplot as plt
from matplotlib import rcParams
from extraction_model import GameEnvironment, ExtractionPlayer, Dynamics, ProspectParams

rcParams.update({"font.size": 11, "figure.dpi": 130, "axes.grid": True,
                 "grid.alpha": 0.3, "axes.axisbelow": True})
env = GameEnvironment("Medium Risk", 0.65, 1.0)
Z = 1.959963985


def sim(C, n=5000, dyn=None):
    loot = np.empty(n); surv = np.empty(n)
    for i in range(n):
        p = ExtractionPlayer("balanced", seed=i, dyn=dyn or Dynamics())
        p.C = C
        r = p.run(env)
        loot[i], surv[i] = r["loot"], r["survived"]
    return loot, surv


# --- Рисунок 5.6: влияние C с 95% доверительными интервалами ---------------
Cs = np.round(np.arange(0, 0.81, 0.1), 2)
lm, ll, lh, sm, sl, sh = [], [], [], [], [], []
for C in Cs:
    loot, surv = sim(C)
    m, se = loot.mean(), loot.std(ddof=1) / np.sqrt(len(loot))
    lm.append(m); ll.append(m - Z * se); lh.append(m + Z * se)
    p = surv.mean(); sep = np.sqrt(p * (1 - p) / len(surv))
    sm.append(p); sl.append(p - Z * sep); sh.append(p + Z * sep)
lm, ll, lh = map(np.array, (lm, ll, lh))
sm, sl, sh = map(np.array, (sm, sl, sh))

fig, ax1 = plt.subplots(figsize=(8, 4.6))
ax1.plot(Cs, lm, "o-", color="#e9c46a", label="Вынесенный лут")
ax1.fill_between(Cs, ll, lh, color="#e9c46a", alpha=0.25)
ax1.set_xlabel("Доля лута, сохраняемого при гибели\n(0 — теряешь всё, 1 — сохраняешь всё)")
ax1.set_ylabel("Средний вынесенный лут", color="#b8860b")
ax2 = ax1.twinx()
ax2.plot(Cs, sm, "^--", color="#e76f51", label="Доля выживших рейдов")
ax2.fill_between(Cs, sl, sh, color="#e76f51", alpha=0.20)
ax2.axhline(0.5, color="grey", ls=":", lw=0.8)
ax2.set_ylabel("Доля выживших рейдов", color="#c1440e"); ax2.set_ylim(0.3, 0.8)
ax2.grid(False)
ax1.set_title("Влияние сохранности лута на добычу и выживаемость\n(95% доверительные интервалы)")
l1, lab1 = ax1.get_legend_handles_labels(); l2, lab2 = ax2.get_legend_handles_labels()
ax1.legend(l1 + l2, lab1 + lab2, loc="upper left", fontsize=9)
fig.tight_layout(); fig.savefig("fig_5_6_C_ci.png", bbox_inches="tight"); plt.close(fig)

# --- Рисунок 5.7: анализ чувствительности (торнадо) ------------------------
# Эффект C усредняется по контрастным средам и психотипам с разной экипировкой,
# чтобы слагаемые d_D (опасность среды) и d_E (экипировка) не занулялись
# в единственной тестовой точке.
from extraction_model import PLAYER_TYPES
SENS_ENVS = [GameEnvironment("low", 0.45, 1.0), GameEnvironment("high", 0.85, 1.0)]
SENS_TYPES = ["cautious", "balanced", "looter", "pvp"]

def slope(dyn, n=150):
    l0, l8 = [], []
    for t in SENS_TYPES:
        for env in SENS_ENVS:
            for C, acc in [(0.0, l0), (0.8, l8)]:
                for i in range(n):
                    p = ExtractionPlayer(t, seed=i, dyn=dyn); p.C = C
                    acc.append(p.run(env)["loot"])
    return (np.mean(l8) - np.mean(l0)) / 0.8

RU_CONST = {"g": "масштаб лута", "decay": "затухание лута",
            "kappa": "штраф загрузки", "vcap": "вместимость инвентаря",
            "d0": "базовый риск", "d_t": "рост риска со временем",
            "d_W": "влияние загрузки", "d_pvp": "PvP-давление",
            "d_E": "защита экипировкой", "d_D": "опасность среды"}
base = slope(Dynamics())
fields = ["g", "decay", "kappa", "vcap", "d0", "d_t", "d_W", "d_pvp", "d_E", "d_D"]
lo, hi = [], []
for f in fields:
    bv = getattr(Dynamics(), f)
    s_lo = slope(replace(Dynamics(), **{f: bv * 0.8}))
    s_hi = slope(replace(Dynamics(), **{f: bv * 1.2}))
    lo.append(min(s_lo, s_hi)); hi.append(max(s_lo, s_hi))

order = np.argsort([h - l for l, h in zip(lo, hi)])
fields = [fields[i] for i in order]; lo = [lo[i] for i in order]; hi = [hi[i] for i in order]
y = np.arange(len(fields))
# минимальная видимая ширина, чтобы околонулевые столбцы не исчезали
span = max(hi) - min(lo); minw = span * 0.012
left, width = [], []
for l, h in zip(lo, hi):
    if h - l < minw:
        c = (l + h) / 2; left.append(c - minw / 2); width.append(minw)
    else:
        left.append(l); width.append(h - l)
fig, ax = plt.subplots(figsize=(8.6, 4.7))
ax.barh(y, width, left=left, color="#2a9d8f", alpha=0.8)
ax.axvline(base, color="#264653", lw=1.5, ls="--", label=f"базовый эффект ({base:.2f})")
ax.set_yticks(y); ax.set_yticklabels([RU_CONST[f] for f in fields])
ax.set_xlabel("Изменение эффекта сохранности лута при ±20% сдвиге константы\n(усреднено по уровням опасности среды и психотипам)")
ax.set_title("Анализ чувствительности: устойчивость вывода о влиянии сохранности лута")
ax.legend(fontsize=9, loc="lower right")
fig.tight_layout(); fig.savefig("fig_5_7_sensitivity.png", bbox_inches="tight"); plt.close(fig)

print("Готово: fig_5_6_C_ci.png, fig_5_7_sensitivity.png")
