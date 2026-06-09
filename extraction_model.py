"""
Имитационная модель принятия решений игроком в экстракшн-шутере.

Решение «продолжить рейд / эвакуироваться» формализовано как выбор между
двумя перспективами (prospect theory, Tversky & Kahneman, 1992) от точки
отсчёта, равной текущему накопленному луту. Психологические состояния
игрока (жадность, стресс, уверенность) выступают модуляторами параметров
восприятия риска и неприятия потерь, а не отдельными слагаемыми полезности.

Все числовые константы вынесены в датаклассы (ProspectParams, Dynamics),
что обеспечивает прозрачность калибровки и анализ чувствительности.
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class GameEnvironment:
    """Параметры игровой среды: базовый риск и интенсивность генерации лута."""
    name: str = "Medium Risk"
    D_base: float = 0.65          # базовый уровень опасности
    loot_multiplier: float = 1.0  # множитель интенсивности лута (L_env)


@dataclass
class ProspectParams:
    """Параметры функции ценности и взвешивания вероятностей (теория перспектив)."""
    alpha: float = 0.88   # кривизна на выигрышах (вогнутость)
    beta: float = 0.88    # кривизна на проигрышах (выпуклость)
    gamma: float = 0.65   # параметр взвешивания вероятностей
    lam0: float = 2.25    # базовое неприятие потерь (λ₀)


@dataclass
class Dynamics:
    """Константы динамики среды и риска (вынесены для калибровки и sensitivity)."""
    g: float = 1.0          # масштаб генерации лута
    decay: float = 0.05     # затухание прироста лута со временем
    kappa: float = 0.5      # штраф загрузки на прирост
    vcap: float = 12.0      # вместимость инвентаря (нормировка загрузки)
    sigma_loot: float = 0.10  # шум прироста лута
    d0: float = -3.6        # сдвиг логита риска (низкий риск в начале)
    d_t: float = 0.05       # рост риска со временем
    d_W: float = 0.8        # вклад загрузки в риск
    d_pvp: float = 0.6      # вклад PvP-давления
    d_E: float = 0.5        # снижение риска экипировкой
    d_D: float = 2.0        # чувствительность к опасности среды
    raid_scale: float = 16.0  # характерная длина рейда (нормировка PvP-давления)


def value_function(x, alpha, beta, lam):
    """Функция ценности v(x) из теории перспектив."""
    x = np.asarray(x, dtype=float)
    pos = np.power(np.clip(x, 0, None), alpha)
    neg = -lam * np.power(np.clip(-x, 0, None), beta)
    return np.where(x >= 0, pos, neg)


def weight(p, gamma):
    """Функция взвешивания вероятностей w(p)."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return p**gamma / (p**gamma + (1 - p)**gamma) ** (1 / gamma)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# Психотипы: каждый тип — осмысленный набор параметров-модуляторов
PLAYER_TYPES = {
    # тип:        C     E    greed0 eta_g eta_s eta_c  L_type  tau    h
    "cautious":  (0.30, 0.85, 0.30, 0.10, 0.55, 0.10,  0.95,  8.0,   2),
    "pvp":       (0.40, 0.90, 0.40, 0.20, 0.35, 0.15,  0.90,  8.0,   2),
    "balanced":  (0.45, 0.80, 0.50, 0.25, 0.30, 0.30,  1.00,  8.0,   3),
    "looter":    (0.40, 0.75, 0.75, 0.45, 0.25, 0.25,  1.20,  8.0,   5),
    "explorer":  (0.45, 0.80, 0.60, 0.30, 0.30, 0.35,  1.10,  8.0,   5),
}


@dataclass
class ExtractionPlayer:
    """Агент с психотипом, внутренними состояниями и правилом выбора."""
    player_type: str = "balanced"
    pp: ProspectParams = field(default_factory=ProspectParams)
    dyn: Dynamics = field(default_factory=Dynamics)
    seed: int = None

    def __post_init__(self):
        (self.C, self.E, self.greed0, self.eta_g, self.eta_s,
         self.eta_c, self.L_type, self.tau, self.h) = PLAYER_TYPES[self.player_type]
        self.rng = np.random.default_rng(self.seed)
        self.reset()

    def reset(self):
        self.t = 0
        self.V = 0.0
        self.W = 0.0
        self.greed = self.greed0
        self.stress = 0.10
        self.confidence = 0.60
        self.p_death = 0.0
        self.p_eff = 0.0
        self.alive = True
        self.extracted = False

    # --- динамика среды ---------------------------------------------------
    def loot_increment_det(self, env, t, W):
        d = self.dyn
        base = d.g * np.exp(-d.decay * t) * (1 - d.kappa * W)
        return max(0.0, base * env.loot_multiplier * self.L_type)

    def loot_increment(self, env):
        det = self.loot_increment_det(env, self.t, self.W)
        return max(0.0, det + self.rng.normal(0, self.dyn.sigma_loot))

    def objective_death_prob(self, env, d_exfil):
        d = self.dyn
        # PvP-давление растёт по мере продвижения вглубь локации (дальше от эвакуации)
        D_pvp = d.d_pvp * d_exfil
        z = (d.d0 + d.d_t * self.t + d.d_W * self.W + D_pvp
             - d.d_E * (self.E - 0.8) + d.d_D * (env.D_base - 0.65))
        return float(np.clip(sigmoid(z) + self.rng.normal(0, 0.01), 0, 1))

    # --- оценка перспектив (ядро модели) ----------------------------------
    def expected_future_gain(self, env):
        """Ожидаемая будущая добыча на горизонте h, взвешенная по выживанию."""
        s = 1 - self.p_eff
        W_f, G = self.W, 0.0
        for k in range(1, self.h + 1):
            dV_f = self.loot_increment_det(env, self.t + k, W_f)
            G += (s ** k) * dV_f
            W_f = np.clip(W_f + dV_f / self.dyn.vcap, 0, 1)
        return G

    def perceived_risk(self):
        return float(np.clip(
            self.p_death * (1 + self.eta_s * self.stress - self.eta_c * self.confidence),
            0.0, 1.0))

    def evaluate_continue(self, env):
        """Ценность продолжения как лотереи относительно точки отсчёта V."""
        lam = max(self.pp.lam0 * (1 - self.eta_g * self.greed), 1.0)
        self.p_eff = self.perceived_risk()
        G = self.expected_future_gain(env)
        gain = value_function(G, self.pp.alpha, self.pp.beta, lam)
        loss = value_function(-(1 - self.C) * self.V, self.pp.alpha, self.pp.beta, lam)
        return (weight(1 - self.p_eff, self.pp.gamma) * gain
                + weight(self.p_eff, self.pp.gamma) * loss)

    def update_states(self):
        self.stress = np.clip(0.7 * self.stress + 0.3 * (self.p_eff + 0.3 * self.W), 0, 1)
        self.confidence = np.clip(0.85 * self.confidence + 0.15 * (1 - self.p_eff), 0, 1)
        self.greed = np.clip(0.9 * self.greed + 0.1 * (self.greed0 + 0.5 * (self.V / self.dyn.vcap)), 0, 1)

    # --- один шаг рейда ---------------------------------------------------
    def step(self, env, record=None):
        self.t += 1
        d_exfil = np.clip(self.t / self.dyn.raid_scale, 0, 1)  # продвижение вглубь локации

        dV = self.loot_increment(env)
        self.V += dV
        self.W = np.clip(self.V / self.dyn.vcap, 0, 1)
        self.p_death = self.objective_death_prob(env, d_exfil)

        v_continue = self.evaluate_continue(env)      # внутри обновляет p_eff
        p_continue = float(sigmoid(self.tau * (v_continue - 0.0)))

        self.update_states()

        if record is not None:
            record.append(dict(t=self.t, V=self.V, p_death=self.p_death,
                               p_eff=self.p_eff, v_continue=v_continue,
                               p_continue=p_continue, greed=self.greed,
                               stress=self.stress))

        if self.rng.random() > p_continue:
            self.extracted = True
            return False
        if self.rng.random() < self.p_death:
            self.alive = False
            return False
        return True

    def run(self, env, T_max=48, record=None):
        self.reset()
        for _ in range(T_max):
            if not self.step(env, record):
                break
        loot_out = self.V if self.alive else self.C * self.V
        return dict(steps=self.t, loot=loot_out, raw_loot=self.V,
                    survived=self.alive, extracted=self.extracted)
