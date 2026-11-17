"""
Сервис моделей для веб-приложения.

Загружает обученные PINN-модели (Тесты 1-4), выполняет мгновенный
инференс Ψ(x,t) на сетке, считает плотность вероятности, норму и
коэффициент прохождения D(t). Эталонное решение (split-operator FFT)
используется для режима верификации. Результаты кэшируются.

Каждая модель обучена под свою фиксированную конфигурацию (сценарий).
Сценарии соответствуют пройденным тестам валидации.
"""
import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import torch
import deepxde as dde

from physics.reference_solver import simulate_tdse, transmission_from_psi
from physics.analytics import (
    D_barrier_below_W, D_barrier_above_W, D_well,
    D_packet_barrier, D_packet_well, resonance_energies,
)
from physics.potentials import V_barrier, V_well

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz


# Сценарии: ключ -> (модуль, чекпоинт, тип потенциала, описание)
SCENARIOS = {
    "free": {
        "module": "model.pinn_free",
        "ckpt": "pinn_free-51.pt",
        "kind": "free",
        "title": "Свободное движение (V=0)",
    },
    "barrier_below": {
        "module": "model.pinn_barrier",
        "ckpt": "pinn_barrier_sup2-0.pt",
        "kind": "barrier",
        "title": "Барьер: туннелирование (ε < W)",
    },
    "barrier_above": {
        "module": "model.pinn_barrier_above",
        "ckpt": "pinn_barrier_above-0.pt",
        "kind": "barrier",
        "title": "Барьер: надбарьерное (ε > W)",
    },
    "well": {
        "module": "model.pinn_well",
        "ckpt": "pinn_well-0.pt",
        "kind": "well",
        "title": "Яма: резонанс (n=2)",
    },
}


class ScenarioModel:
    """Загруженная PINN-модель одного сценария + её конфигурация."""

    def __init__(self, key):
        import importlib

        cfg = SCENARIOS[key]
        self.key = key
        self.kind = cfg["kind"]
        self.title = cfg["title"]
        self.mod = importlib.import_module(cfg["module"])

        ckpt_path = PROJECT_ROOT / "checkpoints" / cfg["ckpt"]
        sidecar = ckpt_path.with_suffix(".json")
        width, depth, fourier_m, fourier_sigma = 50, 5, None, 2.0
        if sidecar.exists():
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            width = meta.get("width", 50)
            depth = meta.get("depth", 5)
            fourier_m = meta.get("fourier_m")
            fourier_sigma = meta.get("fourier_sigma", 2.0)
            if meta.get("float64") or meta.get("lbfgs_float64"):
                dde.config.set_default_float("float64")

        self.model = self.mod.build_model(
            norm_penalty=False, net_width=width, net_depth=depth,
            fourier_m=fourier_m, fourier_sigma=fourier_sigma)
        self.mod.compile_model(self.model, "adam")
        self.mod.load_net_weights(self.model, str(ckpt_path))

        # Параметры конфигурации.
        self.X0, self.B, self.EPS = self.mod.X0, self.mod.B, self.mod.EPS
        self.L, self.T = self.mod.L, self.mod.T
        if self.kind == "barrier":
            self.W = self.mod.W_BARRIER
            self.d = self.mod.BARRIER_WIDTH
            self.x_start = self.d
            self.v_func = lambda x: V_barrier(x, self.W, self.d)
            self.D_point = (D_barrier_below_W if key == "barrier_below"
                            else D_barrier_above_W)(self.EPS, self.W, self.d)
            self.D_packet = D_packet_barrier(self.EPS, self.B, self.W, self.d)
        elif self.kind == "well":
            self.U0 = self.mod.U0_WELL
            self.a = self.mod.WELL_HALFWIDTH
            self.x_start = self.a
            self.v_func = lambda x: V_well(x, self.U0, self.a)
            self.D_point = D_well(self.EPS, self.U0, self.a)
            self.D_packet = D_packet_well(self.EPS, self.B, self.U0, self.a)
        else:
            self.W = self.d = 0.0
            self.x_start = 0.0
            self.v_func = lambda x: np.zeros_like(x)
            self.D_point = self.D_packet = None

    def params(self):
        p = dict(key=self.key, kind=self.kind, title=self.title,
                 x0=self.X0, b=self.B, eps=self.EPS, L=self.L, T=self.T,
                 x_start=self.x_start,
                 D_point=self.D_point, D_packet=self.D_packet)
        if self.kind == "barrier":
            p.update(W=self.W, d=self.d)
        elif self.kind == "well":
            p.update(U0=self.U0, a=self.a)
        return p

    def predict_field(self, x, t):
        """Ψ(x,t) на сетке x в момент t -> (u, v)."""
        X = np.column_stack([x, np.full_like(x, t)])
        y = self.model.predict(X)
        return y[:, 0], y[:, 1]

    def evolution(self, nx=400, nt=80):
        """PINN-эволюция: x, times, prob[nt,nx], u, v, D[nt], norm[nt]."""
        x = np.linspace(-self.L, self.L, nx)
        times = np.linspace(0.0, self.T, nt)
        X = np.column_stack([
            np.tile(x, nt), np.repeat(times, nx)])
        y = self.model.predict(X)
        u = y[:, 0].reshape(nt, nx)
        v = y[:, 1].reshape(nt, nx)
        prob = u ** 2 + v ** 2
        D = np.array([_trapz(prob[i, x >= self.x_start], x[x >= self.x_start])
                      for i in range(nt)])
        norm = np.array([_trapz(prob[i], x) for i in range(nt)])
        return dict(x=x, times=times, u=u, v=v, prob=prob, D=D, norm=norm)

    def reference_evolution(self, nx=400, nt=80):
        """Эталонная эволюция (FFT) на той же сетке."""
        x = np.linspace(-self.L, self.L, nx)
        times = np.linspace(0.0, self.T, nt)
        ref = simulate_tdse(self.v_func, self.X0, self.B, self.EPS, self.T,
                            L_box=2.5 * self.L, nx=4096, dt=0.002,
                            snapshot_times=times)
        u = np.zeros((nt, nx))
        v = np.zeros((nt, nx))
        D = np.zeros(nt)
        norm = np.zeros(nt)
        for i, t in enumerate(times):
            psi = ref["snapshots"][float(t)]
            u[i] = np.interp(x, ref["x"], psi.real)
            v[i] = np.interp(x, ref["x"], psi.imag)
            prob = u[i] ** 2 + v[i] ** 2
            D[i] = _trapz(prob[x >= self.x_start], x[x >= self.x_start])
            norm[i] = _trapz(prob, x)
        return dict(x=x, times=times, u=u, v=v, prob=u ** 2 + v ** 2,
                    D=D, norm=norm)


class ModelService:
    """Кэширует загруженные модели и эволюции."""

    def __init__(self):
        self._models = {}
        self._evo = {}
        self._ref = {}

    def model(self, key):
        if key not in self._models:
            self._models[key] = ScenarioModel(key)
        return self._models[key]

    def evolution(self, key, nx=400, nt=80):
        ck = (key, nx, nt)
        if ck not in self._evo:
            self._evo[ck] = self.model(key).evolution(nx, nt)
        return self._evo[ck]

    def reference(self, key, nx=400, nt=80):
        ck = (key, nx, nt)
        if ck not in self._ref:
            self._ref[ck] = self.model(key).reference_evolution(nx, nt)
        return self._ref[ck]

    def scenarios(self):
        return [self.model(k).params() for k in SCENARIOS]


def resonance_curve(U0, a, eps_max=3.0, n=400):
    """D(ε) для ямы — резонансные пики (аналитическая формула)."""
    eps = np.linspace(0.02, eps_max, n)
    D = D_well(eps, U0, a)
    return eps, D