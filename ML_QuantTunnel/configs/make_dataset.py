"""
Генерация датасета для параметрического PINN (барьер).

Для множества конфигураций (W, d, ε, b) считается эталонное решение
Ψ_ref(x,t) (split-operator FFT) на сетке (x,t). Из него формируется
обучающая выборка (x, t, W, d, ε, b) -> (u, v) для супервизорного
обучения параметрической модели (проверенный подход: чистый PDE-лосс
застревает в яме отражения, эталон даёт правильную структуру).

Домен фиксирован: x ∈ [-L, L], t ∈ [0, T]. Конфигурации фильтруются:
  - check_L_sufficient: пакет не достигает границ за T;
  - центр пакета успевает пройти барьер за T (есть прошедшая волна).

Запуск:
    python configs/make_dataset.py --n 200 --nx 200 --nt 50
"""
import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse

from configs.generator import sample_barrier_configs, split_configs
from physics.reference_solver import simulate_tdse
from physics.boundary_conditions import check_L_sufficient
from physics.potentials import V_barrier
from physics.analytics import D_barrier

L = 40.0
T = 8.0
X0 = -5.0


def valid_config(W, d, eps, b):
    # Ограничение энергии: пакет должен оставаться в области и успевать
    # пройти барьер за T (иначе D(T) неинформативна).
    if not (0.35 <= eps <= 2.0):
        return False
    ok, info = check_L_sufficient(L=L, x0=X0, b=b, eps=eps, T=T)
    if not ok:
        return False
    # Левая граница (отражённая волна).
    if X0 - info["v_max"] * T <= -L:
        return False
    # Центр пакета проходит барьер за T (иначе нет прошедшей волны).
    v_center = info["v_center"]
    if X0 + v_center * T < d + 1.0:
        return False
    return True


def build_dataset(n, nx, nt, seed=42):
    rng = np.random.default_rng(seed)
    # Генерируем с запасом, фильтруем.
    cfg = sample_barrier_configs(int(n * 4.0), rng)
    # Перемешиваем, чтобы режимы (tunnel/near/above идут подряд в
    # генераторе) попали в выборку пропорционально, а не только первые.
    n_gen = len(cfg["W"])
    order = rng.permutation(n_gen)
    cfg = {k: v[order] for k, v in cfg.items()}
    xg = np.linspace(-L, L, nx)
    tg = np.linspace(0.0, T, nt)

    X_list, Y_list = [], []
    metas = []
    kept = 0
    for i in range(len(cfg["W"])):
        W, d, eps, b = cfg["W"][i], cfg["d"][i], cfg["eps"][i], cfg["b"][i]
        if not valid_config(W, d, eps, b):
            continue
        ref = simulate_tdse(lambda x: V_barrier(x, W, d), X0, b, eps, T,
                            L_box=2.5 * L, nx=4096, dt=0.002,
                            snapshot_times=tg)
        # Сетка (nt, nx): для каждого t интерполируем Ψ на xg.
        u = np.zeros((nt, nx)); v = np.zeros((nt, nx))
        for j, t in enumerate(tg):
            psi = ref["snapshots"][float(t)]
            u[j] = np.interp(xg, ref["x"], psi.real)
            v[j] = np.interp(xg, ref["x"], psi.imag)
        # Точки: (nt*nx, 6) входы, (nt*nx, 2) выходы.
        xx = np.tile(xg, nt)
        tt = np.repeat(tg, nx)
        params = np.column_stack([np.full(nt * nx, W), np.full(nt * nx, d),
                                  np.full(nt * nx, eps), np.full(nt * nx, b)])
        X_list.append(np.column_stack([xx, tt, params]))
        Y_list.append(np.column_stack([u.ravel(), v.ravel()]))
        metas.append((W, d, eps, b, cfg["mode"][i]))
        kept += 1
        if kept >= n:
            break

    X = np.vstack(X_list).astype(np.float32)
    Y = np.vstack(Y_list).astype(np.float32)
    meta = np.array(metas, dtype=object)
    return X, Y, meta, xg, tg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--nx", type=int, default=200)
    p.add_argument("--nt", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="configs/data/barrier_param.npz")
    args = p.parse_args()

    print(f"Генерация датасета: n={args.n}, nx={args.nx}, nt={args.nt}, "
          f"L={L}, T={T}")
    X, Y, meta, xg, tg = build_dataset(args.n, args.nx, args.nt, args.seed)
    print(f"Конфигураций kept: {len(meta)}, точек: {len(X)}")
    modes = {}
    for m in meta:
        modes[m[4]] = modes.get(m[4], 0) + 1
    print(f"Режимы: {modes}")
    print(f"X shape {X.shape}, Y shape {Y.shape}")

    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, Y=Y, xg=xg, tg=tg, L=L, T=T,
                        W=np.array([m[0] for m in meta]),
                        d=np.array([m[1] for m in meta]),
                        eps=np.array([m[2] for m in meta]),
                        b=np.array([m[3] for m in meta]),
                        mode=np.array([m[4] for m in meta]))
    print(f"Сохранено: {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()