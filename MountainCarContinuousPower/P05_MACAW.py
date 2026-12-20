# -*- coding: utf-8 -*-
"""P05. MACAW  ·  MountainCarContinuousPower   (단일 파일: 다른 모듈을 import하지 않음)

계보     : CRR  →  MACAW
바뀐 것   : 오프라인 메타 RL: advantage 가중 회귀를 MAML 방식으로
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuousPower/P05_MACAW.py --seed 10          (결과: runs/MACAW_MountainCarContinuousPower/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — MACAW   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
D_i ← fixed offline dataset of each training task i (random, rule and noisy-rule episodes, one third each);   ◀
    Monte-Carlo returns G;  task distribution: MountainCarContinuous with engine power ~ U[0.0009, 0.0021] (default 0.0015)
Input  : value V_φ(s), Gaussian policy π_θ(a | s) with an advantage-regression head A_θ(s, a)   ◀
Parameters : inner step sizes α_V, α_π, AWR temperature T and weight cap, advantage-head weight λ, meta-batch M, meta learning rate β
for k = 1, K do   (meta-gradient steps; no environment interaction for learning)
    for each of M training tasks: support batch B_s and query batch B_q from D_i
        φ' = φ − α_V ∇ (V_φ(s) − G)²;  θ' = θ − α_π ∇ [−w log π_θ(a | s) + λ (A_θ(s, a) − (G − V_φ'(s)))²],   ◀
            w = min(exp((G − V_φ'(s)) / T), w_max)   (on B_s)
        L_i = (V_φ'(s) − G)² − w log π_θ'(a | s)   (on B_q, gradients through the inner step)   ◀
    (φ, θ) ← (φ, θ) − β ∇ Σ_i L_i
    every N steps: new task, adapt on a small offline dataset of it, run the adapted policy (recorded returns)
end for
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "MACAW_MountainCarContinuousPower"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=24000, hidden=128, gamma=0.99, train_tasks=8,
    data_episodes=9, noise_sigma=0.5, meta_batch=4, batch_size=256,
    meta_lr=0.0003, inner_lr_v=0.05, inner_lr_pi=0.01, temperature=1.0,
    w_max=20.0, adv_weight=0.1, eval_every=1000, eval_episodes=3,
    test_support_episodes=6, test_inner_steps=20, power_min=0.0009, power_max=0.0021,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# 과제 분포 (의사코드 밖): MountainCarContinuous, 엔진 힘 power ~ U[power_min, power_max] (기본 0.0015)
# ======================================================================
def make_task(power):
    env = gym.make("MountainCarContinuous-v0")
    env.unwrapped.power = float(power)
    return env


def rule_action(s):
    """데이터·기준선용 규칙 정책: 속도 방향으로 최대 가속."""
    return np.array([1.0 if float(s[1]) > 0 else -1.0], dtype=np.float32)


def collect(power, n_episodes, seed, sigma, gamma):
    """과제 하나의 고정 데이터셋: 무작위·규칙·잡음 규칙 episode 1/3씩. 반환: (s, a, G) 배열, 종류별 평균 반환."""
    env = make_task(power)
    env.action_space.seed(seed)
    rng = np.random.default_rng(seed)
    S, A, G, rets = [], [], [], {0: [], 1: [], 2: []}
    for k in range(n_episodes):
        kind = k % 3
        s, _ = env.reset(seed=seed + k)
        ss, aa, rr = [], [], []
        while True:
            a = env.action_space.sample() if kind == 0 else rule_action(s)
            if kind == 2:
                a = np.clip(a + sigma * rng.standard_normal(1), -1, 1).astype(np.float32)
            s2, r, terminated, truncated, _ = env.step(a)
            ss.append(s)
            aa.append(a)
            rr.append(float(r))
            s = s2
            if terminated or truncated:
                break
        g, gs = 0.0, []
        for r in reversed(rr):                                # 몬테카를로 반환 (episode 끝까지)
            g = r + gamma * g
            gs.insert(0, g)
        S += ss
        A += aa
        G += gs
        rets[kind].append(sum(rr))
    env.close()
    return (np.asarray(S, np.float32), np.asarray(A, np.float32).reshape(-1, 1), np.asarray(G, np.float32),
            {k: float(np.mean(v)) for k, v in rets.items()})


def mlp_init(sizes, device):
    ps = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        ps += [nn.Parameter(torch.randn(i, o, device=device) * np.sqrt(2.0 / i)), nn.Parameter(torch.zeros(o, device=device))]
    return ps


def mlp_f(ps, x):
    for k in range(0, len(ps) - 2, 2):
        x = F.relu(x @ ps[k] + ps[k + 1])
    return x @ ps[-2] + ps[-1]


# ======================================================================
# train(): 의사코드 순서 (예산 --steps = 메타 경사 step 수)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(train_tasks=2, data_episodes=3, eval_every=500, test_support_episodes=3)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    H, gamma = cfg["hidden"], cfg["gamma"]

    # [PC] D_i ← fixed offline dataset of each training task i (random, rule and noisy-rule episodes, one third each);
    powers = rng.uniform(cfg["power_min"], cfg["power_max"], cfg["train_tasks"])
    data = []
    for i, p in enumerate(powers):
        S, A, G, _ = collect(p, cfg["data_episodes"], seed * 1000 + i, cfg["noise_sigma"], gamma)
        data.append((T(S), T(A), T(G)))
    g_scale = float(np.mean([d[2].abs().mean().item() for d in data])) + 1e-6       # 반환 척도 (가치 학습 안정화)
    print(f"[data] tasks={len(data)} transitions={sum(len(d[2]) for d in data)} powers={np.round(powers, 5).tolist()}", flush=True)
    # [PC] Input  : value V_φ(s), Gaussian policy π_θ(a | s) with an advantage-regression head A_θ(s, a)
    sn = torch.tensor([[1 / 1.2, 1 / 0.07]], device=device)                           # 관측 정규화 (위치, 속도 범위)
    phi = mlp_init([2, H, H, 1], device)
    theta = mlp_init([2, H, H, 2], device)                                            # 평균, log 표준편차
    adv_head = mlp_init([3, H, 1], device)
    opt = optim.Adam(phi + theta + adv_head, lr=cfg["meta_lr"])
    # [PC] Parameters : inner step sizes α_V, α_π, AWR temperature T and weight cap, advantage-head weight λ, meta-batch M, meta learning rate β
    a_v, a_p, temp, wmax, lam_adv = cfg["inner_lr_v"], cfg["inner_lr_pi"], cfg["temperature"], cfg["w_max"], cfg["adv_weight"]

    def v_loss(ph, s, g):
        return ((mlp_f(ph, s * sn).squeeze(-1) - g / g_scale) ** 2).mean()

    def logp(th, s, a):
        out = mlp_f(th, s * sn)
        mean, log_std = torch.tanh(out[:, :1]), out[:, 1:].clamp(-4, 1)
        return torch.distributions.Normal(mean, log_std.exp()).log_prob(a).sum(-1)

    def awr_loss(th, ph, s, a, g):
        with torch.no_grad():
            adv = g / g_scale - mlp_f(ph, s * sn).squeeze(-1)
            w = torch.exp(adv / temp).clamp(max=wmax)
        return -(w * logp(th, s, a)).mean(), adv

    def adapt(s, a, g, steps, create_graph):
        """MACAW 내부 갱신: 가치 먼저, 그다음 정책 (AWR + advantage 회귀 머리)."""
        ph, th, ah = phi, theta, adv_head
        for _ in range(steps):
            gv = torch.autograd.grad(v_loss(ph, s, g), ph, create_graph=create_graph)
            ph = [p - a_v * q for p, q in zip(ph, gv)]
            lp, adv = awr_loss(th, ph, s, a, g)
            la = ((mlp_f(ah, torch.cat([s * sn, a], -1)).squeeze(-1) - adv) ** 2).mean()
            gp = torch.autograd.grad(lp + lam_adv * la, th + ah, create_graph=create_graph)
            th = [p - a_p * q for p, q in zip(th, gp[:len(th)])]
            ah = [p - a_p * q for p, q in zip(ah, gp[len(th):])]
        return ph, th

    def evaluate(step):
        """새 과제: 그 과제의 작은 오프라인 데이터로 적응한 뒤 환경에서 평가 (기록되는 반환)."""
        p = float(rng.uniform(cfg["power_min"], cfg["power_max"]))
        S, A, G, kind_ret = collect(p, cfg["test_support_episodes"], int(rng.integers(1 << 30)), cfg["noise_sigma"], gamma)
        ph, th = adapt(T(S), T(A), T(G), cfg["test_inner_steps"], False)
        env = make_task(p)
        for k in range(cfg["eval_episodes"]):
            s, _ = env.reset(seed=int(rng.integers(1 << 30)))
            ret, length = 0.0, 0
            while True:
                with torch.no_grad():
                    a = torch.tanh(mlp_f(th, T(s).unsqueeze(0) * sn)[0, :1]).cpu().numpy()
                s, r, terminated, truncated, _ = env.step(a)
                ret += float(r)
                length += 1
                if terminated or truncated:
                    break
            rec.episode(step, ret, length, is_success(terminated, r))
        env.close()
        return kind_ret

    t0, base = time.time(), []
    # [PC] for k = 1, K do   (meta-gradient steps; no environment interaction for learning)
    for k in range(1, total_steps + 1):
        meta = 0.0
        # [PC] for each of M training tasks: support batch B_s and query batch B_q from D_i
        for i in rng.choice(len(data), cfg["meta_batch"], replace=len(data) < cfg["meta_batch"]):
            S, A, G = data[i]
            sup = torch.as_tensor(rng.integers(0, len(G), cfg["batch_size"]), device=device)
            qry = torch.as_tensor(rng.integers(0, len(G), cfg["batch_size"]), device=device)
            # [PC] φ' = φ − α_V ∇ (V_φ(s) − G)²;  θ' = θ − α_π ∇ [−w log π_θ(a | s) + λ (A_θ(s, a) − (G − V_φ'(s)))²],
            ph, th = adapt(S[sup], A[sup], G[sup], 1, True)
            # [PC] L_i = (V_φ'(s) − G)² − w log π_θ'(a | s)   (on B_q, gradients through the inner step)
            meta = meta + v_loss(ph, S[qry], G[qry]) + awr_loss(th, ph, S[qry], A[qry], G[qry])[0]
        # [PC] (φ, θ) ← (φ, θ) − β ∇ Σ_i L_i
        opt.zero_grad()
        (meta / cfg["meta_batch"]).backward()
        nn.utils.clip_grad_norm_(phi + theta + adv_head, 10.0)
        opt.step()
        # [PC] every N steps: new task, adapt on a small offline dataset of it, run the adapted policy (recorded returns)
        if k % cfg["eval_every"] == 0 or k == total_steps:
            base.append(evaluate(k))
            print(f"[macaw] step={k} meta_loss={float(meta.detach()) / cfg['meta_batch']:.4f} "
                  f"eval_ma={np.mean(rec.returns[-20:]):.2f} ({time.time() - t0:.0f}s)", flush=True)
    rnd, rule = float(np.mean([b[0] for b in base])), float(np.mean([b[1] for b in base]))
    final = float(np.mean(rec.returns[-20:]))
    extra = dict(random_return=round(rnd, 3), rule_return=round(rule, 3), offline_return=round(final, 3),
                 normalized=round(100 * (final - rnd) / (rule - rnd), 2) if rule != rnd else None)
    print(f"[offline] " + ", ".join(f"{a}={b}" for a, b in extra.items()), flush=True)
    rec.close()
    path = os.path.join(out_dir, "summary.json")
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    summary.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

