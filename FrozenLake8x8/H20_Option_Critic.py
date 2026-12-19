# -*- coding: utf-8 -*-
"""H20. Hierarchical RL (Options)  ·  FrozenLake8x8   (단일 파일: 다른 모듈을 import하지 않음)

계보     : -  →  Hierarchical RL (Options)
바뀐 것   : 상위 정책이 하위 정책(option)을 고름 (Option-Critic)
게임     : FrozenLake8x8-v1 {'is_slippery': False}
실행     : python FrozenLake8x8/H20_Option_Critic.py --seed 10          (결과: runs/Option_Critic_FrozenLake8x8/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Hierarchical RL (Options)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : tables Q_Ω(s, ω), Q_U(s, ω, a), intra-option policies π_ω(a | s) = softmax(θ_{s,ω} / T), terminations β_ω(s) = σ(ϑ_{s,ω})   ◀
Parameters : options K, step sizes for critic, policy and terminations, deliberation cost ξ, ε, γ
for episode = 1, … until the step budget is used do
    ω ← ε-greedy on Q_Ω(s, ·)
    repeat: a ~ π_ω(· | s); observe r, s'
        Q_U(s, ω, a) += α (r + γ U(s', ω) − Q_U),  U(s', ω) = (1 − β_ω(s')) Q_Ω(s', ω) + β_ω(s') max_ω' Q_Ω(s', ω')   ◀
        θ += α_θ ∇ log π_ω(a | s) (Q_U(s, ω, a) − Q_Ω(s, ω))   (intra-option policy gradient)   ◀
        ϑ −= α_ϑ ∇ β_ω(s') (Q_Ω(s', ω) − max_ω' Q_Ω(s', ω') + ξ)   (termination gradient)   ◀
        with probability β_ω(s'): choose a new option ε-greedily;  s ← s'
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


NAME = "Option_Critic_FrozenLake8x8"
ENV_ID = "FrozenLake8x8-v1"
ENV_KWARGS = {'is_slippery': False}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=1000000, options=4, gamma=0.99, lr_critic=0.5,
    lr_theta=0.25, lr_beta=0.25, xi=0.01, temperature=1.0,
    eps=0.1,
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
    """FrozenLake: 구멍에 빠져도 terminated이므로 보상 > 0(목표 도착)일 때만 성공."""
    return bool(terminated and reward > 0)


class ObsEncoder(nn.Module):
    """이산 관측(칸 번호) → one-hot 벡터."""

    def __init__(self, space):
        super().__init__()
        self.n = int(space.n)
        self.out_dim = self.n

    def forward(self, x):
        return F.one_hot(x.long().view(-1), self.n).float()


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


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    rng = np.random.default_rng(seed)
    seed_everything(seed)
    env = make_env()
    rec = Recorder(out_dir, name, seed)
    nS, nA, K = env.observation_space.n, env.action_space.n, cfg["options"]

    # [PC] Input  : tables Q_Ω(s, ω), Q_U(s, ω, a), intra-option policies π_ω(a | s) = softmax(θ_{s,ω} / T), terminations β_ω(s) = σ(ϑ_{s,ω})
    Q = np.zeros((nS, K))
    QU = np.zeros((nS, K, nA))
    theta = np.zeros((nS, K, nA))
    vartheta = np.zeros((nS, K))
    beta = lambda s, w: 1 / (1 + np.exp(-vartheta[s, w]))
    # [PC] Parameters : options K, step sizes for critic, policy and terminations, deliberation cost ξ, ε, γ
    g, a_c, a_th, a_b, xi, temp = cfg["gamma"], cfg["lr_critic"], cfg["lr_theta"], cfg["lr_beta"], cfg["xi"], cfg["temperature"]
    pick = lambda s: int(rng.integers(K)) if rng.random() < cfg["eps"] else int(np.argmax(Q[s] + 1e-6 * rng.random(K)))
    step, first = 0, True
    # [PC] for episode = 1, … until the step budget is used do
    while step < total_steps:
        s = env.reset(seed=seed)[0] if first else env.reset()[0]
        first = False
        # [PC] ω ← ε-greedy on Q_Ω(s, ·)
        w = pick(s)
        ret, length = 0.0, 0
        while True:
            # [PC] repeat: a ~ π_ω(· | s); observe r, s'
            p = softmax(theta[s, w] / temp)
            a = int(rng.choice(nA, p=p))
            s2, r, terminated, truncated, _ = env.step(a)
            step += 1
            ret += float(r)
            length += 1
            # [PC] Q_U(s, ω, a) += α (r + γ U(s', ω) − Q_U),  U(s', ω) = (1 − β_ω(s')) Q_Ω(s', ω) + β_ω(s') max_ω' Q_Ω(s', ω')
            U = 0.0 if terminated else (1 - beta(s2, w)) * Q[s2, w] + beta(s2, w) * Q[s2].max()
            QU[s, w, a] += a_c * (r + g * U - QU[s, w, a])
            Q[s, w] = (softmax(theta[s, w] / temp) * QU[s, w]).sum()
            # [PC] θ += α_θ ∇ log π_ω(a | s) (Q_U(s, ω, a) − Q_Ω(s, ω))   (intra-option policy gradient)
            grad = -p
            grad[a] += 1
            theta[s, w] += a_th * (QU[s, w, a] - Q[s, w]) * grad / temp
            # [PC] ϑ −= α_ϑ ∇ β_ω(s') (Q_Ω(s', ω) − max_ω' Q_Ω(s', ω') + ξ)   (termination gradient)
            if not terminated:
                b = beta(s2, w)
                vartheta[s2, w] -= a_b * b * (1 - b) * (Q[s2, w] - Q[s2].max() + xi)
            if terminated or truncated:
                break
            # [PC] with probability β_ω(s'): choose a new option ε-greedily;  s ← s'
            if rng.random() < beta(s2, w):
                w = pick(s2)
            s = s2
        rec.episode(step, ret, length, is_success(terminated, r))
        if len(rec.returns) % 1000 == 0:
            print(f"[options] step={step} episodes={len(rec.returns)} ma100={np.mean(rec.returns[-100:]):.3f}", flush=True)
    env.close()
    np.savez(os.path.join(out_dir, "tables.npz"), Q=Q, QU=QU, theta=theta, vartheta=vartheta)
    rec.close()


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

