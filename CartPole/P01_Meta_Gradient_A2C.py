# -*- coding: utf-8 -*-
"""P01. Meta-Gradient RL (A2C)  ·  CartPole   (단일 파일: 다른 모듈을 import하지 않음)

계보     : A2C  →  Meta-Gradient RL (A2C)
바뀐 것   : γ 같은 메타 파라미터를 경사로 조정
게임     : CartPole-v1 
실행     : python CartPole/P01_Meta_Gradient_A2C.py --seed 10          (결과: runs/Meta_Gradient_A2C_CartPole/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Meta-Gradient RL (A2C)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : actor-critic θ (A2C);  meta-parameter η with γ = σ(η)   ◀
Parameters : rollout length n, inner step size α (SGD), meta learning rate β, outer discount γ̄
for iteration = 1, … until the step budget is used do
    τ: n steps with θ
    θ' = θ − α ∇_θ L_A2C(τ; θ, γ = σ(η))   (kept differentiable with respect to η)   ◀
    τ': the next n steps with θ'   ◀
    η ← η − β ∇_η L_PG(τ'; θ'(η), γ̄)   (policy-gradient loss with a fixed γ̄);  θ ← θ'   ◀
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


NAME = "Meta_Gradient_A2C_CartPole"
ENV_ID = "CartPole-v1"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=300000, hidden=64, lr=0.05, grad_clip=1.0,
    meta_lr=0.001, gamma_init=0.95, gamma_outer=0.99, rollout_len=20,
    entropy_coef=0.01, log_every=500,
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
    """CartPole·InvertedPendulum: 쓰러지면 terminated → 시간 끝까지 버티면(terminated 아님) 성공."""
    return not bool(terminated)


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


def mlp_init(sizes, device):
    ps = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        ps += [nn.Parameter(torch.randn(i, o, device=device) / np.sqrt(i)), nn.Parameter(torch.zeros(o, device=device))]
    return ps


def mlp_f(ps, x):
    for k in range(0, len(ps) - 2, 2):
        x = torch.tanh(x @ ps[k] + ps[k + 1])
    return x @ ps[-2] + ps[-1]


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    enc = ObsEncoder(env.observation_space).to(device)
    n_act, H = int(env.action_space.n), cfg["hidden"]

    # [PC] Input  : actor-critic θ (A2C);  meta-parameter η with γ = σ(η)
    pi = mlp_init([enc.out_dim, H, n_act], device)
    vf = mlp_init([enc.out_dim, H, 1], device)
    theta = pi + vf
    eta = torch.tensor(float(np.log(cfg["gamma_init"] / (1 - cfg["gamma_init"]))), device=device, requires_grad=True)
    opt_eta = optim.Adam([eta], lr=cfg["meta_lr"])
    # [PC] Parameters : rollout length n, inner step size α (SGD), meta learning rate β, outer discount γ̄
    n, alpha, gbar = cfg["rollout_len"], cfg["lr"], cfg["gamma_outer"]
    s, _ = env.reset(seed=seed)
    step, ep_ret, ep_len, it = 0, 0.0, 0, 0

    def rollout(params):
        nonlocal s, step, ep_ret, ep_len
        S, A, R, S2, TE, EN = [], [], [], [], [], []
        for _ in range(n):
            with torch.no_grad():
                a = int(torch.distributions.Categorical(logits=mlp_f(params[:4], enc(torch.as_tensor(np.asarray([s]), dtype=torch.float32, device=device)))).sample())
            s2, r, terminated, truncated, _ = env.step(a)
            for z, v in zip((S, A, R, S2, TE, EN), (s, a, float(r), s2, float(terminated), float(terminated or truncated))):
                z.append(v)
            step += 1
            ep_ret += float(r)
            ep_len += 1
            s = s2
            if terminated or truncated:
                rec.episode(step, ep_ret, ep_len, is_success(terminated, r))
                ep_ret, ep_len = 0.0, 0
                s, _ = env.reset()
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        return enc(T(S)), torch.as_tensor(A, device=device), T(R), enc(T(S2)), T(TE), T(EN)

    def a2c_loss(params, batch, gamma, value_term=True):
        X, A, R, X2, TE, EN = batch
        v = mlp_f(params[4:], X).squeeze(-1)
        with torch.no_grad():
            v2 = mlp_f(params[4:], X2).squeeze(-1)
        G, nxt = [], None
        for t in reversed(range(len(R))):                 # n-step 반환 (γ에 미분 가능)
            boot = v2[t] * (1 - TE[t])
            nxt = R[t] + gamma * (boot if (EN[t] > 0 or nxt is None) else nxt)
            G.insert(0, nxt)
        G = torch.stack(G)
        d = torch.distributions.Categorical(logits=mlp_f(params[:4], X))
        adv = G - v.detach()
        loss = -(d.log_prob(A) * adv).mean() - cfg["entropy_coef"] * d.entropy().mean()
        if value_term:
            loss = loss + 0.5 * ((G - v) ** 2).mean()
        return loss

    batch = None
    # [PC] for iteration = 1, … until the step budget is used do
    while step < total_steps:
        # [PC] τ: n steps with θ
        batch = rollout(theta) if batch is None else batch
        # [PC] θ' = θ − α ∇_θ L_A2C(τ; θ, γ = σ(η))   (kept differentiable with respect to η)
        grads = torch.autograd.grad(a2c_loss(theta, batch, torch.sigmoid(eta)), theta, create_graph=True)
        theta_new = [p - alpha * g.clamp(-cfg["grad_clip"], cfg["grad_clip"]) for p, g in zip(theta, grads)]
        # [PC] τ': the next n steps with θ'
        batch = rollout([p.detach() for p in theta_new])
        # [PC] η ← η − β ∇_η L_PG(τ'; θ'(η), γ̄)   (policy-gradient loss with a fixed γ̄);  θ ← θ'
        outer = a2c_loss(theta_new, batch, gbar, value_term=False)
        opt_eta.zero_grad()
        outer.backward()
        opt_eta.step()
        theta = [nn.Parameter(p.detach()) for p in theta_new]
        it += 1
        if it % cfg["log_every"] == 0:
            print(f"[metagrad] step={step} gamma={float(torch.sigmoid(eta)):.4f} "
                  f"ma100={np.mean(rec.returns[-100:]) if rec.returns else 0:.3f}", flush=True)
    env.close()
    torch.save({"theta": [p.detach().cpu() for p in theta], "gamma": float(torch.sigmoid(eta))}, os.path.join(out_dir, "model.pt"))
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

