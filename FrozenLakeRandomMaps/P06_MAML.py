# -*- coding: utf-8 -*-
"""P06. MAML  ·  FrozenLakeRandomMaps   (단일 파일: 다른 모듈을 import하지 않음)

계보     : REINFORCE  →  MAML
바뀐 것   : 몇 번의 경사 갱신으로 적응하는 초기값 학습
게임     : FrozenLake-v1 {'is_slippery': False}
실행     : python FrozenLakeRandomMaps/P06_MAML.py --seed 10          (결과: runs/MAML_FrozenLakeRandomMaps/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — MAML   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : policy parameters θ (MLP on the one-hot position);  task distribution: FrozenLake 4 × 4 random maps (holes differ per task, start (0, 0), goal (3, 3), not slippery)   ◀
Parameters : meta-batch size M, episodes per task K, inner step size α, meta learning rate β, γ
for iteration = 1, … until the step budget is used do
    for each of M sampled tasks T_i do
        D_i ← K episodes with π_θ
        θ'_i = θ − α ∇_θ L_PG(D_i; θ)   (REINFORCE with a mean baseline; second-order unless first-order is set)   ◀
        D'_i ← K episodes with π_θ'_i   (these are the recorded returns: performance after one adaptation step)
    θ ← θ − β ∇_θ Σ_i L_PG(D'_i; θ'_i)   (Adam; the original uses TRPO for this step)   ◀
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


NAME = "MAML_FrozenLakeRandomMaps"
ENV_ID = "FrozenLake-v1"
ENV_KWARGS = {'is_slippery': False}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=1000000, hidden=64, meta_lr=0.001, inner_lr=0.5,
    gamma=0.99, meta_batch=10, episodes=10, first_order=False,
    log_every=10,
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
# 과제 분포 (의사코드 밖): FrozenLake 무작위 지도
# ======================================================================
def make_task(rng, size=4):
    from gymnasium.envs.toy_text.frozen_lake import generate_random_map
    desc = generate_random_map(size=size, p=0.8, seed=int(rng.integers(1 << 30)))
    return gym.make("FrozenLake-v1", desc=desc, is_slippery=False), desc


def policy_logits(params, x):
    """함수형 MLP (적응된 파라미터로도 같은 함수를 쓴다)."""
    h = torch.tanh(x @ params[0] + params[1])
    h = torch.tanh(h @ params[2] + params[3])
    return h @ params[4] + params[5]


def run_episodes(env, params, n, rng, device, gamma):
    """n episode → (one-hot 관측, 행동, 할인 이후 반환(정규화 전), episode 반환 목록, step 수)."""
    S, A, G, rets, steps = [], [], [], [], 0
    for _ in range(n):
        s, _ = env.reset(seed=int(rng.integers(1 << 30)))
        rs, ss, aa = [], [], []
        while True:
            x = F.one_hot(torch.as_tensor([int(s)], device=device), 16).float()
            with torch.no_grad():
                a = int(torch.distributions.Categorical(logits=policy_logits(params, x)).sample())
            s2, r, terminated, truncated, _ = env.step(a)
            ss.append(int(s))
            aa.append(a)
            rs.append(float(r))
            steps += 1
            s = s2
            if terminated or truncated:
                break
        g, out = 0.0, []
        for r in reversed(rs):
            g = r + gamma * g
            out.insert(0, g)
        S += ss
        A += aa
        G += out
        rets.append((sum(rs), len(rs), bool(terminated and rs[-1] > 0)))
    S = F.one_hot(torch.as_tensor(S, device=device), 16).float()
    return S, torch.as_tensor(A, device=device), torch.as_tensor(G, dtype=torch.float32, device=device), rets, steps


def pg_loss(params, S, A, G):
    adv = G - G.mean()                                   # 평균 기준선
    return -(torch.distributions.Categorical(logits=policy_logits(params, S)).log_prob(A) * adv).mean()


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(meta_batch=2, episodes=4)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    H = cfg["hidden"]

    # [PC] Input  : policy parameters θ (MLP on the one-hot position);  task distribution: FrozenLake 4 × 4 random maps (holes differ per task, start (0, 0), goal (3, 3), not slippery)
    params = [nn.Parameter(torch.randn(16, H, device=device) * 0.3), nn.Parameter(torch.zeros(H, device=device)),
              nn.Parameter(torch.randn(H, H, device=device) * (1 / np.sqrt(H))), nn.Parameter(torch.zeros(H, device=device)),
              nn.Parameter(torch.randn(H, 4, device=device) * 0.01), nn.Parameter(torch.zeros(4, device=device))]
    opt = optim.Adam(params, lr=cfg["meta_lr"])
    # [PC] Parameters : meta-batch size M, episodes per task K, inner step size α, meta learning rate β, γ
    alpha, gamma = cfg["inner_lr"], cfg["gamma"]
    step, it = 0, 0
    # [PC] for iteration = 1, … until the step budget is used do
    while step < total_steps:
        outer = 0.0
        # [PC] for each of M sampled tasks T_i do
        for _ in range(cfg["meta_batch"]):
            env, _ = make_task(rng)
            # [PC] D_i ← K episodes with π_θ
            S, A, G, _, n = run_episodes(env, params, cfg["episodes"], rng, device, gamma)
            step += n
            # [PC] θ'_i = θ − α ∇_θ L_PG(D_i; θ)   (REINFORCE with a mean baseline; second-order unless first-order is set)
            grads = torch.autograd.grad(pg_loss(params, S, A, G), params, create_graph=not cfg["first_order"])
            adapted = [p - alpha * g for p, g in zip(params, grads)]
            # [PC] D'_i ← K episodes with π_θ'_i   (these are the recorded returns: performance after one adaptation step)
            S2, A2, G2, rets, n = run_episodes(env, [p.detach() for p in adapted], cfg["episodes"], rng, device, gamma)
            step += n
            for ret, length, succ in rets:
                rec.episode(step, ret, length, succ)
            outer = outer + pg_loss(adapted, S2, A2, G2)
            env.close()
        # [PC] θ ← θ − β ∇_θ Σ_i L_PG(D'_i; θ'_i)   (Adam; the original uses TRPO for this step)
        opt.zero_grad()
        (outer / cfg["meta_batch"]).backward()
        opt.step()
        it += 1
        if it % cfg["log_every"] == 0:
            print(f"[maml] step={step} it={it} post-adaptation ma100={np.mean(rec.returns[-100:]):.3f}", flush=True)
    torch.save([p.detach().cpu() for p in params], os.path.join(out_dir, "model.pt"))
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

