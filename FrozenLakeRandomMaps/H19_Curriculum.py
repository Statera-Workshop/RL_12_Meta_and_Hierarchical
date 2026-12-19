# -*- coding: utf-8 -*-
"""H19. Curriculum Learning  ·  FrozenLakeRandomMaps   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Double DQN  →  Curriculum Learning
바뀐 것   : 쉬운 과제 → 어려운 과제 순서 (지도 크기)
게임     : FrozenLake-v1 {'is_slippery': False}
실행     : python FrozenLakeRandomMaps/H19_Curriculum.py --seed 10          (결과: runs/Curriculum_FrozenLakeRandomMaps/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Curriculum Learning   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : DQN on size-independent features (normalized position, distance to the goal, holes and walls around);   ◀
    curriculum of random-map sizes 4 × 4 → 6 × 6 → 8 × 8
Parameters : DQN parameters (double Q, target period C), advance threshold (success rate over 100 episodes)
for episode = 1, … until the step budget is used do
    Sample a random map of the current stage's size   ◀
    Run one ε-greedy episode, store transitions, double-DQN updates from replay
    if the success rate of the last 100 episodes ≥ threshold: move to the next (larger) stage   ◀
    every N episodes: greedy episodes on random maps of the target size (8 × 8); their returns are recorded   ◀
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


NAME = "Curriculum_FrozenLakeRandomMaps"
ENV_ID = "FrozenLake-v1"
ENV_KWARGS = {'is_slippery': False}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=400000, hidden=128, lr=0.0005, gamma=0.99,
    batch_size=64, buffer_size=50000, warmup=1000, eps_end=0.05,
    eps_decay=100000, target_update=500, stages=[4, 6, 8], advance_at=0.8,
    eval_every=20, eval_maps=10,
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


def features(desc, s):
    """지도 크기와 무관한 특징: 정규화 좌표, 목표까지 방향, 주변 3×3의 구멍·벽."""
    n = len(desc)
    r, c = divmod(int(s), n)
    f = [r / (n - 1), c / (n - 1), (n - 1 - r) / (n - 1), (n - 1 - c) / (n - 1)]
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr, cc = r + dr, c + dc
            f.append(1.0 if not (0 <= rr < n and 0 <= cc < n) else (1.0 if desc[rr][cc] == "H" else 0.0))
    return np.asarray(f, np.float32)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(warmup=200, eval_every=10)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    import copy
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    # [PC] Input  : DQN on size-independent features (normalized position, distance to the goal, holes and walls around);
    q = nn.Sequential(nn.Linear(13, cfg["hidden"]), nn.ReLU(), nn.Linear(cfg["hidden"], cfg["hidden"]), nn.ReLU(),
                      nn.Linear(cfg["hidden"], 4)).to(device)
    q_t = copy.deepcopy(q)
    opt = optim.Adam(q.parameters(), lr=cfg["lr"])
    stages = cfg["stages"]
    # [PC] Parameters : DQN parameters (double Q, target period C), advance threshold (success rate over 100 episodes)
    D = deque(maxlen=cfg["buffer_size"])
    stage, succ_hist, step, episodes = 0, deque(maxlen=100), 0, 0

    def evaluate():
        """목표 과제(가장 큰 지도)에서 무작위 지도 n개를 탐욕 정책으로 → 반환 목록."""
        out = []
        for _ in range(cfg["eval_maps"]):
            env, desc = make_task(rng, stages[-1])
            s, _ = env.reset(seed=int(rng.integers(1 << 30)))
            ret, length = 0.0, 0
            while True:
                with torch.no_grad():
                    a = int(q(T(features(desc, s)).unsqueeze(0)).argmax())
                s, r, terminated, truncated, _ = env.step(a)
                ret += float(r)
                length += 1
                if terminated or truncated:
                    break
            out.append((ret, length, ret > 0))
            env.close()
        return out

    # [PC] for episode = 1, … until the step budget is used do
    while step < total_steps:
        # [PC] Sample a random map of the current stage's size
        env, desc = make_task(rng, stages[stage])
        s, _ = env.reset(seed=int(rng.integers(1 << 30)))
        eps = max(cfg["eps_end"], 1.0 - step / cfg["eps_decay"])
        # [PC] Run one ε-greedy episode, store transitions, double-DQN updates from replay
        while True:
            x = features(desc, s)
            with torch.no_grad():
                a = int(rng.integers(4)) if rng.random() < eps else int(q(T(x).unsqueeze(0)).argmax())
            s2, r, terminated, truncated, _ = env.step(a)
            D.append((x, a, float(r), features(desc, s2), float(terminated)))
            step += 1
            s = s2
            if len(D) >= cfg["warmup"]:
                b = [D[i] for i in rng.integers(0, len(D), cfg["batch_size"])]
                X, A_, R_, X2, Dn = (T([z[k] for z in b]) for k in range(5))
                with torch.no_grad():
                    y = R_ + cfg["gamma"] * (1 - Dn) * q_t(X2).gather(1, q(X2).argmax(1, keepdim=True)).squeeze(1)
                loss = F.smooth_l1_loss(q(X).gather(1, A_.long().unsqueeze(1)).squeeze(1), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step % cfg["target_update"] == 0:
                    q_t.load_state_dict(q.state_dict())
            if terminated or truncated:
                break
        env.close()
        succ_hist.append(float(terminated and r > 0))
        episodes += 1
        # [PC] if the success rate of the last 100 episodes ≥ threshold: move to the next (larger) stage
        if stage < len(stages) - 1 and len(succ_hist) == 100 and np.mean(succ_hist) >= cfg["advance_at"]:
            stage += 1
            succ_hist.clear()
            print(f"[curriculum] step={step} -> stage {stage} (map {stages[stage]}x{stages[stage]})", flush=True)
        # [PC] every N episodes: greedy episodes on random maps of the target size (8 × 8); their returns are recorded
        if episodes % cfg["eval_every"] == 0:
            for ret, length, succ in evaluate():
                rec.episode(step, ret, length, succ)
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

