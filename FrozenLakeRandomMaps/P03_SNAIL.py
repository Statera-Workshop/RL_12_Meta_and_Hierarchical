# -*- coding: utf-8 -*-
"""P03. SNAIL  ·  FrozenLakeRandomMaps   (단일 파일: 다른 모듈을 import하지 않음)

계보     : RL² (PPO)  →  SNAIL
바뀐 것   : temporal conv + attention 메타 학습기
게임     : FrozenLake-v1 {'is_slippery': False}
실행     : python FrozenLakeRandomMaps/P03_SNAIL.py --seed 10          (결과: runs/SNAIL_FrozenLakeRandomMaps/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — SNAIL   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : SNAIL policy: causal attention → dense blocks of dilated causal convolutions → causal attention over x_1 … x_t   ◀
Parameters : B trials per update, PPO clip ε, epochs, γ, GAE λ, entropy weight
for iteration = 1, … until the step budget is used do
    Sample B tasks (task distribution: FrozenLake 4 × 4 random maps (holes differ per task, start (0, 0), goal (3, 3), not slippery)); a trial = E episodes on the same map   ◀
    Run every trial with the memory kept across its episodes (reset only between trials)   ◀
    GAE over the whole trial (episode ends inside a trial do not cut the return; the trial end does)
    PPO epochs on whole trials (sequences re-evaluated from their start)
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


NAME = "SNAIL_FrozenLakeRandomMaps"
ENV_ID = "FrozenLake-v1"
ENV_KWARGS = {'is_slippery': False}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=500000, hidden=64, lr=0.0003, gamma=0.99,
    gae_lambda=0.95, clip=0.2, epochs=4, entropy_coef=0.01,
    log_every=20, batch_trials=16, trials_per_minibatch=4, episodes_per_trial=3,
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


# ======================================================================
# 시도(trial): 같은 과제에서 episode 여러 개를 이어서 (기억은 trial 안에서만 유지)
# ======================================================================
class Trial:
    """한 지도에서 E episode. 입력 x_t = [one-hot(관측), one-hot(직전 행동), 직전 보상, episode 시작 표시]."""
    n_obs, n_act = 16, 4

    def __init__(self, rng, episodes):
        self.env, _ = make_task(rng)
        self.left, self.done = episodes, False
        self.s, _ = self.env.reset(seed=int(rng.integers(1 << 30)))
        self.prev_a, self.prev_r, self.new_ep = None, 0.0, 1.0
        self.ep_ret, self.ep_len = 0.0, 0

    def obs(self):
        x = np.zeros(self.n_obs + self.n_act + 2, np.float32)
        x[int(self.s)] = 1.0
        if self.prev_a is not None:
            x[self.n_obs + self.prev_a] = 1.0
        x[-2], x[-1] = self.prev_r, self.new_ep
        return x

    def step(self, a):
        s2, r, terminated, truncated, _ = self.env.step(int(a))
        self.ep_ret += float(r)
        self.ep_len += 1
        self.prev_a, self.prev_r, self.new_ep = int(a), float(r), 0.0
        ended = None
        if terminated or truncated:
            ended = (self.ep_ret, self.ep_len, bool(terminated and r > 0))
            self.left -= 1
            self.ep_ret, self.ep_len = 0.0, 0
            if self.left == 0:
                self.done = True
            else:
                s2, _ = self.env.reset()
                self.new_ep = 1.0
        self.s = s2
        return float(r), ended


# ======================================================================
# 신경망 (의사코드 Input)
# ======================================================================
class CausalConv(nn.Module):
    def __init__(self, c_in, c_out, dilation):
        super().__init__()
        self.pad = dilation
        self.conv = nn.Conv1d(c_in, 2 * c_out, 2, dilation=dilation)

    def forward(self, x):                                  # x (B, C, L)
        y = self.conv(F.pad(x, (self.pad, 0)))
        a, b = y.chunk(2, 1)
        return torch.cat([x, torch.tanh(a) * torch.sigmoid(b)], 1)   # dense block (입력과 이어 붙임)


class Attention(nn.Module):
    def __init__(self, c_in, key, value):
        super().__init__()
        self.q, self.k, self.v, self.key = nn.Linear(c_in, key), nn.Linear(c_in, key), nn.Linear(c_in, value), key

    def forward(self, x):                                  # x (B, L, C)
        L = x.shape[1]
        logits = self.q(x) @ self.k(x).transpose(1, 2) / np.sqrt(self.key)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        att = torch.softmax(logits.masked_fill(mask, -1e9), -1)
        return torch.cat([x, att @ self.v(x)], -1)


class SeqPolicy(nn.Module):
    """SNAIL: [TC 블록 (팽창 인과 합성곱)] + 인과 attention ×2 → 정책·가치 머리."""

    def __init__(self, d_in, n_act, hidden, max_len=512):
        super().__init__()
        self.inp = nn.Linear(d_in, hidden)
        self.att1 = Attention(hidden, 32, 32)
        c = hidden + 32
        self.tcs = nn.ModuleList()
        for i in range(int(np.ceil(np.log2(max_len)))):
            self.tcs.append(CausalConv(c, 16, 2 ** i))
            c += 16
        self.att2 = Attention(c, 32, 32)
        c += 32
        self.pi, self.v = nn.Linear(c, n_act), nn.Linear(c, 1)

    def forward(self, x, h=None):
        y = self.att1(F.relu(self.inp(x)))
        y = y.transpose(1, 2)
        for tc in self.tcs:
            y = tc(y)
        y = self.att2(y.transpose(1, 2))
        return self.pi(y), self.v(y).squeeze(-1), None


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(batch_trials=4, epochs=2, episodes_per_trial=1)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    d_in, n_act = Trial.n_obs + Trial.n_act + 2, Trial.n_act
    new_trial = lambda: Trial(rng, cfg["episodes_per_trial"])

    # [PC] Input  : SNAIL policy: causal attention → dense blocks of dilated causal convolutions → causal attention over x_1 … x_t
    net = SeqPolicy(d_in, n_act, cfg["hidden"]).to(device)
    opt = optim.Adam(net.parameters(), lr=cfg["lr"])
    # [PC] Parameters : B trials per update, PPO clip ε, epochs, γ, GAE λ, entropy weight
    gamma, lam, clip = cfg["gamma"], cfg["gae_lambda"], cfg["clip"]
    step, it = 0, 0
    # [PC] for iteration = 1, … until the step budget is used do
    while step < total_steps:
        # [PC] Sample B tasks (task distribution: FrozenLake 4 × 4 random maps (holes differ per task, start (0, 0), goal (3, 3), not slippery)); a trial = E episodes on the same map
        trials = [new_trial() for _ in range(cfg["batch_trials"])]
        B = len(trials)
        X, A, LP, V, R, M = [], [], [], [], [], []
        h, hist = None, []
        # [PC] Run every trial with the memory kept across its episodes (reset only between trials)
        with torch.no_grad():
            while not all(t.done for t in trials):
                x = np.stack([t.obs() for t in trials])
                hist.append(x)
                logits, v, _ = net(torch.as_tensor(np.stack(hist, 1), device=device))
                logits, v = logits[:, -1], v[:, -1]
                d = torch.distributions.Categorical(logits=logits)
                a = d.sample()
                live = np.array([not t.done for t in trials], np.float32)
                r = np.zeros(B, np.float32)
                for i, t in enumerate(trials):
                    if t.done:
                        continue
                    r[i], ended = t.step(int(a[i]))
                    step += 1
                    if ended:
                        rec.episode(step, ended[0], ended[1], ended[2])
                X.append(x)
                A.append(a.cpu().numpy())
                LP.append(d.log_prob(a).cpu().numpy())
                V.append(v.cpu().numpy())
                R.append(r)
                M.append(live)
        X, A, LP, V, R, M = (torch.as_tensor(np.stack(z, 1), device=device) for z in (X, A, LP, V, R, M))
        L = X.shape[1]
        # [PC] GAE over the whole trial (episode ends inside a trial do not cut the return; the trial end does)
        adv, last = torch.zeros_like(R), torch.zeros(B, device=device)
        for t in reversed(range(L)):
            nv = V[:, t + 1] * M[:, t + 1] if t + 1 < L else torch.zeros(B, device=device)
            delta = (R[:, t] + gamma * nv - V[:, t]) * M[:, t]
            last = delta + gamma * lam * last * (M[:, t + 1] if t + 1 < L else 0.0)
            adv[:, t] = last
        ret = adv + V
        valid = M > 0
        adv_n = (adv - adv[valid].mean()) / (adv[valid].std() + 1e-8)
        # [PC] PPO epochs on whole trials (sequences re-evaluated from their start)
        for _ in range(cfg["epochs"]):
            for idx in torch.randperm(B, device=device).chunk(max(1, B // cfg["trials_per_minibatch"])):
                logits, v, _ = net(X[idx])
                d = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(d.log_prob(A[idx].long()) - LP[idx])
                m = M[idx]
                surr = torch.min(ratio * adv_n[idx], ratio.clamp(1 - clip, 1 + clip) * adv_n[idx])
                loss = (-(surr * m).sum() + 0.5 * (((v - ret[idx]) ** 2) * m).sum() - cfg["entropy_coef"] * (d.entropy() * m).sum()) / m.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        it += 1
        if it % cfg["log_every"] == 0:
            print(f"[meta] step={step} it={it} ma100={np.mean(rec.returns[-100:]):.3f} loss={float(loss.detach()):.4f}", flush=True)
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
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

