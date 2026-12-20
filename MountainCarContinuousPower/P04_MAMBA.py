# -*- coding: utf-8 -*-
"""P04. MAMBA  ·  MountainCarContinuousPower   (단일 파일: 다른 모듈을 import하지 않음)

계보     : RL² (PPO) + Dreamer V1  →  MAMBA
바뀐 것   : 과제 belief를 조건으로 하는 세계 모델 + 상상 속 actor-critic
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuousPower/P04_MAMBA.py --seed 10          (결과: runs/MAMBA_MountainCarContinuousPower/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — MAMBA   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : task belief b (GRU over the transitions of the current trial), world model (Δs, r̂, ĉ) = f(s, a, b),   ◀
    actor π(a | s, b), critic V(s, b) with a target;  task distribution: MountainCarContinuous with engine power ~ U[0.0009, 0.0021] (default 0.0015)
Parameters : episodes per trial, imagination horizon H, γ, λ, segment length L, batch, train every U steps
while the step budget remains do
    Sample a task; run its episodes with a ~ π(· | s, b), updating b after every transition (b is not reset between the episodes);   ◀
        store the trial with the belief before each step; every U steps train on segments of stored trials:
        re-run b over a segment from its stored start, fit f(s, a, b) to (Δs, r, d) and the GRU through it   ◀
        Imagine H steps from the segment's (s, b) with f and π (b fixed during imagination)
        λ-returns with r̂, ĉ and the target critic
        Critic: regress V(s, b) on the λ-returns
        Actor: maximize the λ-returns by backpropagation through f (Dreamer V1 style)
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


NAME = "MAMBA_MountainCarContinuousPower"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=300000, hidden=128, belief_dim=8, lr_model=0.001,
    lr_actor=0.0001, lr_critic=0.0003, horizon=15, gamma=0.99,
    lambda_=0.95, seg_len=32, batch_size=32, train_every=10,
    prefill=5000, buffer_trials=200, episodes_per_trial=2, return_scale=10.0,
    tau=0.02, power_min=0.0009, power_max=0.0021,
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


def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o))


class Belief(nn.Module):
    """과제 belief: GRU가 (s, a, r, s') 전이를 읽어 b를 갱신 (VariBAD식 결정적 encoder)."""

    def __init__(self, b_dim, hidden):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(6, hidden), nn.ELU())
        self.gru = nn.GRUCell(hidden, b_dim)

    def forward(self, b, tr):
        return self.gru(self.inp(tr), b)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(prefill=600, train_every=20, batch_size=8, seg_len=16, horizon=5)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    import copy
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    sn = torch.tensor([1 / 1.2, 1 / 0.07], device=device)
    Hd, Bd = cfg["hidden"], cfg["belief_dim"]

    # [PC] Input  : task belief b (GRU over the transitions of the current trial), world model (Δs, r̂, ĉ) = f(s, a, b),
    enc = Belief(Bd, Hd).to(device)
    model = mlp(2 + 1 + Bd, 2 + 2, Hd).to(device)                     # → Δs (정규화), r̂, 종료 logit
    actor = mlp(2 + Bd, 2, Hd).to(device)                             # → 평균, log 표준편차
    critic = mlp(2 + Bd, 1, Hd).to(device)
    critic_t = copy.deepcopy(critic)
    opt_m = optim.Adam(list(enc.parameters()) + list(model.parameters()), lr=cfg["lr_model"])
    opt_a, opt_c = optim.Adam(actor.parameters(), lr=cfg["lr_actor"]), optim.Adam(critic.parameters(), lr=cfg["lr_critic"])
    # [PC] Parameters : episodes per trial, imagination horizon H, γ, λ, segment length L, batch, train every U steps
    Hz, gamma, lam = cfg["horizon"], cfg["gamma"], cfg["lambda_"]
    trials = deque(maxlen=cfg["buffer_trials"])                      # trial마다 (s, a, r, s2, term, b_before) 목록

    def step_model(s, a, b):
        out = model(torch.cat([s * sn, a, b], -1))
        return s + out[..., :2] / sn, out[..., 2], out[..., 3]

    def act(s, b, explore):
        out = actor(torch.cat([s * sn, b], -1))
        mean, std = out[..., :1], out[..., 1:].clamp(-4, 1).exp()
        u = mean + std * torch.randn_like(mean) if explore else mean
        return torch.tanh(u)

    def run_trial(step, explore=True):
        """과제 하나(새 power)에서 episode 여러 개, belief는 trial 안에서 유지."""
        p = float(rng.uniform(cfg["power_min"], cfg["power_max"]))
        env = make_task(p)
        b = torch.zeros(1, Bd, device=device)
        tr = []
        for e in range(cfg["episodes_per_trial"]):
            s, _ = env.reset(seed=int(rng.integers(1 << 30)))
            ret, length = 0.0, 0
            while True:
                with torch.no_grad():
                    a = act(T(s).unsqueeze(0), b, explore)[0].cpu().numpy() if step >= cfg["prefill"] else env.action_space.sample()
                s2, r, terminated, truncated, _ = env.step(a)
                tr.append((s, a, float(r), s2, float(terminated), b[0].cpu().numpy()))
                with torch.no_grad():
                    b = enc(b, T(np.concatenate([np.asarray(s) * sn.cpu().numpy(), a, [r / 100.0],
                                                 np.asarray(s2) * sn.cpu().numpy()])).unsqueeze(0))
                step += 1
                ret += float(r)
                length += 1
                s = s2
                if step % cfg["train_every"] == 0 and len(trials) > 0 and step > cfg["prefill"]:
                    train_once()
                if terminated or truncated:
                    break
            rec.episode(step, ret, length, is_success(terminated, r))
        env.close()
        trials.append(tr)
        return step

    def sample_segments():
        """trial에서 길이 L 구간들, 시작 belief는 저장값 (stored state)."""
        out = [[] for _ in range(6)]
        L = cfg["seg_len"]
        for _ in range(cfg["batch_size"]):
            tr = trials[int(rng.integers(len(trials)))]
            st = int(rng.integers(0, max(1, len(tr) - L)))
            seg = tr[st:st + L]
            while len(seg) < L:
                seg = seg + seg[-1:]
            for k in range(6):
                out[k].append([x[k] for x in seg])
        return [T(np.asarray(o, dtype=np.float32)) for o in out]

    def train_once():
        S, A, R, S2, TE, B0 = sample_segments()                      # (B, L, ...)
        A = A.reshape(*A.shape[:2], 1)
        # 의사코드 model: world model + belief on real segments
        b, bs = B0[:, 0], []
        for t in range(S.shape[1]):
            bs.append(b)
            b = enc(b, torch.cat([S[:, t] * sn, A[:, t], R[:, t:t + 1] / 100.0, S2[:, t] * sn], -1))
        Bs = torch.stack(bs, 1)
        out = model(torch.cat([S * sn, A, Bs], -1))
        loss_m = F.mse_loss(out[..., :2], (S2 - S) * sn) + F.mse_loss(out[..., 2], R / 100.0) + \
            F.binary_cross_entropy_with_logits(out[..., 3], TE)
        opt_m.zero_grad()
        loss_m.backward()
        opt_m.step()
        # 의사코드 imagine: imagination from real states with their beliefs
        s, bb = S.reshape(-1, 2), Bs.detach().reshape(-1, Bd)
        lats, rews, conts = [torch.cat([s * sn, bb], -1)], [], []
        for _ in range(Hz):
            a = act(s, bb, True)
            s, r, d = step_model(s, a, bb)
            lats.append(torch.cat([s * sn, bb], -1))
            rews.append(r * 100.0)
            conts.append(1 - torch.sigmoid(d))
        X = torch.stack(lats, 1)
        Rw, Cn = torch.stack(rews, 1), torch.stack(conts, 1)
        with torch.no_grad():
            V = critic_t(X).squeeze(-1)
        # 의사코드 returns: lambda-returns
        G, last = torch.zeros_like(Rw), V[:, -1]
        for t in reversed(range(Hz)):
            last = Rw[:, t] + gamma * Cn[:, t] * ((1 - lam) * V[:, t + 1] + lam * last)
            G[:, t] = last
        # 의사코드 critic: critic
        loss_c = F.mse_loss(critic(X[:, :-1].detach()).squeeze(-1), G.detach())
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()
        # 의사코드 actor: actor (backpropagation through the model)
        loss_a = -G.mean() / cfg["return_scale"]
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        with torch.no_grad():
            for pt, p in zip(critic_t.parameters(), critic.parameters()):
                pt.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)

    step = 0
    # [PC] while the step budget remains do
    while step < total_steps:
        # [PC] Sample a task; run its episodes with a ~ π(· | s, b), updating b after every transition (b is not reset between the episodes);
        # [PC] re-run b over a segment from its stored start, fit f(s, a, b) to (Δs, r, d) and the GRU through it
        # [PC] Imagine H steps from the segment's (s, b) with f and π (b fixed during imagination)
        # [PC] λ-returns with r̂, ĉ and the target critic
        # [PC] Critic: regress V(s, b) on the λ-returns
        # [PC] Actor: maximize the λ-returns by backpropagation through f (Dreamer V1 style)
        step = run_trial(step)
        if len(rec.returns) % 10 == 0:
            print(f"[mamba] step={step} trials={len(trials)} ma20={np.mean(rec.returns[-20:]):.2f}", flush=True)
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

