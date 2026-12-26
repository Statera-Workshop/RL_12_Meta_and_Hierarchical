# -*- coding: utf-8 -*-
"""P13. Online Policy Adaptation (RMA)  ·  MountainCarContinuousPower   (단일 파일: 다른 모듈을 import하지 않음)

계보     : SAC  →  Online Policy Adaptation (RMA)
바뀐 것   : 특권 정보 e의 encoder로 정책 학습 → 행동 이력에서 z를 추정하는 적응 모듈 (Rapid Motor Adaptation)
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuousPower/P13_RMA.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/RMA_MountainCarContinuousPower/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Online Policy Adaptation (RMA)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : environment-factor encoder μ(e) → z (e = privileged engine power), base policy π(a | s, z) with SAC critics,   ◀
             adaptation module φ(s_{t−k:t−1}, a_{t−k:t−1}) → ẑ
Parameters : share of phase-1 steps, history length k, latent size, SAC α, τ, γ, |B|
Phase 1: for episodes on random tasks: act with π(s, μ(e)); SAC updates of π and the critics, μ trained   ◀
    through the critic loss
Phase 2: for episodes on random tasks: act with π(s, φ(history)) (π, μ frozen); update φ on ‖φ(history) − μ(e)‖²   ◀
Deploy on new tasks with ẑ = φ(history) (no access to e)
"""

import argparse
import copy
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


NAME = "RMA_MountainCarContinuousPower"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=150000, teacher_frac=0.7, warmup=5000, z_dim=8,
    history=30, adapt_epochs=20, test_tasks=10, power_min=0.0009,
    power_max=0.0021, batch_size=256, hidden=256, lr=0.0003,
    gamma=0.99, tau=0.005, alpha0=0.1,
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


class Actor(nn.Module):
    """tanh Gaussian 정책. 마지막 층을 0으로 두면 처음 평균 행동 = 0."""

    def __init__(self, n, m, h, zero_last=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2 * m))
        if zero_last:                                        # 잔차: 평균 0, 처음 표준편차 e^−2 ≈ 0.14 (기존 제어기를 망가뜨리지 않게)
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
            self.net[-1].bias.data[m:] = -2.0

    def forward(self, s, deterministic=False):
        mu, ls = self.net(s).chunk(2, -1)
        ls = ls.clamp(-5, 2)
        u = mu if deterministic else mu + torch.randn_like(mu) * ls.exp()
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp


class Critic(nn.Module):
    def __init__(self, n, m, h):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.q2 = nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, s, a):
        x = torch.cat([s, a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class Replay:
    def __init__(self, n, m, cap):
        self.s, self.a = np.zeros((cap, n), np.float32), np.zeros((cap, m), np.float32)
        self.r, self.s2, self.d = np.zeros(cap, np.float32), np.zeros((cap, n), np.float32), np.zeros(cap, np.float32)
        self.cap, self.i, self.n = cap, 0, 0

    def add(self, s, a, r, s2, d):
        j = self.i
        self.s[j], self.a[j], self.r[j], self.s2[j], self.d[j] = s, a, r, s2, d
        self.i, self.n = (j + 1) % self.cap, min(self.n + 1, self.cap)

    def sample(self, k, rng, device):
        idx = rng.integers(0, self.n, k)
        f = lambda x: torch.as_tensor(x[idx], device=device)
        return f(self.s), f(self.a), f(self.r), f(self.s2), f(self.d)


class SAC:
    """SAC 갱신 한 번 (Haarnoja 2018, 자동 α: 목표 엔트로피 −m). extra_params는 actor·critic 손실로 같이 학습할 모듈."""

    def __init__(self, n, m, cfg, device, zero_last=False, extra_params=()):
        self.actor, self.critic = Actor(n, m, cfg["hidden"], zero_last).to(device), Critic(n, m, cfg["hidden"]).to(device)
        self.target = copy.deepcopy(self.critic)
        self.aopt = optim.Adam(self.actor.parameters(), lr=cfg["lr"])
        self.copt = optim.Adam(list(self.critic.parameters()) + list(extra_params), lr=cfg["lr"])
        self.log_alpha = torch.full((1,), float(np.log(cfg["alpha0"])), device=device, requires_grad=True)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=cfg["lr"])
        self.m, self.cfg = m, cfg

    def update(self, s, a, r, s2, d, actor_too=True):
        cfg, alpha = self.cfg, self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, lp2 = self.actor(s2.detach())
            q1t, q2t = self.target(s2.detach(), a2)
            y = r + cfg["gamma"] * (1 - d) * (torch.min(q1t, q2t) - alpha * lp2)
        q1, q2 = self.critic(s, a)
        closs = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.copt.zero_grad()
        closs.backward()
        self.copt.step()
        if actor_too:
            an, lp = self.actor(s.detach())
            q1n, q2n = self.critic(s.detach(), an)
            aloss = (alpha * lp - torch.min(q1n, q2n)).mean()
            self.aopt.zero_grad()
            aloss.backward()
            self.aopt.step()
            al = -(self.log_alpha * (lp.detach() - self.m)).mean()
            self.alpha_opt.zero_grad()
            al.backward()
            self.alpha_opt.step()
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target.parameters()):
                tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
        return float(closs)


class History:
    """적응 모듈 입력: 최근 k step의 (s, a) (episode 시작에서는 0으로 채움)."""

    def __init__(self, k, n, m):
        self.k, self.buf = k, np.zeros((k, n + m), np.float32)

    def reset(self):
        self.buf[:] = 0.0

    def push(self, s, a):
        self.buf = np.roll(self.buf, -1, 0)
        self.buf[-1] = np.concatenate([s, a])

    def get(self):
        return self.buf.reshape(-1).copy()


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(warmup=500, batch_size=64, test_tasks=2)
    rec = Recorder(out_dir, name, seed)
    n, m, zd, k = 2, 1, cfg["z_dim"], cfg["history"]
    p_lo, p_hi = cfg["power_min"], cfg["power_max"]
    e_of = lambda p: np.array([(p - p_lo) / (p_hi - p_lo) * 2 - 1], np.float32)      # 특권 정보 e (정규화한 엔진 힘)
    # [PC] Input  : environment-factor encoder μ(e) → z (e = privileged engine power), base policy π(a | s, z) with SAC critics,
    mu = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, zd)).to(device)
    sac = SAC(n + zd, m, cfg, device, extra_params=mu.parameters())
    phi = nn.Sequential(nn.Linear(k * (n + m), 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, zd)).to(device)
    phi_opt = optim.Adam(phi.parameters(), lr=cfg["lr"])
    # [PC] Parameters : share of phase-1 steps, history length k, latent size, SAC α, τ, γ, |B|
    buf = Replay(n + 1, m, total_steps + 1)                       # 상태 + e를 저장하고 z = μ(e)는 갱신 때 다시 계산
    hist = History(k, n, m)
    teacher_steps = int(cfg["teacher_frac"] * total_steps)
    step, first, t0 = 0, True, time.time()

    def z_of(e_batch):
        return mu(e_batch)

    # [PC] Phase 1: for episodes on random tasks: act with π(s, μ(e)); SAC updates of π and the critics, μ trained
    while step < teacher_steps:
        power = rng.uniform(p_lo, p_hi)
        env = make_task(power)
        s, _ = env.reset(seed=seed if first else int(rng.integers(1 << 30)))
        first, e, ret, length = False, e_of(power), 0.0, 0
        while True:
            with torch.no_grad():
                z = z_of(torch.as_tensor(e, device=device)[None])
                a = env.action_space.sample() if step < cfg["warmup"] else \
                    sac.actor(torch.cat([torch.as_tensor(s, device=device, dtype=torch.float32)[None], z], -1))[0][0].cpu().numpy()
            s2, r, terminated, truncated, _ = env.step(np.asarray(a, np.float32))
            buf.add(np.concatenate([s, e]), a, r, np.concatenate([s2, e]), float(terminated))
            s, ret, length, step = s2, ret + float(r), length + 1, step + 1
            if step >= cfg["batch_size"]:
                bs, ba, br, bs2, bd = buf.sample(cfg["batch_size"], rng, device)
                z_b = z_of(bs[:, n:])
                sac.update(torch.cat([bs[:, :n], z_b], -1), ba, br, torch.cat([bs2[:, :n], z_b], -1), bd, actor_too=step > cfg["warmup"])
            if terminated or truncated or step >= teacher_steps:
                break
        env.close()
        rec.episode(step, ret, length, is_success(terminated, r))
        print(f"[{name}] phase1 episode {len(rec.returns)} power={power:.5f} return={ret:.1f} step={step} ({time.time() - t0:.0f}s)", flush=True)
    # [PC] Phase 2: for episodes on random tasks: act with π(s, φ(history)) (π, μ frozen); update φ on ‖φ(history) − μ(e)‖²
    while step < total_steps:
        power = rng.uniform(p_lo, p_hi)
        env = make_task(power)
        s, _ = env.reset(seed=int(rng.integers(1 << 30)))
        hist.reset()
        with torch.no_grad():
            z_true = z_of(torch.as_tensor(e_of(power), device=device)[None])
        H, ret, length, lossv = [], 0.0, 0, 0.0
        while True:
            h = hist.get()
            H.append(h)
            with torch.no_grad():
                z_hat = phi(torch.as_tensor(h, device=device)[None])
                a = sac.actor(torch.cat([torch.as_tensor(s, device=device, dtype=torch.float32)[None], z_hat], -1), deterministic=True)[0][0].cpu().numpy()
            s2, r, terminated, truncated, _ = env.step(np.asarray(a, np.float32))
            hist.push(s, a)
            s, ret, length, step = s2, ret + float(r), length + 1, step + 1
            if terminated or truncated or step >= total_steps:
                break
        env.close()
        Hb = torch.as_tensor(np.asarray(H), device=device)
        for _ in range(cfg["adapt_epochs"]):
            i = torch.as_tensor(rng.integers(0, len(Hb), min(len(Hb), 256)), device=device)
            lossv = F.mse_loss(phi(Hb[i]), z_true.expand(len(i), -1))
            phi_opt.zero_grad()
            lossv.backward()
            phi_opt.step()
        rec.episode(step, ret, length, is_success(terminated, r))
        print(f"[{name}] phase2 episode {len(rec.returns)} power={power:.5f} return={ret:.1f} adapt_loss={float(lossv):.4f} ({time.time() - t0:.0f}s)", flush=True)
    # 의사코드 밖: 새 과제(시험 엔진 힘)에서 배포 성능 → normalized = 100 (반환 − 무작위) / (규칙 − 무작위)
    trng = np.random.default_rng(seed + 50_000)
    res, rnd, rule = [], [], []
    for j in range(cfg["test_tasks"]):
        power = trng.uniform(p_lo, p_hi)
        for kind in range(3):
            env = make_task(power)
            env.action_space.seed(seed + 60_000 + j)
            s, _ = env.reset(seed=seed + 70_000 + j)
            hist.reset()
            ret = 0.0
            while True:
                if kind == 0:
                    with torch.no_grad():
                        z_hat = phi(torch.as_tensor(hist.get(), device=device)[None])
                        a = sac.actor(torch.cat([torch.as_tensor(s, device=device, dtype=torch.float32)[None], z_hat], -1), deterministic=True)[0][0].cpu().numpy()
                elif kind == 1:
                    a = env.action_space.sample()
                else:
                    a = rule_action(s)
                s2, r, terminated, truncated, _ = env.step(np.asarray(a, np.float32))
                hist.push(s, np.asarray(a, np.float32).reshape(-1))
                s, ret = s2, ret + float(r)
                if terminated or truncated:
                    break
            env.close()
            (res, rnd, rule)[kind].append(ret)
    extra = dict(test_return=round(float(np.mean(res)), 3), random_return=round(float(np.mean(rnd)), 3),
                 rule_return=round(float(np.mean(rule)), 3),
                 normalized=round(100 * (np.mean(res) - np.mean(rnd)) / (np.mean(rule) - np.mean(rnd)), 2))
    print(f"[{name}] test tasks: deployed={extra['test_return']} random={extra['random_return']} rule={extra['rule_return']} "
          f"normalized={extra['normalized']}", flush=True)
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

