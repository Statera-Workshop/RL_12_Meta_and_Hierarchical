# -*- coding: utf-8 -*-
"""X03. CompoNet  ·  MountainCarContinuous   (단일 파일: 다른 모듈을 import하지 않음)

계보     : SAC  →  CompoNet
바뀐 것   : 과제마다 모듈 추가, 이전 모듈 출력의 attention 조합
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuous/X03_CompoNet.py --seed 10          (예산 --steps = 전체 환경 step (과제 4개에 같은 몫), 끝에 모든 과제 평가 → summary.json task_returns_final·avg_all_tasks, 결과: runs/CompoNet_MountainCarContinuous/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — CompoNet   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : growing actor, one module per task (attention over earlier modules' outputs + internal policy); SAC critics per task   ◀
Parameters : SAC α, τ, γ, |B|, warm-up steps per task
for each task k = 1 … K in the sequence do
    Add module k: query from s, keys from the outputs of modules 1 … k−1; freeze earlier modules   ◀
    a ~ π_k(· | s) (random during the warm-up); store the transition
    SAC update of module k and the task-k critics   ◀
end for
After the last task: module k on task k for every k (earlier modules are frozen, so no forgetting by design)   ◀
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


NAME = "CompoNet_MountainCarContinuous"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=200000, hidden=128, gamma=0.99, lr=0.0003,
    tau=0.005, alpha0=0.2, batch_size=256, warmup=5000,
    eval_episodes=3,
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


TASKS = [0.0015, 0.0011, 0.0021, 0.0013]                  # MountainCarContinuous engine power (기본 0.0015)


def set_task(env, k):
    env.unwrapped.power = float(TASKS[k])


def run_episode(env, policy, k, max_steps=1000):
    """과제 k에서 policy(s) 한 episode (평가용, 학습 없음)."""
    set_task(env, k)
    s, _ = env.reset()
    ret = 0.0
    for _ in range(max_steps):
        s, r, terminated, truncated, _ = env.step(policy(s))
        ret += float(r)
        if terminated or truncated:
            break
    return ret


def write_cl(out_dir, scores, extra=None):
    """모든 과제 평가 결과를 summary.json에 붙인다."""
    path = os.path.join(out_dir, "summary.json")
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    summary.update(task_returns_final=[round(float(x), 2) for x in scores], avg_all_tasks=round(float(np.mean(scores)), 2), **(extra or {}))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


class Module(nn.Module):
    """CompoNet 모듈: 이전 모듈들의 행동 평균을 attention으로 조합 + 내부 정책 (마지막 층 0으로 시작)."""

    def __init__(self, n, m, h, n_prev, d_att=32):
        super().__init__()
        self.n_prev, self.m = n_prev, m
        self.enc = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        if n_prev:
            self.q, self.k = nn.Linear(h, d_att), nn.Linear(m, d_att)
        self.internal = nn.Linear(h + m, 2 * m)
        nn.init.zeros_(self.internal.weight)
        nn.init.zeros_(self.internal.bias)

    def forward(self, s, prev):
        """prev: (B, n_prev, m) 이전 모듈의 tanh 전 평균. 반환 (평균, log std)."""
        h = self.enc(s)
        if self.n_prev:
            att = torch.softmax((self.q(h)[:, None, :] * self.k(prev)).sum(-1) / np.sqrt(self.q.out_features), -1)
            comp = (att[..., None] * prev).sum(1)
        else:
            comp = torch.zeros(s.shape[0], self.m, device=s.device)
        out = self.internal(torch.cat([h, comp], -1))
        mean = comp + out[:, :self.m]
        log_std = (out[:, self.m:] - 0.5).clamp(-5, 2)              # 처음 std ≈ e^-0.5
        return mean, log_std


class CompoActor(nn.Module):
    def __init__(self, modules):
        super().__init__()
        self.mods = nn.ModuleList(modules)

    def means(self, s, upto):
        """모듈 0..upto−1의 평균을 차례로 계산 (각 모듈은 자기 앞의 평균들을 본다)."""
        outs = []
        for j in range(upto):
            prev = torch.stack(outs, 1) if outs else None
            mean, _ = self.mods[j](s, prev)
            outs.append(mean.detach())
        return torch.stack(outs, 1) if outs else None

    def forward(self, s, k, deterministic=False):
        prev = self.means(s, k)
        mean, log_std = self.mods[k](s, prev)
        if deterministic:
            return torch.tanh(mean), None
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        logp = (torch.distributions.Normal(mean, std).log_prob(u) - torch.log(1 - a ** 2 + 1e-6)).sum(-1)
        return a, logp


class Critic2(nn.Module):
    def __init__(self, n, m, h):
        super().__init__()
        mk = lambda: nn.Sequential(nn.Linear(n + m, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.q1, self.q2 = mk(), mk()

    def forward(self, s, a):
        x = torch.cat([s, a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                         # 스모크 축소
        cfg.update(warmup=200, batch_size=64)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n, m = env.observation_space.shape[0], env.action_space.shape[0]
    K, H = len(TASKS), cfg["hidden"]
    per_task = total_steps // K
    t0, step = time.time(), 0
    # [PC] Input  : growing actor, one module per task (attention over earlier modules' outputs + internal policy); SAC critics per task
    actor = CompoActor([]).to(device)
    # [PC] Parameters : SAC α, τ, γ, |B|, warm-up steps per task
    # [PC] for each task k = 1 … K in the sequence do
    for k in range(K):
        set_task(env, k)
        # [PC] Add module k: query from s, keys from the outputs of modules 1 … k−1; freeze earlier modules
        for p in actor.parameters():
            p.requires_grad_(False)
        actor.mods.append(Module(n, m, H, k).to(device))
        aopt = optim.Adam(actor.mods[k].parameters(), lr=cfg["lr"])
        critic = Critic2(n, m, H).to(device)
        target = copy.deepcopy(critic)
        copt = optim.Adam(critic.parameters(), lr=cfg["lr"])
        log_alpha = torch.full((1,), float(np.log(cfg["alpha0"])), device=device, requires_grad=True)
        alpha_opt = optim.Adam([log_alpha], lr=cfg["lr"])
        task_end = step + per_task if k < K - 1 else total_steps
        cap = task_end - step + 1
        S, A, R, S2, D = (np.zeros((cap, n), np.float32), np.zeros((cap, m), np.float32), np.zeros(cap, np.float32),
                          np.zeros((cap, n), np.float32), np.zeros(cap, np.float32))
        nb, local = 0, 0
        s, _ = env.reset(seed=seed + k)
        ret, length = 0.0, 0
        while step < task_end:
            # [PC] a ~ π_k(· | s) (random during the warm-up); store the transition
            if local < cfg["warmup"]:
                a = rng.uniform(-1, 1, m).astype(np.float32)
            else:
                with torch.no_grad():
                    a = actor(torch.as_tensor(s, dtype=torch.float32, device=device)[None], k)[0][0].cpu().numpy()
            s2, r, terminated, truncated, _ = env.step(a)
            S[nb], A[nb], R[nb], S2[nb], D[nb] = s, a, r, s2, float(terminated)
            nb, local, step = nb + 1, local + 1, step + 1
            s, ret, length = s2, ret + float(r), length + 1
            if terminated or truncated:
                rec.episode(step, ret, length, is_success(terminated, r))
                print(f"[{name}] task {k} episode {len(rec.returns)} return={ret:.1f} step={step} alpha={log_alpha.exp().item():.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                s, _ = env.reset()
                ret, length = 0.0, 0
            if nb < cfg["batch_size"]:
                continue
            # [PC] SAC update of module k and the task-k critics
            idx = rng.integers(0, nb, cfg["batch_size"])
            f = lambda x: torch.as_tensor(x[idx], device=device)
            bs, ba, br, bs2, bd = f(S), f(A), f(R), f(S2), f(D)
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                a2, lp2 = actor(bs2, k)
                q1t, q2t = target(bs2, a2)
                y = br + cfg["gamma"] * (1 - bd) * (torch.min(q1t, q2t) - alpha * lp2)
            q1, q2 = critic(bs, ba)
            closs = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            copt.zero_grad()
            closs.backward()
            copt.step()
            an, lp = actor(bs, k)
            q1n, q2n = critic(bs, an)
            aloss = (alpha * lp - torch.min(q1n, q2n)).mean()
            aopt.zero_grad()
            aloss.backward()
            aopt.step()
            al = -(log_alpha * (lp.detach() - m)).mean()
            alpha_opt.zero_grad()
            al.backward()
            alpha_opt.step()
            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target.parameters()):
                    tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)

    def policy_of(k):
        def pol(s):
            with torch.no_grad():
                return actor(torch.as_tensor(s, dtype=torch.float32, device=device)[None], k, deterministic=True)[0][0].cpu().numpy()
        return pol

    # [PC] After the last task: module k on task k for every k (earlier modules are frozen, so no forgetting by design)
    scores = [np.mean([run_episode(env, policy_of(k), k) for _ in range(cfg["eval_episodes"])]) for k in range(K)]
    print(f"[{name}] final per-task returns {np.round(scores, 1).tolist()} avg={np.mean(scores):.1f}", flush=True)
    env.close()
    rec.close()
    write_cl(out_dir, scores)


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

