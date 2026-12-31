# -*- coding: utf-8 -*-
"""X01. Progress & Compress (P&C)  ·  CartPole   (단일 파일: 다른 모듈을 import하지 않음)

계보     : A2C  →  Progress & Compress (P&C)
바뀐 것   : active column 학습 → KB로 증류 + online EWC
게임     : CartPole-v1 
실행     : python CartPole/X01_Progress_and_Compress.py --seed 10          (예산 --steps = 전체 환경 step (과제 4개에 같은 몫), 끝에 모든 과제 평가 → summary.json task_returns_final·avg_all_tasks, 결과: runs/Progress_and_Compress_CartPole/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Progress & Compress (P&C)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : knowledge base KB (policy), active column (actor-critic with lateral connections from KB features)   ◀
Parameters : rollout n, γ, entropy coefficient, distillation steps, EWC weight λ and decay γ_F
for each task k = 1 … K in the sequence do
    Progress: re-initialize the active column and train it with A2C on task k (KB frozen)   ◀
    Compress: train KB on KL(π_active ‖ π_KB) over task-k states + λ Σ F (θ_KB − θ*)²   ◀
    Online EWC: F ← γ_F F + F_k (diagonal Fisher of KB on task k), θ* ← θ_KB   ◀
end for
After the last task: evaluate on every task (per-task returns, average) to measure forgetting   ◀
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


NAME = "Progress_and_Compress_CartPole"
ENV_ID = "CartPole-v1"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=400000, hidden=64, gamma=0.99, lr=0.0007,
    lr_kb=0.001, rollout=16, entropy=0.01, progress_frac=0.8,
    distill_states=20000, distill_steps=2000, ewc=100.0, ewc_gamma=0.9,
    eval_episodes=5,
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


TASKS = [dict(length=0.5), dict(length=1.0), dict(length=0.25, force_mag=5.0), dict(gravity=15.0)]


def set_task(env, k):
    """CartPole 물리 변경: 막대 길이·밀어내는 힘·중력."""
    u = env.unwrapped
    u.gravity, u.length, u.force_mag = 9.8, 0.5, 10.0
    for key, v in TASKS[k].items():
        setattr(u, key, v)
    u.polemass_length = u.masspole * u.length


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


class KB(nn.Module):
    """knowledge base: 과제 공통 정책 (distillation + online EWC로만 학습)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.l1, self.l2, self.pi = nn.Linear(n, h), nn.Linear(h, h), nn.Linear(h, m)

    def forward(self, s):
        h1 = torch.tanh(self.l1(s))
        h2 = torch.tanh(self.l2(h1))
        return self.pi(h2), (h1, h2)


class Active(nn.Module):
    """active column: KB 은닉 특징을 lateral adaptor로 받는 actor-critic (과제마다 새로 만든다)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.l1, self.l2 = nn.Linear(n, h), nn.Linear(h, h)
        self.u1, self.u2 = nn.Linear(h, h, bias=False), nn.Linear(h, h, bias=False)
        self.pi, self.v = nn.Linear(h, m), nn.Linear(h, 1)

    def forward(self, s, kb_h):
        k1, k2 = (x.detach() for x in kb_h)
        h1 = torch.tanh(self.l1(s) + self.u1(k1))
        h2 = torch.tanh(self.l2(h1) + self.u2(k2))
        return self.pi(h2), self.v(h2).squeeze(-1)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = torch.device("cpu")                                    # 작은 MLP: CPU
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                         # 스모크 축소
        cfg.update(rollout=32, segment=8, batch_segments=2)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    n, m = env.observation_space.shape[0], int(env.action_space.n)
    K, gamma, H = len(TASKS), cfg["gamma"], cfg["hidden"]
    per_task = total_steps // K
    t0, step = time.time(), 0
    # [PC] Input  : knowledge base KB (policy), active column (actor-critic with lateral connections from KB features)
    kb = KB(n, m, H)
    kb_opt = optim.Adam(kb.parameters(), lr=cfg["lr_kb"])
    fisher, theta_star = None, None
    # [PC] Parameters : rollout n, γ, entropy coefficient, distillation steps, EWC weight λ and decay γ_F
    # [PC] for each task k = 1 … K in the sequence do
    for k in range(K):
        set_task(env, k)
        active = Active(n, m, H)
        opt = optim.Adam(active.parameters(), lr=cfg["lr"])
        s, _ = env.reset(seed=seed + k)
        ret, length = 0.0, 0
        n_progress = int(per_task * cfg["progress_frac"])
        task_end = step + per_task if k < K - 1 else total_steps
        states = []
        # [PC] Progress: re-initialize the active column and train it with A2C on task k (KB frozen)
        while step < task_end:
            S, A, R, D = [], [], [], []
            for _ in range(cfg["rollout"]):
                x = torch.as_tensor(s, dtype=torch.float32)[None]
                with torch.no_grad():
                    logits, _ = active(x, kb(x)[1])
                    a = int(torch.distributions.Categorical(logits=logits).sample())
                s2, r, terminated, truncated, _ = env.step(a)
                S.append(s), A.append(a), R.append(r), D.append(float(terminated))
                if step >= task_end - (per_task - n_progress):
                    states.append(s)
                step, ret, length = step + 1, ret + float(r), length + 1
                s = s2
                if terminated or truncated:
                    rec.episode(step, ret, length, is_success(terminated, r))
                    print(f"[{name}] task {k} episode {len(rec.returns)} return={ret:.1f} step={step} ({time.time() - t0:.0f}s)", flush=True)
                    s, _ = env.reset()
                    ret, length = 0.0, 0
                if step >= task_end:
                    break
            Sx = torch.as_tensor(np.asarray(S), dtype=torch.float32)
            with torch.no_grad():
                x = torch.as_tensor(s, dtype=torch.float32)[None]
                boot = active(x, kb(x)[1])[1].item() if not D[-1] else 0.0
            G, g = np.zeros(len(R), np.float32), boot
            for t in reversed(range(len(R))):
                g = R[t] + gamma * g * (1 - D[t])
                G[t] = g
            logits, v = active(Sx, kb(Sx)[1])
            dist = torch.distributions.Categorical(logits=logits)
            adv = torch.as_tensor(G) - v.detach()
            loss = -(dist.log_prob(torch.as_tensor(A)) * adv).mean() + 0.5 * F.mse_loss(v, torch.as_tensor(G)) \
                - cfg["entropy"] * dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(active.parameters(), 0.5)
            opt.step()
        # [PC] Compress: train KB on KL(π_active ‖ π_KB) over task-k states + λ Σ F (θ_KB − θ*)²
        St = torch.as_tensor(np.asarray(states[-cfg["distill_states"]:]), dtype=torch.float32)
        with torch.no_grad():
            p_act = torch.softmax(active(St, kb(St)[1])[0], -1)
        for _ in range(cfg["distill_steps"]):
            j = torch.as_tensor(rng.integers(0, len(St), 256))
            logq = torch.log_softmax(kb(St[j])[0], -1)
            loss = (p_act[j] * (torch.log(p_act[j] + 1e-8) - logq)).sum(-1).mean()
            if fisher is not None:
                loss = loss + cfg["ewc"] * sum((f * (p - t) ** 2).sum() for f, p, t in zip(fisher, kb.parameters(), theta_star))
            kb_opt.zero_grad()
            loss.backward()
            kb_opt.step()
        # [PC] Online EWC: F ← γ_F F + F_k (diagonal Fisher of KB on task k), θ* ← θ_KB
        new_f = [torch.zeros_like(p) for p in kb.parameters()]
        for i in range(min(200, len(St))):
            logq = torch.log_softmax(kb(St[i:i + 1])[0], -1)[0]
            a = int(torch.distributions.Categorical(logits=logq).sample())
            kb.zero_grad()
            logq[a].backward()
            for f, p in zip(new_f, kb.parameters()):
                f += p.grad.detach() ** 2 / min(200, len(St))
        fisher = new_f if fisher is None else [cfg["ewc_gamma"] * f + nf for f, nf in zip(fisher, new_f)]
        theta_star = [p.detach().clone() for p in kb.parameters()]
        print(f"[{name}] task {k} compressed (distill KL={loss.item():.4f})", flush=True)

    def policy_of(k):
        return lambda s: int(torch.argmax(kb(torch.as_tensor(s, dtype=torch.float32)[None])[0]))
    # [PC] After the last task: evaluate on every task (per-task returns, average) to measure forgetting
    scores = [np.mean([run_episode(env, policy_of(k), k, 500) for _ in range(cfg["eval_episodes"])]) for k in range(K)]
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

