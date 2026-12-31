# -*- coding: utf-8 -*-
"""X02. CLEAR  ·  CartPole   (단일 파일: 다른 모듈을 import하지 않음)

계보     : IMPALA  →  CLEAR
바뀐 것   : 재생 segment에 행동·가치 복제 항 (V-trace)
게임     : CartPole-v1 
실행     : python CartPole/X02_CLEAR.py --seed 10          (예산 --steps = 전체 환경 step (과제 4개에 같은 몫), 끝에 모든 과제 평가 → summary.json task_returns_final·avg_all_tasks, 결과: runs/CLEAR_CartPole/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — CLEAR   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : actor-critic π_θ, V_θ; replay buffer of past segments with behavior logits μ and values V_μ (reservoir)   ◀
Parameters : segment length T, segments per batch B, γ, entropy, cloning weights λ_π, λ_V
for each task k = 1 … K in the sequence do
    Collect B segments of T steps with π_θ on task k; store them with μ and V_μ
    Batch = the B new segments + B segments sampled from the replay buffer   ◀
    V-trace targets v_s and advantages ρ_t (r_t + γ v_{s,t+1} − V(s_t)) over the batch
    IMPALA loss + on replayed segments λ_π KL(μ ‖ π_θ) + λ_V (V_θ − V_μ)²   ◀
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


NAME = "CLEAR_CartPole"
ENV_ID = "CartPole-v1"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=400000, hidden=64, gamma=0.99, lr=0.0005,
    segment=20, batch_segments=8, entropy=0.01, replay_size=5000,
    policy_cloning=0.01, value_cloning=0.005, eval_episodes=5,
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


class AC(nn.Module):
    """actor-critic (logits, V)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        self.pi, self.v = nn.Linear(h, m), nn.Linear(h, 1)

    def forward(self, s):
        x = self.body(s)
        return self.pi(x), self.v(x).squeeze(-1)


def vtrace(logp_pi, logp_mu, r, d, v, v_last, gamma, rho_bar=1.0, c_bar=1.0):
    """V-trace (Espeholt 2018). 입력 (T, B). 반환 vs (T, B), pg advantage (T, B)."""
    rho = torch.exp(logp_pi - logp_mu).clamp(max=rho_bar)
    c = torch.exp(logp_pi - logp_mu).clamp(max=c_bar)
    T = r.shape[0]
    v_next = torch.cat([v[1:], v_last[None]], 0)
    delta = rho * (r + gamma * (1 - d) * v_next - v)
    vs_minus_v, acc = torch.zeros_like(v), torch.zeros_like(v_last)
    for t in reversed(range(T)):
        acc = delta[t] + gamma * (1 - d[t]) * c[t] * acc
        vs_minus_v[t] = acc
    vs = v + vs_minus_v
    vs_next = torch.cat([vs[1:], v_last[None]], 0)
    adv = rho * (r + gamma * (1 - d) * vs_next - v)
    return vs.detach(), adv.detach()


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
    # [PC] Input  : actor-critic π_θ, V_θ; replay buffer of past segments with behavior logits μ and values V_μ (reservoir)
    net = AC(n, m, H)
    opt = optim.Adam(net.parameters(), lr=cfg["lr"])
    T, B = cfg["segment"], cfg["batch_segments"]
    replay, seen = [], 0
    # [PC] Parameters : segment length T, segments per batch B, γ, entropy, cloning weights λ_π, λ_V
    # [PC] for each task k = 1 … K in the sequence do
    for k in range(K):
        set_task(env, k)
        s, _ = env.reset(seed=seed + k)
        ret, length = 0.0, 0
        task_end = step + per_task if k < K - 1 else total_steps
        while step < task_end:
            # [PC] Collect B segments of T steps with π_θ on task k; store them with μ and V_μ
            new = []
            for _ in range(B):
                seg = dict(s=[], a=[], r=[], d=[], logits=[], v=[])
                for _ in range(T):
                    with torch.no_grad():
                        logits, v = net(torch.as_tensor(s, dtype=torch.float32)[None])
                    a = int(torch.distributions.Categorical(logits=logits).sample())
                    s2, r, terminated, truncated, _ = env.step(a)
                    for key, val in zip(("s", "a", "r", "d", "logits", "v"), (s, a, r, float(terminated), logits[0].numpy(), v.item())):
                        seg[key].append(val)
                    step, ret, length = step + 1, ret + float(r), length + 1
                    s = s2
                    if terminated or truncated:
                        rec.episode(step, ret, length, is_success(terminated, r))
                        print(f"[{name}] task {k} episode {len(rec.returns)} return={ret:.1f} step={step} replay={len(replay)} "
                              f"({time.time() - t0:.0f}s)", flush=True)
                        s, _ = env.reset()
                        ret, length = 0.0, 0
                        seg["d"][-1] = 1.0                           # 시간 절단도 segment 안에서는 끊는다
                seg["s_last"] = s
                seg = {key: np.asarray(val, np.float32) for key, val in seg.items()}
                new.append(seg)
                # reservoir sampling: 모든 과제의 segment가 같은 확률로 남는다
                seen += 1
                if len(replay) < cfg["replay_size"]:
                    replay.append(seg)
                else:
                    j = int(rng.integers(0, seen))
                    if j < cfg["replay_size"]:
                        replay[j] = seg
            # [PC] Batch = the B new segments + B segments sampled from the replay buffer
            old = [replay[int(i)] for i in rng.integers(0, len(replay), B)]
            batch = new + old
            st = lambda key: torch.as_tensor(np.stack([b[key] for b in batch], 1))
            S, A, R, D, MU, VB = st("s"), st("a").long(), st("r"), st("d"), st("logits"), st("v")
            s_last = torch.as_tensor(np.stack([b["s_last"] for b in batch]))
            logits, v = net(S)
            with torch.no_grad():
                v_last = net(s_last)[1]
            logp = torch.log_softmax(logits, -1)
            logp_a = logp.gather(-1, A[..., None])[..., 0]
            logmu_a = torch.log_softmax(MU, -1).gather(-1, A[..., None])[..., 0]
            # [PC] V-trace targets v_s and advantages ρ_t (r_t + γ v_{s,t+1} − V(s_t)) over the batch
            vs, adv = vtrace(logp_a.detach(), logmu_a, R, D, v.detach(), v_last, gamma)
            # [PC] IMPALA loss + on replayed segments λ_π KL(μ ‖ π_θ) + λ_V (V_θ − V_μ)²
            ent = -(logp.exp() * logp).sum(-1).mean()
            loss = -(logp_a * adv).mean() + 0.5 * F.mse_loss(v, vs) - cfg["entropy"] * ent
            mu_old = torch.softmax(MU[:, B:], -1)
            kl = (mu_old * (torch.log(mu_old + 1e-8) - logp[:, B:])).sum(-1).mean()
            loss = loss + cfg["policy_cloning"] * kl + cfg["value_cloning"] * F.mse_loss(v[:, B:], VB[:, B:])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 40.0)
            opt.step()

    def policy_of(k):
        return lambda s: int(torch.argmax(net(torch.as_tensor(s, dtype=torch.float32)[None])[0]))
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

