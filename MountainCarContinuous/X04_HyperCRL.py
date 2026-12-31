# -*- coding: utf-8 -*-
"""X04. HyperCRL  ·  MountainCarContinuous   (단일 파일: 다른 모듈을 import하지 않음)

계보     : PETS  →  HyperCRL
바뀐 것   : hypernetwork가 과제별 동역학 가중치 생성 + 출력 정규화
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuous/X04_HyperCRL.py --seed 10          (예산 --steps = 전체 환경 step (과제 4개에 같은 몫), 끝에 모든 과제 평가 → summary.json task_returns_final·avg_all_tasks, 결과: runs/HyperCRL_MountainCarContinuous/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — HyperCRL   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : hypernetwork H(e_k) → weights of the dynamics model f_k(s, a), task embeddings e_k, MPPI planner   ◀
Parameters : horizon, samples K, σ, λ, energy coefficient, regularizer β
for each task k = 1 … K in the sequence do
    Episode on task k: random actions first, then MPPI with f_k (score Σ r̂ + c_E · mechanical energy)   ◀
    Fit f_k on task-k data;  loss + β Σ_{j<k} ‖H(e_j) − W*_j‖²  (keeps earlier task models)   ◀
    W*_k ← H(e_k)   ◀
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


NAME = "HyperCRL_MountainCarContinuous"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=60000, d_emb=8, h_dyn=32, h_hyper=64,
    lr=0.001, K=64, horizon=60, sigma=1.0,
    lam=1.0, energy_coef=10000.0, beta=0.01, train_steps=50,
    batch_size=256, eval_episodes=2,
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


DS = np.array([0.07, 0.003], np.float32)                        # Δ(x, v) 정규화 척도


class HyperNet(nn.Module):
    """과제 임베딩 e_k → 동역학 MLP (3 → h → h → 2)의 가중치."""

    def __init__(self, n_tasks, d_emb, h_dyn, h_hyper):
        super().__init__()
        self.shapes = [(h_dyn, 3), (h_dyn,), (h_dyn, h_dyn), (h_dyn,), (2, h_dyn), (2,)]
        self.n_out = int(sum(np.prod(s) for s in self.shapes))
        self.emb = nn.Parameter(torch.randn(n_tasks, d_emb) * 0.1)
        self.net = nn.Sequential(nn.Linear(d_emb, h_hyper), nn.ReLU(), nn.Linear(h_hyper, h_hyper), nn.ReLU(),
                                 nn.Linear(h_hyper, self.n_out))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)

    def weights(self, k):
        return self.net(self.emb[k])

    def dynamics(self, w, x):
        """x: (..., 3) = [pos, 10·vel, action] → 정규화 Δ(pos, vel)."""
        ps, i = [], 0
        for s in self.shapes:
            c = int(np.prod(s))
            ps.append(w[i:i + c].view(*s))
            i += c
        h = torch.relu(x @ ps[0].T + ps[1])
        h = torch.relu(h @ ps[2].T + ps[3])
        return h @ ps[4].T + ps[5]


def model_in(s, a):
    return torch.stack([s[..., 0], 10.0 * s[..., 1], a], -1)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = pick_device(device)
    rng = np.random.default_rng(seed)
    if total_steps <= 2600:                                         # 스모크 축소
        cfg.update(K=16, horizon=20, train_steps=10)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    NT = len(TASKS)
    per_task = total_steps // NT
    ds = torch.as_tensor(DS, device=device)
    # [PC] Input  : hypernetwork H(e_k) → weights of the dynamics model f_k(s, a), task embeddings e_k, MPPI planner
    hyper = HyperNet(NT, cfg["d_emb"], cfg["h_dyn"], cfg["h_hyper"]).to(device)
    opt = optim.Adam(hyper.parameters(), lr=cfg["lr"])
    stored = {}
    # [PC] Parameters : horizon, samples K, σ, λ, energy coefficient, regularizer β
    t0, step = time.time(), 0

    def plan(s, w, mean):
        """MPPI: K 행동 열 (H step), 학습 모형으로 굴려 점수 = Σ (r̂ + c_E · 역학 에너지)."""
        K, Hh = cfg["K"], cfg["horizon"]
        eps = torch.randn(K, Hh, device=device) * cfg["sigma"]
        U = (mean[None] + eps).clamp(-1, 1)
        x = torch.as_tensor(s, dtype=torch.float32, device=device).repeat(K, 1)
        score, alive = torch.zeros(K, device=device), torch.ones(K, device=device)
        for t in range(Hh):
            d = hyper.dynamics(w, model_in(x, U[:, t])) * ds
            x = torch.stack([(x[:, 0] + d[:, 0]).clamp(-1.2, 0.6), (x[:, 1] + d[:, 1]).clamp(-0.07, 0.07)], -1)
            goal = (x[:, 0] >= 0.45).float()
            energy = 0.5 * x[:, 1] ** 2 + 0.0025 * torch.sin(3 * x[:, 0]) / 3
            score = score + alive * (-0.1 * U[:, t] ** 2 + 100 * goal + cfg["energy_coef"] * energy)
            alive = alive * (1 - goal)
        wts = torch.softmax((score - score.max()) / cfg["lam"], 0)
        new_mean = (wts[:, None] * U).sum(0)
        return new_mean

    # [PC] for each task k = 1 … K in the sequence do
    for k in range(NT):
        set_task(env, k)
        data = []
        task_end = step + per_task if k < NT - 1 else total_steps
        first = True
        while step < task_end:
            # [PC] Episode on task k: random actions first, then MPPI with f_k (score Σ r̂ + c_E · mechanical energy)
            s, _ = env.reset(seed=int(rng.integers(1 << 30)))
            mean = torch.zeros(cfg["horizon"], device=device)
            ret, length = 0.0, 0
            w = hyper.weights(k).detach()
            while True:
                if first:
                    a = float(rng.uniform(-1, 1))
                else:
                    with torch.no_grad():
                        mean = plan(s, w, mean)
                    a = float(mean[0])
                    mean = torch.cat([mean[1:], mean[-1:]])
                s2, r, terminated, truncated, _ = env.step(np.array([a], np.float32))
                data.append((s, a, s2))
                step, ret, length = step + 1, ret + float(r), length + 1
                s = s2
                if terminated or truncated or step >= task_end:
                    break
            first = False
            rec.episode(step, ret, length, is_success(terminated, r))
            # [PC] Fit f_k on task-k data;  loss + β Σ_{j<k} ‖H(e_j) − W*_j‖²  (keeps earlier task models)
            Sx = torch.as_tensor(np.array([d[0] for d in data]), dtype=torch.float32, device=device)
            Ax = torch.as_tensor(np.array([d[1] for d in data]), dtype=torch.float32, device=device)
            S2 = torch.as_tensor(np.array([d[2] for d in data]), dtype=torch.float32, device=device)
            Y = (S2 - Sx) / ds
            for _ in range(cfg["train_steps"]):
                j = torch.as_tensor(rng.integers(0, len(Sx), cfg["batch_size"]), device=device)
                pred = hyper.dynamics(hyper.weights(k), model_in(Sx[j], Ax[j]))
                loss = F.mse_loss(pred, Y[j])
                if stored:
                    loss = loss + cfg["beta"] * sum(((hyper.weights(i) - w_i) ** 2).sum() for i, w_i in stored.items())
                opt.zero_grad()
                loss.backward()
                opt.step()
            print(f"[{name}] task {k} episode {len(rec.returns)} return={ret:.1f} length={length} step={step} model={loss.item():.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        # [PC] W*_k ← H(e_k)
        stored[k] = hyper.weights(k).detach().clone()

    def policy_of(k):
        st = dict(mean=torch.zeros(cfg["horizon"], device=device))
        w = hyper.weights(k).detach()

        def pol(s):
            with torch.no_grad():
                st["mean"] = plan(s, w, st["mean"])
            a = float(st["mean"][0])
            st["mean"] = torch.cat([st["mean"][1:], st["mean"][-1:]])
            return np.array([a], np.float32)
        return pol

    # [PC] After the last task: evaluate on every task (per-task returns, average) to measure forgetting
    scores = [np.mean([run_episode(env, policy_of(k), k) for _ in range(cfg["eval_episodes"])]) for k in range(NT)]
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

