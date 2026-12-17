"""12월 Toy 실험: 다중 Weak 앙상블 + Gradient Alignment 가중치 기반 W2S.

실험 설정
  - A/B 이진분류 toy 데이터
  - Weak 모델 3개의 A 확률을 평균해 Strong 모델의 soft label로 사용 (예: 0.9, 0.6, 0.3 -> 0.6)
  - 별도 문제 묶음(reference set)에 대한 보조 모델 예측으로 기준 학습 방향(reference gradient) 구성
  - 각 샘플의 학습 방향(sample-wise gradient)과 기준 방향의 cosine 유사도로 가중치 부여
  - 정답(gold)은 Strong 파이프라인에서 최종 평가에만 사용
    (Weak/보조 모델은 표준 W2S 설정대로 각자의 라벨 데이터로 학습)

가중치 변환 함수 기본값
  - w_i = exp(cos_i / TAU), 평균 1로 정규화 (TAU=0.5). 다른 함수는 WEIGHT_MODE로 선택

실행: python toy_w2s.py            (seed 42, 43, 44)
      python toy_w2s.py --quick    (seed 42, 빠른 확인용)
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

OUT = Path(__file__).resolve().parent / "results"

# ----------------------------------------------------------------------------
# 설정 (실행 전에 고정)
# ----------------------------------------------------------------------------
D = 30                     # 입력 차원
N = dict(weak_train=600, aux_train=600, strong_train=4000, reference=1000, test=5000)
WEAK_VIEWS = [range(0, 10), range(10, 20), range(20, 30)]   # weak 모델별로 보는 특징
AUX_VIEW = list(range(5, 25, 2)) + list(range(0, 30, 6))   # 보조 모델이 보는 특징 (weak와 다른 조합)
LABEL_NOISE = 0.10         # weak/보조 모델 학습 라벨의 오류율 (약한 감독자 모사)
HIDDEN = 64
WARMUP_EPOCHS = 20
MAIN_EPOCHS = 60
LR = 1e-2
BATCH = 128
TAU = 0.5
WEIGHT_MODE = "exp"        # 가중치 변환 함수: exp | relu | sigmoid (tune.py에서 탐색)
STRONG_WD = 0.0            # Strong 모델 weight decay


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------------
# 1. A/B 이진분류 Toy Dataset 생성
# ----------------------------------------------------------------------------
def make_toy_dataset(seed):
    """y=1 이면 A, y=0 이면 B. 선형 항 + 약한 비선형 항으로 라벨을 정한다."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=D)
    total = sum(N.values())
    x = rng.normal(size=(total, D)).astype(np.float32)
    score = x @ w / np.sqrt(D) + 0.6 * (x[:, 0] * x[:, 11] + x[:, 12] * x[:, 23] + x[:, 24] * x[:, 5])
    y = (score + 0.3 * rng.normal(size=total) > 0).astype(np.float32)
    parts, start = {}, 0
    for name, n in N.items():
        parts[name] = (torch.tensor(x[start:start + n]), torch.tensor(y[start:start + n]))
        start += n
    return parts


def noisy(y, rate, rng):
    flip = torch.tensor(rng.random(len(y)) < rate)
    return torch.where(flip, 1 - y, y)


# ----------------------------------------------------------------------------
# 모델 / 학습 공통
# ----------------------------------------------------------------------------
class ViewLogReg(nn.Module):
    """특징 일부만 보는 로지스틱 회귀 (weak / 보조 모델)."""

    def __init__(self, view):
        super().__init__()
        self.view = list(view)
        self.lin = nn.Linear(len(self.view), 1)

    def forward(self, x):
        return self.lin(x[:, self.view]).squeeze(-1)


class StrongMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                                 nn.Linear(HIDDEN, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit(model, x, target, epochs, seed, weights=None, wd=0.0):
    """soft/hard target 모두 BCE로 학습. weights가 있으면 샘플 가중 BCE."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=wd)
    w = torch.ones(len(x)) if weights is None else weights
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), BATCH):
            idx = perm[i:i + BATCH]
            loss = (F.binary_cross_entropy_with_logits(model(x[idx]), target[idx], reduction="none") * w[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict_proba(model, x):
    return torch.sigmoid(model(x))


@torch.no_grad()
def accuracy(model, x, y):
    return ((predict_proba(model, x) > 0.5).float() == y).float().mean().item()


# ----------------------------------------------------------------------------
# 2. Weak 모델 3개 학습 및 예측
# ----------------------------------------------------------------------------
def train_weak_models(parts, seed):
    rng = np.random.default_rng(seed + 1)
    x, y = parts["weak_train"]
    models = []
    for k, view in enumerate(WEAK_VIEWS):
        torch.manual_seed(seed + 100 + k)
        models.append(fit(ViewLogReg(view), x, noisy(y, LABEL_NOISE, rng), epochs=100, seed=seed + k))
    return models


# ----------------------------------------------------------------------------
# 3. Ensemble Soft Label 생성
# ----------------------------------------------------------------------------
def ensemble_soft_labels(models, x):
    """Weak 모델별 A 확률의 단순 평균. 예: (0.9 + 0.6 + 0.3) / 3 = 0.6"""
    return torch.stack([predict_proba(m, x) for m in models]).mean(0)


# ----------------------------------------------------------------------------
# 4. 보조 모델 학습 및 예측 (별도 문제 묶음 = reference set)
# ----------------------------------------------------------------------------
def train_aux_and_predict(parts, seed):
    rng = np.random.default_rng(seed + 2)
    x, y = parts["aux_train"]
    torch.manual_seed(seed + 200)
    aux = fit(ViewLogReg(AUX_VIEW), x, noisy(y, LABEL_NOISE, rng), epochs=100, seed=seed + 50)
    x_ref, _ = parts["reference"]          # reference 정답은 사용하지 않음
    return aux, predict_proba(aux, x_ref)


# ----------------------------------------------------------------------------
# 5. Sample-wise Gradient / 6. Reference Gradient 계산
# ----------------------------------------------------------------------------
def sample_wise_gradients(model, x, soft):
    """샘플별 BCE(soft label) gradient를 모든 파라미터에 대해 펼쳐서 반환. shape = (n, P)"""
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss_one(p, xi, qi):
        logit = functional_call(model, p, (xi.unsqueeze(0),))
        return F.binary_cross_entropy_with_logits(logit, qi.unsqueeze(0))

    g = vmap(grad(loss_one), in_dims=(None, 0, 0))(params, x, soft)
    return torch.cat([g[k].reshape(len(x), -1) for k in params], dim=1)


def reference_gradient(model, x_ref, aux_soft):
    """보조 모델 예측을 target으로 한 reference set 평균 gradient = 기준 학습 방향."""
    return sample_wise_gradients(model, x_ref, aux_soft).mean(0)


# ----------------------------------------------------------------------------
# 7. Cosine Similarity 기반 Alignment 계산
# ----------------------------------------------------------------------------
def alignment_scores(sample_grads, ref_grad):
    return F.cosine_similarity(sample_grads, ref_grad.unsqueeze(0), dim=1)


# ----------------------------------------------------------------------------
# 8. Alignment 기반 Sample Weighting
# ----------------------------------------------------------------------------
def alignment_weights(cos, tau=None, mode=None):
    tau = TAU if tau is None else tau
    mode = WEIGHT_MODE if mode is None else mode
    if mode == "exp":
        w = torch.exp(cos / tau)
    elif mode == "relu":          # 기준 방향과 반대(cos<0)인 샘플은 거의 제외
        w = cos.clamp(min=0) + 1e-3
    elif mode == "sigmoid":
        w = torch.sigmoid(cos / tau)
    else:
        raise ValueError(mode)
    return w / w.mean()


# ----------------------------------------------------------------------------
# 10. Confidence vs. Alignment AUROC (오류 탐지)
# ----------------------------------------------------------------------------
def auroc(score, is_error):
    """Mann-Whitney U 기반 AUROC. score가 클수록 오류라고 예측. 동점은 평균 순위."""
    s = pd.Series(np.asarray(score, dtype=float))
    e = np.asarray(is_error, dtype=bool)
    ranks = s.rank(method="average").to_numpy()
    n_pos, n_neg = e.sum(), (~e).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[e].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ----------------------------------------------------------------------------
# 실험 1회 (seed 하나)
# ----------------------------------------------------------------------------
def run_seed(seed, eval_split="test"):
    """eval_split: 'test'(최종 평가) 또는 'val'(튜닝용, N에 'val'이 있을 때)."""
    seed_all(seed)
    parts = make_toy_dataset(seed)
    x_s, y_s = parts["strong_train"]       # y_s는 AUROC 평가에만 사용
    x_t, y_t = parts[eval_split]

    weak = train_weak_models(parts, seed)
    q_single = predict_proba(weak[0], x_s)              # 단일 weak(weak_1) soft label
    q_ens = ensemble_soft_labels(weak, x_s)
    _, aux_ref = train_aux_and_predict(parts, seed)

    torch.manual_seed(seed + 300)
    init = StrongMLP()

    def strong_from(target, epochs, weights=None, start=init):
        return fit(copy.deepcopy(start), x_s, target, epochs, seed + 400, weights, wd=STRONG_WD)

    # 9. 가중치를 적용한 Strong 모델 학습
    # 공통 warm-up(앙상블 soft label) -> 그 시점에서 gradient alignment 계산 -> 이후 학습만 다르게
    warm = strong_from(q_ens, WARMUP_EPOCHS)
    g_s = sample_wise_gradients(warm, x_s, q_ens)
    g_ref = reference_gradient(warm, parts["reference"][0], aux_ref)
    cos = alignment_scores(g_s, g_ref)
    w = alignment_weights(cos)

    models = {
        "strong_single_weak": strong_from(q_single, WARMUP_EPOCHS + MAIN_EPOCHS),
        "strong_ensemble": strong_from(q_ens, MAIN_EPOCHS, start=warm),
        "strong_ensemble_aligned": strong_from(q_ens, MAIN_EPOCHS, weights=w, start=warm),
        "strong_gold_ceiling": strong_from(y_s, WARMUP_EPOCHS + MAIN_EPOCHS),
    }

    rows = [dict(seed=seed, model=f"weak_{k + 1}", accuracy=accuracy(m, x_t, y_t)) for k, m in enumerate(weak)]
    ens_test = ensemble_soft_labels(weak, x_t)
    rows.append(dict(seed=seed, model="weak_ensemble", accuracy=((ens_test > 0.5).float() == y_t).float().mean().item()))
    rows += [dict(seed=seed, model=k, accuracy=accuracy(m, x_t, y_t)) for k, m in models.items()]

    is_error = ((q_ens > 0.5).float() != y_s).numpy()
    det = dict(seed=seed,
               ensemble_label_error_rate=float(is_error.mean()),
               auroc_confidence=auroc(-(q_ens - 0.5).abs().numpy(), is_error),   # 확신 낮을수록 오류
               auroc_alignment=auroc(-cos.numpy(), is_error),                    # 정렬 낮을수록 오류
               weight_mean_error=float(w[torch.tensor(is_error)].mean()),
               weight_mean_correct=float(w[~torch.tensor(is_error)].mean()))
    samples = pd.DataFrame(dict(seed=seed, soft_single=q_single.numpy(), soft_ensemble=q_ens.numpy(),
                                alignment_cos=cos.numpy(), weight=w.numpy(), ensemble_error=is_error,
                                gold=y_s.numpy()))
    return rows, det, samples


# ----------------------------------------------------------------------------
# 11. 최종 정확도 비교 (seed 평균 / 표 / 그림)
# ----------------------------------------------------------------------------
def summarize(acc, det):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["weak_1", "weak_2", "weak_3", "weak_ensemble", "strong_single_weak",
             "strong_ensemble", "strong_ensemble_aligned", "strong_gold_ceiling"]
    table = acc.groupby("model")["accuracy"].agg(["mean", "std"]).reindex(order) * 100
    print("\n[정확도 %] seed 평균 ± 표준편차")
    print(table.round(2).to_string())
    pivot = acc.pivot(index="seed", columns="model", values="accuracy")
    gain = (pivot["strong_ensemble_aligned"] - pivot["strong_ensemble"]) * 100
    print("\n정렬 가중치 - 앙상블 (seed별 %p):", gain.round(2).to_dict(), "평균:", round(gain.mean(), 2))
    print("\n[오류 탐지 AUROC]")
    print(det.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(range(len(order)), table["mean"], yerr=table["std"], color=["#9aa"] * 4 + ["#58a"] * 3 + ["#888"])
    ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(max(0, table["mean"].min() - 10), 100)
    ax.set_title("Toy W2S: single weak vs ensemble vs alignment-weighted")
    fig.tight_layout()
    fig.savefig(OUT / "accuracy.png", dpi=150)

    fig, ax = plt.subplots(figsize=(4, 4))
    m = det[["auroc_confidence", "auroc_alignment"]]
    ax.bar(["confidence", "alignment"], m.mean(), yerr=m.std(), color=["#a85", "#58a"])
    ax.axhline(0.5, ls="--", c="gray")
    ax.set_ylim(0.4, 1)
    ax.set_ylabel("AUROC (ensemble label error)")
    fig.tight_layout()
    fig.savefig(OUT / "auroc.png", dpi=150)
    return table, gain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = [42] if args.quick else [42, 43, 44]
    OUT.mkdir(exist_ok=True)

    acc_rows, det_rows, sample_frames = [], [], []
    for seed in seeds:
        print(f"seed {seed} ...", flush=True)
        rows, det, samples = run_seed(seed)
        acc_rows += rows
        det_rows.append(det)
        sample_frames.append(samples)

    acc, det = pd.DataFrame(acc_rows), pd.DataFrame(det_rows)
    acc.to_csv(OUT / "accuracy.csv", index=False)
    det.to_csv(OUT / "error_detection_auroc.csv", index=False)
    pd.concat(sample_frames).to_csv(OUT / "samples.csv", index=False)
    table, gain = summarize(acc, det)
    config = dict(D=D, N=N, WEAK_VIEWS=[list(v) for v in WEAK_VIEWS], AUX_VIEW=AUX_VIEW, LABEL_NOISE=LABEL_NOISE,
                  HIDDEN=HIDDEN, WARMUP_EPOCHS=WARMUP_EPOCHS, MAIN_EPOCHS=MAIN_EPOCHS, LR=LR, BATCH=BATCH,
                  TAU=TAU, seeds=seeds, torch=torch.__version__)
    (OUT / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(dict(
        accuracy_mean_pct=table["mean"].round(2).to_dict(),
        aligned_minus_ensemble_pp=round(float(gain.mean()), 2),
        auroc_confidence_mean=round(float(det["auroc_confidence"].mean()), 3),
        auroc_alignment_mean=round(float(det["auroc_alignment"].mean()), 3)), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
