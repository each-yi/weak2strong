"""EnsemW2S 방식 재현 시도 (분류 과제로 단순화).

  - 원 논문(Agrawal et al., EnsemW2S)은 LLM의 토큰 단위 확률을 AdaBoost 방식으로 결합한다.
    여기서는 toy_w2s.py의 A/B 이진분류 데이터에 맞게 "샘플 단위" AdaBoost(SAMME, 2-class)로
    단순화했으므로 토큰 단위 부스팅을 재현했다고 볼 수 없다.

절차
  1. weak_train에서 expert를 순서대로 학습 (각 expert는 toy_w2s.WEAK_VIEWS의 한 view)
  2. 각 expert의 가중 오류율 err_k로 alpha_k = log((1-err_k)/err_k) 계산, 틀린 샘플 가중치 증가
  3. alpha 가중 평균 확률을 strong_train의 soft label로 사용 -> Strong 학습
  4. toy_w2s.py의 단순 평균 앙상블과 test 정확도 비교

실행: python ensemw2s_attempt.py
"""
import json

import numpy as np
import pandas as pd
import torch

import toy_w2s as T


def train_boosted_experts(parts, seed):
    rng = np.random.default_rng(seed + 1)
    x, y = parts["weak_train"]
    y_noisy = T.noisy(y, T.LABEL_NOISE, rng)            # toy_w2s와 같은 약한 감독 라벨
    w = torch.full((len(x),), 1.0 / len(x))
    experts, alphas, log = [], [], []
    for k, view in enumerate(T.WEAK_VIEWS):
        torch.manual_seed(seed + 100 + k)
        m = T.fit(T.ViewLogReg(view), x, y_noisy, epochs=100, seed=seed + k, weights=w * len(x))
        wrong = ((T.predict_proba(m, x) > 0.5).float() != y_noisy).float()
        err = float((w * wrong).sum().clamp(1e-6, 1 - 1e-6))
        alpha = float(np.log((1 - err) / err))
        if alpha <= 0:                                   # 무작위보다 나쁘면 결합에서 제외
            log.append(dict(expert=k + 1, weighted_error=err, alpha=alpha, used=False))
            continue
        w = w * torch.exp(alpha * wrong)
        w = w / w.sum()
        experts.append(m)
        alphas.append(alpha)
        log.append(dict(expert=k + 1, weighted_error=err, alpha=alpha, used=True))
    return experts, alphas, log


def boosted_soft_labels(experts, alphas, x):
    a = torch.tensor(alphas) / sum(alphas)
    return (torch.stack([T.predict_proba(m, x) for m in experts]) * a[:, None]).sum(0)


def run_seed(seed):
    T.seed_all(seed)
    parts = T.make_toy_dataset(seed)
    x_s, _ = parts["strong_train"]
    x_t, y_t = parts["test"]

    experts, alphas, log = train_boosted_experts(parts, seed)
    q_boost = boosted_soft_labels(experts, alphas, x_s)
    q_mean = T.ensemble_soft_labels(T.train_weak_models(parts, seed), x_s)

    torch.manual_seed(seed + 300)
    init = T.StrongMLP()
    epochs = T.WARMUP_EPOCHS + T.MAIN_EPOCHS
    import copy
    res = dict(seed=seed)
    for name, q in [("strong_mean_ensemble", q_mean), ("strong_ensemw2s_boosted", q_boost)]:
        res[name] = T.accuracy(T.fit(copy.deepcopy(init), x_s, q, epochs, seed + 400), x_t, y_t)
    res["boosted_ensemble_itself"] = ((boosted_soft_labels(experts, alphas, x_t) > 0.5).float() == y_t).float().mean().item()
    for row in log:
        row["seed"] = seed
    return res, log


def main():
    T.OUT.mkdir(exist_ok=True)
    results, logs = [], []
    for seed in [42, 43, 44]:
        print(f"seed {seed} ...", flush=True)
        r, l = run_seed(seed)
        results.append(r)
        logs += l
    df, lg = pd.DataFrame(results), pd.DataFrame(logs)
    df.to_csv(T.OUT / "ensemw2s_attempt_accuracy.csv", index=False)
    lg.to_csv(T.OUT / "ensemw2s_attempt_expert_log.csv", index=False)
    print("\n[expert 로그]\n", lg.round(3).to_string(index=False))
    print("\n[정확도 %]\n", (df.set_index("seed") * 100).round(2).to_string())
    print("\n평균:", (df.drop(columns="seed").mean() * 100).round(2).to_dict())
    (T.OUT / "ensemw2s_attempt_summary.json").write_text(
        json.dumps((df.drop(columns="seed").mean() * 100).round(2).to_dict(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
