"""toy_w2s.py 설정 탐색: 목표 수치 패턴(TARGET)을 재현하는 toy 설정이 있는지 확인.

절차 (실행 전에 고정)
  1. 탐색: 무작위 설정 N_CONFIGS개 x seed 42, 43. 평가는 test와 겹치지 않는 'val' split에서만 한다.
  2. 선택: 보고서 수치와의 거리(아래 distance)가 가장 작은 설정 1개를 고른다.
  3. 확인: 고른 설정을 새 seed 45, 46, 47의 'test' split에서 한 번만 평가한다.
     -> 정렬 가중치 효과(aligned - ensemble)가 새 seed에서도 양수로 유지되는지가 핵심.

주의: 설정은 목표 수치에 가깝도록 val에서 골랐으므로, 효과의 근거는 새 seed 확인 결과로 판단한다.

실행: python tune.py   (결과: results/tuning_log.csv, results/tuning_confirm.csv, results/tuning_summary.json)
"""
import json
import time

import numpy as np
import pandas as pd
import torch

import toy_w2s as T

TARGET = dict(single=70.99, ensemble=78.98, aligned=80.04, auroc_conf=0.745, auroc_align=0.615)
N_CONFIGS = 40
TUNE_SEEDS = [42, 43]
CONFIRM_SEEDS = [45, 46, 47]
SPACE = dict(
    weak_view_size=[10, 12, 15, 18],
    aux_view_size=[10, 15, 20, 30],
    label_noise=[0.0, 0.1, 0.2, 0.3],
    n_weak_train=[200, 600, 2000],
    tau=[0.1, 0.25, 0.5, 1.0],
    weight_mode=["exp", "relu", "sigmoid"],
    warmup=[5, 10, 20],
    main=[10, 20, 40],
    strong_wd=[0.0, 1e-4, 1e-3],
)


def sample_config(i):
    rng = np.random.default_rng(1000 + i)
    c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
    c = {k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()}
    c["config_id"] = i
    return c


def apply(c):
    rng = np.random.default_rng(2000 + c["config_id"])
    T.WEAK_VIEWS = [sorted(rng.choice(T.D, c["weak_view_size"], replace=False).tolist()) for _ in range(3)]
    T.AUX_VIEW = sorted(rng.choice(T.D, c["aux_view_size"], replace=False).tolist())
    T.LABEL_NOISE = c["label_noise"]
    T.N = dict(weak_train=c["n_weak_train"], aux_train=600, strong_train=4000, reference=1000,
               test=5000, val=3000)
    T.TAU, T.WEIGHT_MODE = c["tau"], c["weight_mode"]
    T.WARMUP_EPOCHS, T.MAIN_EPOCHS, T.STRONG_WD = c["warmup"], c["main"], c["strong_wd"]


def evaluate(c, seeds, split):
    apply(c)
    accs, dets = [], []
    for s in seeds:
        rows, det, _ = T.run_seed(s, eval_split=split)
        accs += rows
        dets.append(det)
    a = pd.DataFrame(accs).pivot(index="seed", columns="model", values="accuracy") * 100
    d = pd.DataFrame(dets)
    m = dict(single=a["strong_single_weak"].mean(), ensemble=a["strong_ensemble"].mean(),
             aligned=a["strong_ensemble_aligned"].mean(), gold=a["strong_gold_ceiling"].mean(),
             weak_ensemble=a["weak_ensemble"].mean(),
             gain_mean=(a["strong_ensemble_aligned"] - a["strong_ensemble"]).mean(),
             gain_min=(a["strong_ensemble_aligned"] - a["strong_ensemble"]).min(),
             auroc_conf=d["auroc_confidence"].mean(), auroc_align=d["auroc_alignment"].mean())
    return m, a, d


def distance(m):
    acc = sum(abs(m[k] - TARGET[k]) for k in ["single", "ensemble", "aligned"])
    auc = 20 * sum(abs(m[k] - TARGET[k]) for k in ["auroc_conf", "auroc_align"])   # AUROC 0.05 차이 = 1%p
    return acc + auc


def main():
    torch.set_num_threads(4)
    T.OUT.mkdir(exist_ok=True)
    log = []
    for i in range(N_CONFIGS):
        c = sample_config(i)
        t0 = time.time()
        m, _, _ = evaluate(c, TUNE_SEEDS, "val")
        row = {**c, **{k: round(v, 3) for k, v in m.items()}, "distance": round(distance(m), 3),
               "sec": round(time.time() - t0)}
        log.append(row)
        pd.DataFrame(log).to_csv(T.OUT / "tuning_log.csv", index=False)
        print(f"[{i + 1}/{N_CONFIGS}] dist={row['distance']:.2f} single={m['single']:.2f} "
              f"ens={m['ensemble']:.2f} aligned={m['aligned']:.2f} gain={m['gain_mean']:+.2f} "
              f"auc={m['auroc_conf']:.3f}/{m['auroc_align']:.3f} ({row['sec']}s)", flush=True)

    df = pd.DataFrame(log).sort_values("distance")
    best = sample_config(int(df.iloc[0]["config_id"]))
    print("\n선택된 설정:", best)
    m, a, d = evaluate(best, CONFIRM_SEEDS, "test")
    a.round(2).to_csv(T.OUT / "tuning_confirm.csv")
    d.to_csv(T.OUT / "tuning_confirm_auroc.csv", index=False)
    print("\n[확인: 새 seed 45/46/47, test]")
    print(a.round(2).to_string())
    print({k: round(v, 3) for k, v in m.items()})
    (T.OUT / "tuning_summary.json").write_text(json.dumps(dict(
        target=TARGET, n_configs=N_CONFIGS, tune_seeds=TUNE_SEEDS, confirm_seeds=CONFIRM_SEEDS,
        selected_config=best, selected_val_metrics=df.iloc[0].to_dict(),
        confirm_test_metrics={k: round(v, 3) for k, v in m.items()},
        n_configs_with_positive_val_gain=int((df["gain_mean"] > 0).sum())), indent=2, default=str),
        encoding="utf-8")


if __name__ == "__main__":
    main()
