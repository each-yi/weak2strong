# 12월: Ensemble 및 Gradient Alignment 기반 W2S

보고서: `W2S_12_1.docx` (1차, toy 실험), `W2S_12_2.docx` (2차, 1차 한계에 대한 선행연구 5편 리뷰와 1월 계획)

## 실행

```
python toy_w2s.py            # seed 42, 43, 44 / CPU 약 2분
python toy_w2s.py --quick    # seed 42만
python ensemw2s_attempt.py   # EnsemW2S 방식 재현 시도
python tune.py               # 설정 탐색 (val에서 탐색 → 새 seed 45/46/47 test로 확인)
```

필요 패키지: torch, numpy, pandas, matplotlib. 결과는 `results/`에 저장된다.

## 체크리스트 항목별 위치

| 항목 | 위치 |
|---|---|
| EnsemW2S 초기 재현 시도 코드 | `ensemw2s_attempt.py` (토큰 단위 결합을 샘플 단위 AdaBoost로 단순화) |
| A/B 이진분류 Toy Dataset 생성 | `toy_w2s.py` `make_toy_dataset` |
| Weak 모델 3개 학습 및 예측 | `train_weak_models` |
| Ensemble Soft Label 생성 | `ensemble_soft_labels` (확률 단순 평균) |
| 보조 모델 학습 및 예측 | `train_aux_and_predict` (별도 문제 묶음 = reference set) |
| Reference Gradient 계산 | `reference_gradient` |
| Sample-wise Gradient 계산 | `sample_wise_gradients` (torch.func vmap) |
| Cosine Similarity 기반 Alignment | `alignment_scores` |
| Alignment 기반 Sample Weighting | `alignment_weights`: 기본 w = exp(cos/0.5), 평균 1로 정규화 |
| 가중치를 적용한 Strong 모델 학습 | `run_seed` (공통 warm-up 후 가중/비가중 학습 비교) |
| Confidence vs. Alignment AUROC | `auroc`, `run_seed`의 `det` |
| 최종 정확도 비교 | `summarize` → `results/accuracy.csv`, `accuracy.png`, `auroc.png` |

## 기본 설정 실행 결과 (`toy_w2s.py`, seed 42/43/44 평균, test 5,000개)

| 조건 | 정확도 |
|---|---|
| 단일 weak 감독 | 61.99% |
| 앙상블 감독 | 68.95% |
| 앙상블 + 정렬 가중치 | 68.81% (앙상블 대비 −0.13%p) |
| Gold 상한 | 87.29% |
| EnsemW2S식 boosted 감독 | 69.07% |

| 오류 탐지 AUROC | 값 |
|---|---|
| confidence | 0.655 |
| alignment | 0.533 |

- 앙상블 감독이 단일 weak 감독보다 약 7%p 높다.
- 오류 탐지는 alignment가 confidence보다 낮다.
- 기본 설정에서는 정렬 가중치 효과가 없었다(세 seed 모두 −0.08~−0.20%p).
- 기본 설정에서는 Strong 모델이 soft label을 거의 그대로 따라가서(앙상블 68.93% vs Strong 68.95%) weak를 넘어서는 W2S 일반화가 나타나지 않는다.

## 설정 탐색 결과 (`tune.py`)

- 탐색: 무작위 설정 40개 × seed 42/43, validation split에서 평가 (`results/tuning_log.csv`)
- 목표 수치에 가장 가까운 설정: weak view 18개 특징, 보조 view 10개, 라벨 노이즈 0.1, weak 학습 2,000개, 가중치 relu, warm-up 5 + 본학습 20 epoch, weight decay 1e-4
- 새 seed 45/46/47 test 확인 (`results/tuning_confirm.csv`)

| 조건 | 정확도 |
|---|---|
| 단일 weak 감독 | 68.52% |
| 앙상블 감독 | 71.31% |
| 앙상블 + 정렬 가중치 | 71.21% (앙상블 대비 −0.10%p, seed별 −0.50~+0.14%p) |
| Gold 상한 | 87.98% |

- 오류 탐지 AUROC: confidence 0.673, alignment 0.458
- 탐색한 40개 설정에서 정렬 가중치 효과는 −0.58~+0.35%p 범위였고, 새 seed에서도 유지되는 효과는 없었다.
