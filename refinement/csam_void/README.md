# CSAM Void Segmentation Refinement

> Anomaly Detection은 **어디에 결함이 있는지**, Refinement는 **어떤 픽셀이 실제 결함인지** 판단한다.

기존 AD 모델은 고정하고 원본 CSAM 이미지와 anomaly map을 이용해 void의 위치·형태·면적을 원본 해상도에서 정밀하게 추출한다. 특히 1–4px 수준의 미세 void 보존, 정상 밝은 구조/FPN 과검출 억제, 장비·Lot 변화 대응을 연구한다.

**Codex 구현 기준:** [PIPELINE_SPEC.md](PIPELINE_SPEC.md) — 데이터 로딩, 알고리즘 세부 조건, 통합 CLI, 평가 및 테스트 명세. 이 README는 방법론을 이해하기 위한 연구 가이드다.

## 1. 무엇을 입력으로 사용하는가?

- **I (Original image):** 원본 grayscale pixel intensity.
- **A (Anomaly map):** AD 모델의 연속 score. 현재 컬러 heatmap은 LUT 검증 후 복원한 proxy를 사용하며 raw score와 구분한다.
- **R (ROI):** AD pred mask 또는 명시적으로 보정한 proxy mask에서 얻은 탐색 영역.
- **M (Output):** 원본 해상도의 void binary mask 및 가능한 경우 연속 score/probability map.

```mermaid
flowchart LR
    I["Original image I"] --> F["Intensity / local features"]
    A["Anomaly map A"] --> R["ROI / soft prior"]
    F --> M["Refinement"]
    R --> M
    M --> Y["Pixel-level void mask"]
```

Anomaly map은 feature stride, receptive field, interpolation 등의 영향으로 실제 void보다 넓게 퍼질 수 있다. 원본에는 밝기와 경계 정보가 남아 있으므로 이를 활용해 정밀한 mask를 복원한다.

### 입력을 사용하는 세 가지 방식

| 접근 | 실험 | 핵심 차이 |
|---|---|---|
| Hard ROI | S1–S5 | AD는 탐색 영역만 지정, 실제 계산은 원본 |
| Map 보정 | S6 | 원본을 guide로 anomaly score 자체를 filtering |
| 정보 결합 | S7–S10, S12–S14 | 원본 특징과 AD score를 함께 사용 |

S0는 AD 단독 기준, S11은 원본 단독 대조군, S15는 AD로 SAM prompt를 생성하는 별도 접근이다.

## 2. 전체 연구 로드맵

| 카테고리 | 실험 | 연구 질문 |
|---|---|---|
| Baseline | S0–S2 | 기존 AD 위치 정보만으로 충분한가? |
| Image Processing | S3–S5 | 밝기·형태 특징이 void를 잘 강조하는가? |
| Spatial Refinement | S6–S8 | 픽셀 간 관계가 경계를 개선하는가? |
| Feature Fusion / ML | S9–S10 | 여러 특징의 결합이 과검출을 줄이는가? |
| Deep Learning | S11–S13 | 원본과 AD의 관계를 학습할 수 있는가? |
| Advanced Learning | S14–S15 | 합성 데이터나 pretrained model이 유용한가? |

S0–S9는 **training-free**(refinement 모델 학습 없음, validation 탐색 가능), S10–S13은 supervised learning, S14는 synthetic supervision, S15는 pretrained inference이다.

## 3. Baseline — S0~S2

### S0. AD Pred Mask

**계산 입력:** A 또는 기존 AD pred mask · **AD 역할:** 직접 이진화

기존 AD mask를 수정하지 않고 평가한다. 정확한 AD pixel threshold가 없으면 validation에서 선택한 heatmap proxy threshold를 사용하는 S0-proxy와 구분한다.

### S1. ROI + Hysteresis

**카테고리:** Image Processing · **계산 입력:** I · **AD 역할:** hard ROI

ROI 내부에서 원본 밝기가 high threshold 이상인 픽셀을 seed로 지정하고, seed와 연결된 low threshold 이상 픽셀만 유지한다.

```text
ROI 안의 원본 픽셀 밝기:   90  145  241  158  90
High = 190, Low = 130
Seed:                       .    .    X    .   .
최종 mask:                  .    X    X    X   .
```

단일 픽셀도 seed가 될 수 있지만 절대 밝기 변화 및 ROI 바깥 결함에는 취약하다. 기존 팀 baseline의 상세 설정 확인 전에는 재현 결과를 S1-proxy로 기록한다.

### S2. Expanded ROI + Hysteresis

**카테고리:** Image Processing · **계산 입력:** I · **AD 역할:** 확장 ROI

S1의 ROI를 dilation(radius 0/1/2/4px)한 뒤 동일 hysteresis를 적용한다. ROI가 GT를 얼마나 포함하는지(coverage)와 ROI 면적 증가에 따른 과검출을 함께 비교한다.

## 4. Image Processing — S3~S5

모두 **원본 이미지에 영상처리 연산을 적용**하고 AD는 ROI 지정에만 사용한다. 모델 학습은 필요 없다.

### S3. Local Contrast + Adaptive Hysteresis

절대 밝기 대신 주변 대비 밝기를 계산한다.

$$Z(p)=\frac{I(p)-\operatorname{median}_{N(p)}I}{1.4826\,MAD(p)+\epsilon}$$

예를 들어 배경/void 밝기가 70/150인 이미지와 130/210인 이미지의 밝기 차이는 모두 80이다. Local median/MAD를 이용하면 배경 밝기와 noise 차이를 고려할 수 있다. Z에 hysteresis를 적용하고 window 3/5/7/11px 등을 비교한다. 큰 void 내부가 배경으로 추정되거나 MAD가 0에 가까운 경우를 주의한다.

### S4. Multi-scale White Top-hat

Morphological opening으로 작은 밝은 구조가 제거된 배경을 만들고 원본에서 뺀다.

$$T_r=I-\operatorname{Opening}(I,B_r)$$

Disk radius 1/2/3/5px 등의 response를 고정 보정 후 결합하고 ROI 안에서 hysteresis를 수행한다. 작은 밝은 구조를 강조하기 좋지만 정상 밝은 구조도 함께 강조될 수 있다.

### S5. LoG/DoG + Seeded Region Growing

여러 Gaussian scale의 2차 미분 response로 밝은 blob의 중심을 찾는다.

$$L_\sigma=-\sigma^2\nabla^2(G_\sigma*I)$$

LoG/DoG local maximum을 seed로 사용하고 원본 local contrast로 영역을 확장한다. Blob response 자체가 정확한 경계는 아니다. 작은 여러 void 및 큰 불규칙 void의 성능을 구분해 평가한다.

### S1 · S3 · S4 · S5의 차이

| 실험 | 실제 void 판단 기준 |
|---|---|
| S1 | 절대적으로 밝은가? |
| S3 | 주변 배경보다 밝은가? |
| S4 | 특정 크기의 밝은 구조인가? |
| S5 | 밝은 blob의 중심과 연결되는가? |

## 5. Spatial Refinement — S6~S8

원본 영상의 구조나 픽셀 간 관계를 이용한다. 모두 training-free이다.

### S6. Guided Filter + Threshold

**계산 입력:** A (filter 대상), I (guide)

원본의 local linear structure를 참고해 anomaly map을 보정하고 thresholding한다.

$$A'=\operatorname{GuidedFilter}(I,A)$$

Radius와 regularization을 탐색한다. 원본 경계에 맞춰 score가 개선될 수 있지만 작은 void response가 약해지거나 FPN 구조가 전달될 수도 있다.

### S7. Seeded Random Walker

**계산 입력:** A와 원본 contrast (seed), I (graph edge weight)

높은 anomaly score와 contrast로 foreground seed, 낮은 evidence로 background seed를 정한다. 미확정 픽셀이 foreground seed에 먼저 도달할 확률을 graph Laplacian으로 계산한다. 밝기가 유사한 인접 픽셀의 연결 가중치가 높다.

Seed가 잘못되면 정상 구조가 foreground로 확정될 수 있다. Seed 선정 기준과 beta를 비교한다.

### S8. Graph Cut

**계산 입력:** A + 원본 feature (unary), I의 인접 밝기 차이 (pairwise)

픽셀 자체의 void evidence와 인접 픽셀 사이의 label 불일치 비용을 함께 최소화한다.

$$E(y)=\sum_p D_p(y_p)+\lambda\sum_{(p,q)}w_{pq}\mathbf{1}[y_p\ne y_q]$$

큰 lambda는 매끄러운 mask를 선호하므로 1px void를 삭제할 위험이 있다. lambda=0인 대조군을 반드시 포함한다.

| 실험 | 핵심 원리 | 주요 위험 |
|---|---|---|
| S6 | 원본 구조를 score에 반영 | 작은 response 소실 |
| S7 | Seed 도달 확률 | 잘못된 seed |
| S8 | 전체 energy 최소화 | 과도한 평활화 |

## 6. Feature Fusion / ML — S9~S10

### S9. Soft Prior Feature Fusion

**학습 방식:** Training-free · **계산 입력:** A + 원본 local features

AD map을 hard ROI가 아닌 판단 근거 중 하나로 사용한다.

$$S=w_A\widetilde A+w_Z\widetilde Z+w_T\widetilde T+w_L\widetilde L$$

Z/T/L은 각각 원본에서 계산한 local contrast/top-hat/LoG이다. Feature scale을 고정 보정하고 가중치와 threshold를 validation에서 탐색한다.

AD score가 낮더라도 원본 evidence가 강한 void를 복원할 가능성이 있지만 과검출도 증가할 수 있다. A-only / image-only / fusion 및 hard ROI / soft prior를 비교한다.

### S10. Pixel-wise LightGBM

**카테고리:** ML · **학습 방식:** Supervised · **계산 입력:** I, A, Z, T, L 및 local statistics

각 픽셀을 하나의 feature vector로 변환하고 GT pixel label을 학습한다. S9의 선형 가중치와 달리 feature 간 비선형 관계를 decision tree로 학습한다.

| I | A | Z | T | L | GT |
|---:|---:|---:|---:|---:|---:|
| .94 | .85 | .92 | .89 | .90 | 1 |
| .82 | .20 | .95 | .92 | .88 | 1 |
| .45 | .89 | .10 | .05 | .03 | 0 |

위 값은 입력 형태를 설명하는 가상 예시다. 미세 void의 class imbalance를 고려해 positive 보존, normal sampling, hard negatives 및 class weight를 적용한다. 픽셀 수가 많아도 독립적인 lot 수가 적으면 일반화가 어렵다.

## 7. Deep Learning — S11~S13

세 실험은 **동일 CNN 구조에서 입력 channel만 변경**하는 supervised ablation이다.

| 실험 | 입력 channel | 검증 목적 |
|---|---|---|
| S11 — Image-only CNN | I (1) | AD 없는 대조군 |
| S12 — AD-guided CNN | I + A (2) | AD 정보의 추가 가치 |
| S13 — Feature CNN | I + A + Z + T + L (기본 5) | Handcrafted feature의 추가 가치 |

```mermaid
flowchart LR
    I["I"] --> C["Stride-1 CNN"]
    A["A / S12+"] --> C
    F["Z, T, L / S13"] --> C
    C --> P["H x W x 1 logits"]
    P --> M["Void mask"]
```

**공통 구조:** 3×3 stride-1 convolution, residual blocks, dilation 1/2/4, hidden channels 16/32/64 후보, pooling 없음. 원본 해상도를 유지해 1px 결함을 보존하려는 설계이다. Weighted BCE + Dice loss를 초기값으로 사용한다.

- **S11:** 원본만으로 학습. AD가 실제로 필요한지 확인하는 필수 대조군.
- **S12:** 원본과 AD를 concatenate. 넓게 퍼진 AD 영역의 경계를 줄이거나 잘못된 prior를 보완할 가능성을 검증.
- **S13:** 원본에서 계산한 Z/T/L을 추가. GT가 적을 때 사전 영상 특징이 학습에 도움이 되는지 검증.

S12 > S11이면 AD map의 기여, S13 > S12이면 추가 feature의 기여를 지지한다. 동일 split, 학습 budget, seed와 반복 검증이 필요하며 단일 실험으로 인과관계를 확정하지 않는다.

## 8. Advanced Learning — S14~S15

### S14. Synthetic Pretraining + Real Fine-tuning

**카테고리:** DL · **학습 방식:** Synthetic + real supervision · **계산 입력:** 합성/실제 I + A (S12 또는 S13)

```mermaid
flowchart TD
    N["Normal train image"] --> S["Synthetic void + GT mask"]
    S --> A["Frozen AD inference"]
    S --> R["Refinement pretraining"]
    A --> R
    R --> F["Real GT fine-tuning"]
```

정상 train 이미지에 밝은 미세/큰 결함을 합성하고 실제 frozen AD 모델로 anomaly map을 생성한 뒤 refinement를 학습한다. Real-only / synthetic-only / synthetic+real 비교가 목표다.

현재 저장된 heatmap만으로는 새로운 합성 이미지의 AD 결과를 얻을 수 없다. 실제 AD provider 또는 동일 조건에서 export한 합성 triplet이 필요하며, GT를 blur한 map을 실제 AD 결과로 취급하지 않는다.

### S15. SAM Prompt Refinement

**카테고리:** DL / Foundation Model · **학습 방식:** Pretrained inference · **계산 입력:** I (SAM 이미지), A/ROI (prompt)

AD ROI에서 bounding box와 positive/negative point, 필요 시 mask prompt를 생성하고 원본을 SAM에 입력한다. GT 없이 사전 고정된 기준으로 후보 mask를 선택한다.

작은 원본을 확대해도 새로운 pixel 정보는 생기지 않으며 일반 이미지에서 학습한 SAM이 1px void를 잘 분할한다는 보장은 없다. 큰 void의 비교 후보로 포함하되 후순위로 둔다. 별도 checkpoint가 필요하다.

## 9. 입력 Ablation — 원본 vs Anomaly Map

기본 S3–S5는 원본 I에서 feature를 계산하지만 같은 연산을 A에 적용하는 선택 실험도 가능하다.

| 방법 | Original 기반 | AD map 기반 |
|---|---|---|
| Local contrast | S3-I | S3-A |
| White top-hat | S4-I | S4-A |
| LoG/DoG + growing | S5-I | S5-A |
| Guided filter (guide만 변경) | S6-I | S6-A |

S5-A는 seed와 region-growing evidence 모두 A 기반이며 mixed variant는 별도 기록한다. S6은 두 variant 모두 A를 filtering하고 guide만 변경한다. 동일 ROI, split, 평가 집합 및 validation 탐색 budget에서 비교한다. 기존 필수 S0–S15의 범위를 변경하지 않는 후속 선택 실험이다.

## 10. 실험 우선순위 및 평가

**실행 순서:** S0–S2 → S3–S5/S9 → S6–S8 → S10–S13 → S14–S15. GT 확보 상황에 따라 조정한다.

우선 검증할 후보는 S3/S4(원본 기반 training-free), S9(soft prior), S12/S13(학습형 refinement)이다. 실제 성능 우위가 확인된 것은 아니며, 복잡한 모델보다 동일 FP 수준에서 미세 void를 얼마나 유지하는지가 중요하다.

| 평가 대상 | 핵심 지표 |
|---|---|
| ROI | GT coverage, ROI area ratio |
| Void | Component recall, FP components/image |
| Pixel | Precision/recall, Dice, IoU, AP |
| Geometry | 면적 오차, 중심점 거리 |
| Runtime | Inference latency |

동일 AD map·GT·split에서 비교하고 rootlot 단위로 분리한다. 설비 metadata가 있으면 equipment holdout을 별도 수행한다. Threshold 및 hyperparameter는 validation에서만 선택하고 test에 고정한다. 단일 pixel을 별도 평가하고 일대일 component matching의 exact overlap과 위치 허용 오차를 구분한다. AUROC/AUPRO는 보조 지표로 사용한다.

`review/gt.csv`가 chip-level GT 기준이다. Mask 없는 abnormal도 image recall에 포함하지만 pixel/void 평가와 segmentation loss에서는 제외한다. 작은 결함을 삭제하는 일괄 morphology/minimum-area filtering을 기본 적용하지 않는다.

Dataset은 config 또는 CLI에서 지정하고 원본·heatmap·GT CSV·mask를 자동 매칭한다. 현재 color heatmap의 LUT/normalization/threshold는 미확인 상태이므로 exact AD baseline과 proxy 결과를 구분한다. 자세한 입력 규격과 실행·검증 조건은 [PIPELINE_SPEC.md](PIPELINE_SPEC.md)를 참조한다.

## 11. 참고 연구 및 다음 작업

- [PNI (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/html/Bae_PNI__Industrial_Anomaly_Detection_using_Position_and_Neighborhood_Information_ICCV_2023_paper.html): Section 3.3 pixelwise refinement network 및 ablation.
- [DeSTSeg (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_DeSTSeg_Segmentation_Guided_Denoising_Student-Teacher_for_Anomaly_Detection_CVPR_2023_paper.html): anomaly feature 기반 segmentation.
- [DRAEM (ICCV 2021)](https://openaccess.thecvf.com/content/ICCV2021/html/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.html): 합성 결함 및 discriminative segmentation.

### Next steps

- [ ] AD map의 해상도, 좌표 정렬, score 범위, smoothing 및 pred mask 생성 방식 확인
- [ ] 기존 ROI + Hysteresis 구현 확인 및 재현
- [ ] GT 확보 여부, 크기 분포 및 데이터 분할 확인
- [ ] 공통 I/O와 평가 코드 구현, S0–S2 실행 및 ROI coverage 분석
- [ ] PNI refinement 분석 후 S3–S5/S9 및 학습형 refinement 설계

상태: 연구 계획 수립. 코드 구현 및 실데이터 검증은 아직 수행하지 않았다. 실제 데이터·장비 식별자·사내 정보는 공개 저장소에 포함하지 않는다.
