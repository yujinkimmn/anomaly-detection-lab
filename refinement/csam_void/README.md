# CSAM Void Segmentation Refinement

**구현 시작점 (Codex):** [PIPELINE_SPEC.md](PIPELINE_SPEC.md) — S0–S15 통합 실행, 데이터/AD adapter, 알고리즘별 구현 계약, 평가·리포트, 테스트 및 완료 기준. 이 README는 연구 요약이며 구현은 상세 명세를 따른다.

## 1. 연구 목표

기존 Anomaly Detection(AD) 모델을 변경하지 않고, 원본 grayscale 이미지와 AD anomaly map을 결합하여 void의 위치·형태·면적을 픽셀 단위로 정밀하게 추출하는 독립적인 refinement module을 개발한다.

- Input: 원본 이미지, 연속형 anomaly map, optional AD pred mask
- Output: 원본 해상도의 void probability/score map 및 binary mask
- 핵심 과제: 미세 void 보존, 정상 밝은 구조/FPN 과검출 억제, 장비·Lot 변화 대응
- AD 모델은 고정하고 refinement 방법만 비교한다. AD 교체 시 일반화 성능은 별도 평가한다.

## 2. 연구 계획

| ID | 방법 | 카테고리 | 학습 방식 | 실제 계산 입력 | AD map의 역할 | 검증 목적 |
|---|---|---|---|---|---|---|
| S0 | AD pred mask | Baseline | Training-free | A 또는 기존 pred mask | 직접 이진화 / 기존 mask 사용 | AD 단독 기준 |
| S1 | ROI + Hysteresis | Baseline / Image Processing | Training-free | I의 pixel intensity | Hard ROI 지정만 | 기존 baseline 재현 |
| S2 | Expanded ROI + Hysteresis | Baseline / Image Processing | Training-free | I의 pixel intensity | 확장 ROI 지정만 | ROI 경계 밖 결함 복원 |
| S3 | Local Contrast + Adaptive Hysteresis | Image Processing | Training-free | I의 local median/MAD contrast Z | Hard/expanded ROI 지정만 | 배경 밝기 변화 대응 |
| S4 | Multi-scale White Top-hat | Image Processing | Training-free | I의 multi-scale morphology response T | Hard ROI 지정만 | 작은 밝은 void 강조 |
| S5 | LoG/DoG + Seeded Region Growing | Image Processing | Training-free | I의 blob response L 및 local contrast | Hard ROI 지정만 | 작은 blob 검출 및 영역 확장 |
| S6 | Guided Filter + Threshold | Spatial Refinement / Filtering | Training-free | A (filter 대상), I (guide) | Score map 자체를 보정 | 원본 구조 기반 map 보정 |
| S7 | Seeded Random Walker | Spatial Refinement / Graph | Training-free | A와 I의 contrast로 seed 생성, I로 edge weight 계산 | Foreground/background seed; ROI 선택 | Seed 기반 정밀 분할 |
| S8 | Graph Cut | Spatial Refinement / Graph Optimization | Training-free | A + I 기반 unary evidence, I의 인접 pixel 차이 | Unary evidence; seed/ROI 선택 | 픽셀 evidence 및 공간 관계 결합 |
| S9 | Soft Prior Feature Fusion | Feature Fusion | Training-free | A + Z(I) + T(I) + L(I) | 연속 score를 soft prior로 가중합 | Hard ROI의 recall 상한 완화 |
| S10 | Pixel-wise LightGBM | ML / Feature Fusion | Supervised ML | I, A, Z, T, L 및 local statistics | Pixel-wise classifier feature | 소량 GT 기반 비선형 feature fusion |
| S11 | Image-only CNN | DL / Control | Supervised DL | I | 사용하지 않음 | Anomaly map 기여도 대조군 |
| S12 | Image + Anomaly Map CNN | DL | Supervised DL | I + A (2 channels) | CNN 입력 channel | 학습형 refinement |
| S13 | S12 + Local Features | DL / Feature Fusion | Supervised DL | I + A + Z + T + L (기본 5 channels) | CNN 입력 channel | Handcrafted feature 기여도 검증 |
| S14 | Synthetic Pretraining + Real Fine-tuning | DL / Synthetic Supervision | Synthetic + real supervised DL | 합성/실제 I + A (S12 또는 S13 feature) | Frozen AD로 합성 map 생성 및 CNN 입력 | 실제 GT 부족 대응 |
| S15 | SAM Prompt Refinement | DL / Foundation Model | Pretrained inference | I (SAM 이미지 입력), A/ROI (prompt 생성) | Box/point/mask prompt 생성 | Foundation model 비교 (후순위) |

**표기:** I = 원본 grayscale pixel intensity, A = 연속 anomaly score(현재 color heatmap에서는 검증된 LUT proxy), Z = local contrast, T = white top-hat, L = LoG/DoG response. Training-free는 refinement 모델을 학습하지 않는다는 의미이며 validation threshold/parameter 탐색은 포함될 수 있다.

**입력의 역할 구분:** S1–S5는 원본 영상에서 실제 segmentation evidence를 계산하고 AD는 ROI만 지정한다. S6는 A 자체를 원본 I로 보정한다. S7–S10 및 S12–S14는 두 정보를 직접 결합하며 S11은 원본 단독 대조군, S15는 AD 결과를 prompt로 사용한다. S0는 기존 AD 결과만 사용한다. 현재 heatmap에서 복원한 A는 raw AD score와 구분하고 exact baseline과 proxy baseline을 분리한다.

**추가 입력 ablation (후속 연구, 기본 S0–S15와 별도):** S3–S5에서 I 대신 A에 동일한 local contrast/top-hat/LoG 연산을 적용하는 variant(S3-A/S4-A/S5-A)를 비교한다. 기존 I 기반 방법은 각각 S3-I/S4-I/S5-I로 구분한다. S5-A는 seed와 region-growing evidence 모두 A 기반으로 설정하고 mixed variant는 별도 기록한다. S6-A는 A 자체를 guide로 사용하고 S6-I는 원본 I를 guide로 사용하는 기본 방법이다. 같은 ROI/split 및 동등한 validation 탐색 조건에서 입력의 기여도를 검증한다. 이 ablation은 신규 제안이며 기존 16개 필수 실험 ID를 변경하지 않는다.

**실행 우선순위:** S0–S2 → S3–S5/S9 → S6–S8 → S10–S13 → S14–S15. GT 확보 상황에 따라 학습형 실험의 순서를 조정한다.

**핵심 가설**
- Training-free: 절대 intensity 대신 local contrast와 multi-scale bright-blob response를 활용하면 미세 void를 더 잘 보존할 수 있다.
- Learning-based: 원본 해상도를 유지하는 stride-1 CNN에 원본 이미지와 anomaly map을 입력하면 coarse localization을 정밀한 mask로 보정할 수 있다.
- Synthetic training: 정상 이미지에 합성 결함을 생성하고 실제 frozen AD 모델로 anomaly map을 추론하여 refinement를 학습한다. 실제 GT가 있다면 fine-tuning한다.

## 3. 평가 및 실험 원칙

- **ROI coverage:** GT와 ROI의 교집합 / GT 면적. Hard ROI 방식의 pixel recall 상한을 먼저 확인한다.
- **주 지표:** void-level recall, FP components/image, recall at fixed FP rate, pixel precision/recall, Dice(F1), IoU, pixel AP.
- **보조 지표:** 면적 오차, 중심점 거리, AUROC/AUPRO, latency.
- 결함 면적별 성능을 비교하며 단일 픽셀 결함은 별도로 평가한다. Component matching은 일대일 기준으로 exact overlap과 위치 허용 오차를 구분한다.
- 동일 AD map·GT·data split으로 비교한다. 장비/Lot 단위 holdout을 구성하고 threshold, calibration 및 hyperparameter는 validation set에서만 선택한다.
- 원본 좌표계 정렬을 확인한다. 작은 결함을 삭제하는 일괄 morphology나 minimum-area filtering은 기본 적용하지 않는다.
- 실제 실험 전 성능 우위를 단정하지 않는다.

## 4. 우선 참고 연구

- [PNI (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/html/Bae_PNI__Industrial_Anomaly_Detection_using_Position_and_Neighborhood_Information_ICCV_2023_paper.html): Section 3.3 pixelwise refinement network 및 ablation.
- [DeSTSeg (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_DeSTSeg_Segmentation_Guided_Denoising_Student-Teacher_for_Anomaly_Detection_CVPR_2023_paper.html): anomaly feature 기반 segmentation.
- [DRAEM (ICCV 2021)](https://openaccess.thecvf.com/content/ICCV2021/html/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.html): 합성 결함 및 discriminative segmentation.

## 5. 다음 작업

- [ ] AD map의 해상도, 좌표 정렬, score 범위, smoothing 및 pred mask 생성 방식 확인
- [ ] 기존 ROI + Hysteresis 구현 확인 및 재현
- [ ] GT 확보 여부, 크기 분포 및 데이터 분할 확인
- [ ] 공통 I/O와 평가 코드 구현, S0–S2 실행 및 ROI coverage 분석
- [ ] PNI refinement 분석 후 S3–S5/S9 및 학습형 refinement 설계

상태: 연구 계획 수립. 코드 구현 및 실데이터 검증은 아직 수행하지 않았다. 실제 데이터·장비 식별자·사내 정보는 공개 저장소에 포함하지 않는다.
