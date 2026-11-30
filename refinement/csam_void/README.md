# CSAM Void Segmentation Refinement

**구현 시작점 (Codex):** [PIPELINE_SPEC.md](PIPELINE_SPEC.md) — S0–S15 통합 실행, 데이터/AD adapter, 알고리즘별 구현 계약, 평가·리포트, 테스트 및 완료 기준. 이 README는 연구 요약이며 구현은 상세 명세를 따른다.

## 1. 연구 목표

기존 Anomaly Detection(AD) 모델을 변경하지 않고, 원본 grayscale 이미지와 AD anomaly map을 결합하여 void의 위치·형태·면적을 픽셀 단위로 정밀하게 추출하는 독립적인 refinement module을 개발한다.

- Input: 원본 이미지, 연속형 anomaly map, optional AD pred mask
- Output: 원본 해상도의 void probability/score map 및 binary mask
- 핵심 과제: 미세 void 보존, 정상 밝은 구조/FPN 과검출 억제, 장비·Lot 변화 대응
- AD 모델은 고정하고 refinement 방법만 비교한다. AD 교체 시 일반화 성능은 별도 평가한다.

## 2. 연구 계획

| ID | 방법 | 검증 목적 |
|---|---|---|
| S0 | AD pred mask | AD 단독 기준 |
| S1 | ROI + Hysteresis | 기존 baseline 재현 |
| S2 | Expanded ROI + Hysteresis | ROI 경계 밖 결함 복원 |
| S3 | Local Contrast + Adaptive Hysteresis | 배경 밝기 변화 대응 |
| S4 | Multi-scale White Top-hat | 작은 밝은 void 강조 |
| S5 | LoG/DoG + Seeded Region Growing | 작은 blob 검출 및 영역 확장 |
| S6 | Guided Filter + Threshold | 원본 구조 기반 map 보정 |
| S7 | Seeded Random Walker | seed 기반 정밀 분할 |
| S8 | Graph Cut | 픽셀 evidence 및 공간 관계 결합 |
| S9 | Soft Prior Feature Fusion | hard ROI의 recall 상한 완화 |
| S10 | Pixel-wise LightGBM | 소량 GT 기반 비선형 feature fusion |
| S11 | Image-only CNN | anomaly map의 기여도 검증용 대조군 |
| S12 | Image + Anomaly Map CNN | 학습형 refinement |
| S13 | S12 + Local Features | contrast/top-hat/LoG 기여도 검증 |
| S14 | Synthetic Pretraining + Real Fine-tuning | 실제 GT 부족 대응 |
| S15 | SAM Prompt Refinement | Foundation model 비교 (후순위) |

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
