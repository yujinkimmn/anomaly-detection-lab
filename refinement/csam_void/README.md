# CSAM Void Segmentation Refinement

> Anomaly Detection은 **어디에 결함이 있는지**, Refinement는 **어떤 픽셀이 실제 결함인지** 판단한다.

기존 AD 모델은 고정하고 원본 CSAM 이미지와 anomaly map을 이용해 void의 위치·형태·면적을 원본 해상도에서 정밀하게 추출한다. 특히 1–4px 수준의 미세 void 보존, 정상 밝은 구조/FPN 과검출 억제, 장비·Lot 변화 대응을 연구한다.

**Codex 구현 기준:** [PIPELINE_SPEC.md](PIPELINE_SPEC.md) — 데이터 로딩, 알고리즘 세부 조건, 통합 CLI, 평가 및 테스트 명세. 설치와 실행은 [12절](#12-설치와-첫-실행)을 참조한다.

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

$$Z(p)=\frac{I(p)-\mathrm{median}_{N(p)}I}{1.4826\,MAD(p)+\epsilon}$$

예를 들어 배경/void 밝기가 70/150인 이미지와 130/210인 이미지의 밝기 차이는 모두 80이다. Local median/MAD를 이용하면 배경 밝기와 noise 차이를 고려할 수 있다. Z에 hysteresis를 적용하고 window 3/5/7/11px 등을 비교한다. 큰 void 내부가 배경으로 추정되거나 MAD가 0에 가까운 경우를 주의한다.

### S4. Multi-scale White Top-hat

Morphological opening으로 작은 밝은 구조가 제거된 배경을 만들고 원본에서 뺀다.

$$T_r=I-\mathrm{Opening}(I,B_r)$$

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

$$A'=\mathrm{GuidedFilter}(I,A)$$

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
- [ ] 실데이터에서 S0–S2 실행 및 ROI coverage 분석
- [ ] PNI refinement 분석 후 S3–S5/S9 및 학습형 refinement 설계

S0–S15 실행 경로를 구현했다. 합성 데이터에서 S0–S14를 실행했으며, S15는 로컬 SAM checkpoint 또는 PyTorch Hub의 공식 pretrained weight 자동 다운로드를 지원한다. 실데이터 성능은 아직 검증하지 않았다. 실제 데이터·장비 식별자·사내 정보는 공개 저장소에 포함하지 않는다.

## 12. 설치와 첫 실행

Python 3.11/3.12용 별도 가상환경을 사용한다. 검증 환경은 Linux x86-64, Python 3.12, CPU다. 기본 환경으로 S0–S9와 보고서 생성이 가능하다.

```bash
python -m venv refinement/csam_void/.venv
source refinement/csam_void/.venv/bin/activate
python -m pip install -r refinement/csam_void/requirements.txt
python -m pip check
```

S10–S14는 LightGBM과 PyTorch를 추가한다. 아래는 Linux CPU 설치 예시다. CUDA 환경은 해당 하드웨어에 맞는 PyTorch 2.8.0·torchvision 0.23.0 조합을 같은 전용 환경에 먼저 설치한다. Windows PowerShell 활성화 명령은 `refinement\csam_void\.venv\Scripts\Activate.ps1`이다.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r refinement/csam_void/requirements-learning.txt
# S15를 사용할 환경에서 실행
python -m pip install -r refinement/csam_void/requirements-sam.txt
python -m pip check
```

**실데이터 실행.** `configs/dataset.example.yaml`을 로컬의 `dataset.yaml`로 복사한다. `dataset.root`, `dataset.ad_model`, `dataset.capture_resolutions`를 지정한다. 리뷰 담당자가 nonempty abnormal mask의 완전성을 확인했다면 `dataset.gt_policy.masks_complete: true`로 설정한다. 일부만 확인된 데이터는 CSV의 선택 열 `mask_completeness`에 chip별 `complete` 또는 `partial`을 지정할 수 있다. 예시 설정은 heatmap proxy 비교와 부분 실행을 명시적으로 활성화한다.

```bash
python refinement/csam_void/run.py --config dataset.yaml --methods all --out results/refine01
```

완료 후 `results/refine01/index.html`을 브라우저에서 연다. 먼저 입력만 검사하려면 별도 새 output에 `--preflight-only`를 붙인다. 기본 설정은 strict다. 예시 설정의 `strict: false` 또는 CLI의 `--allow-partial`은 외부 입력이 준비된 방법을 끝까지 실행한다.

| 종료 코드 | 의미 |
|---|---|
| 0 | 요청한 fold·method 모두 성공. preflight-only에서는 모두 실행 준비됨 |
| 1 | 잘못된 공통 입력, 모순되는 GT/분할, 기존 output 등 치명적 오류 |
| 2 | 한 가지 이상 blocked/failed/skipped. 원인은 `run_status.json`과 HTML에 표시 |

`--methods classical`은 S0–S9, `learning`은 S10–S15이다. 쉼표 목록으로도 실행한다. `--protocol pooled|holdout|both`, `--holdout-equipment`, `--seed`, `--device`, `--jobs`(CPU thread 수), `--save-maps`를 지원한다. 우선순위는 CLI, 사용자 YAML, `configs/default.yaml` 순이다. YAML 입력 경로는 설정 파일 기준, CLI 데이터 경로는 실행 디렉터리 기준이다.

```bash
python refinement/csam_void/run.py --data-root /local/captures --ad-model MODEL_NAME \
  --capture-resolution 100 --ad-output-kind heatmap_lut --heatmap-colormap opencv_jet \
  --allow-heatmap-proxy --masks-complete --methods classical --out results/classical01
```

새 output이 기본이다. 중단된 실행은 같은 명령에 `--resume`을 붙인다. 파일 내용, 설정, 구현 fingerprint를 검사하고 완료된 방법의 산출물 해시를 확인한다. 이미 고정된 파라미터로 독립 test만 평가하려면 `--frozen-run /local/previous-run`과 새 output을 지정하고, 입력 rootlot을 test로 매핑한다. 기존 train/val rootlot과 겹치면 차단된다. 여러 seed의 안정성 비교는 같은 split mapping을 고정하고 seed별 새 output을 사용한다.

## 13. 데이터, GT 및 AD 연결

```text
<data-root>/<lot-directory>/<wafer>/<capture-resolution>/
  target/chip_X..._Y....png
  results_<ad-model>/images/target/proc/chip_X..._Y....png
  review/gt.csv
  review/masks/chip_X..._Y....png
```

- 원본을 기준으로 같은 디렉터리 범위와 chip 파일명을 매칭한다. 일부만 실험할 때는 `dataset.paths` 또는 반복 `--dataset-path`로 lot/wafer/capture 디렉터리를 지정한다. `--lot`, `--wafer`, `--capture-resolution`도 반복할 수 있다.
- `gt.csv` 필수 열은 `rootlot,wafer,chip,gt`다. rootlot은 영문 대소문자와 숫자로 구성된 5자리 문자열(`[A-Za-z0-9]{5}`)이며 leading zero와 대소문자를 보존한다. 폴더 이름에서 추측하지 않는다. 매핑과 CSV가 충돌하면 audit에 남긴다. `dataset.split.mapping` 또는 `--split-file`의 `rootlot,split`을 우선하고, 없으면 rootlot 단위로 seed 고정 60/20/20 분할한다.
- Image 평가에는 CSV의 abnormal과 normal을 사용한다. Mask 없는 abnormal도 positive다. Pixel·void 지표 및 학습은 완전히 주석된 abnormal과 confirmed normal에 한정한다. 모순되는 normal mask는 제외하고 strict에서 차단한다. Partial GT는 기본 benchmark에서 제외하며, `ignore_mask_template`이 있으면 알려진 픽셀의 TP/FP/FN을 별도로 집계한다. FPN은 별도 alarm rate와 예측 면적을 기록한다. 확인된 void-free FPN만 `fpn_confirmed_void_free: true`로 학습·평가에 포함할 수 있다.
- `equipment_map`은 lot 디렉터리에서 장비 alias로의 명시 매핑이다. Holdout은 해당 장비와 공유하는 rootlot 전체를 train/val에서 격리한다. Capture resolution은 촬영 간격(µm)이다. 장비별 holdout, resolution별 통계, native pixel 면적을 각각 기록한다.
- 실제 AD 학습·보정 이력을 알고 있으면 `dataset.provenance.<fold>`에 `ad_run_id,checkpoint_sha256,train_rootlots,calibration_rootlots`를 기입한다. 출처 미확인 결과에는 exploratory 표시가 붙는다. `require_ad_independence: true`는 출처 미확인 fold를 차단한다.

**Heatmap 검증.** `dataset.ad_output.kind`는 `heatmap_lut`, `score_png`, `raw_npy`, `normalized_npy`, `binary_mask`, `visualization`을 받는다. 순수 컬러 PNG는 RGB에서 LUT와 대조한다. `colormap`에 `opencv_jet`, `matplotlib_jet`, 사용자 N×3 uint8 NPY 또는 후보 목록을 지정한다. `color_order`로 RGB/BGR 순서를 선택한다. 기본 허용 색 거리는 0이다. `tolerance`는 RGB 공간의 유클리드 거리, `max_outside_fraction`은 이를 넘는 픽셀 비율이다. 후보 동률, 동일 색상에 대응하는 여러 index, 과도한 색 오차, 명시 geometry 없는 shape 불일치는 기본적으로 차단한다. 순수 LUT 이미지의 양자화 오차가 확인된 경우에만 `tolerance: 2`, `max_outside_fraction: 0`, `allow_adjacent_ties: true`를 선택적으로 사용할 수 있다. 이 옵션은 허용 오차 내의 비정확 색상에서 가장 가까운 두 LUT index가 인접하고 세 번째 동점이 없을 때만 두 index의 평균을 사용한다. 정확히 중복된 LUT 색상과 비인접 동점은 계속 차단하며 `resolved_adjacent`, `unresolved_ambiguous` 비율을 audit 통계에 기록한다. 복원값은 여전히 proxy다. Audit과 manifest에 exact 비율, 거리 분포, 동률 비율, 선택 LUT를 남긴다. 색상만으로 구별할 수 없는 동일 LUT의 범례·오버레이는 생성 측의 pure-heatmap 확인이 필요하다.

`normalization`이 `unknown` 또는 `per_image_confirmed`이면 복원한 LUT index를 이미지 안의 동점 보존 rank로 바꿔 fusion에 사용한다. `--save-maps`로 저장하는 `*_lut_proxy.npy`와 `*_fusion_prior.npy`는 각각 복원 상대 점수와 fusion 입력이다. `global_confirmed`는 사용자가 전역 scale을 확인한 경우에 지정한다. 명시적인 AD threshold 재현에는 해당 scale과 `comparison`(`>` 또는 `>=`)이 필요하다. Proxy ROI는 pixel GT가 있는 validation에서만 정한다. S0의 exact/proxy 구분과 S1-proxy 표시는 결과에 남는다. 원팀 설정으로 고정 비교할 때는 `fixed_s1: {low: ..., high: ..., connectivity: 8}`을 사용할 수 있다. 원팀과의 동일성은 별도 검증 대상이다.

**Raw map과 geometry.** Capture 디렉터리 기준의 `dataset.ad_output.raw_template`로 raw NPY를 우선 탐색할 수 있다. `normalized_map_template`, `pred_mask_template`, `calibration_template`, `geometry_template`도 지원한다. 변수는 `{stem}`, `{chip}`, `{ad_model}`, `{lot_dir}`, `{wafer}`, `{capture_resolution_um}`이다. Raw는 유한한 2D float이며 기본은 high=anomalous다. `polarity: low_anomalous`는 부호를 반전해 사용하므로 threshold와 calibration은 방향 변환 후의 단위를 사용한다. 제공된 normalized map을 우선하고, 없으면 validation raw 1/99 percentile로 범위를 고정한다. Geometry JSON에는 `encoded_shape`, `native_shape`를 H,W로 지정한다. `padding`은 top,bottom,left,right, `crop_yxhw`는 native y,x,height,width다. 패딩 제거 후 crop 위치로 복원하며 외부는 0으로 채운다. Score는 bilinear, binary는 nearest 보간을 쓴다.

**Float NPY 입력 및 4배 해상도 refinement.** [dataset.float.example.yaml](configs/dataset.float.example.yaml)을 참고한다. 기존 PNG/JET 설정은 변경하지 않아도 된다. Float 원본과 AD map은 각각 유한한 2D (H,W) float NPY이며 저장값은 [0,1], high=anomalous, 전체 chip 영역에 동일한 배율로 정렬되어 있어야 한다. Float NPY 모드에서는 `image_input.template`에 일치하는 NPY 파일만 chip 목록의 기준으로 사용한다. `target/*.png`는 필요하지 않다. Native H,W는 NPY shape를 `image_input.scale`로 나눈 정수 크기이며, 선택적으로 `image_input.native_shape: [H, W]`와 native GT shape로 검증한다. GT CSV의 `chip` 값은 Windows/Linux 경로 또는 PNG/NPY 파일명이어도 basename의 chip ID로 매칭하고 CSV의 기존 이미지 경로는 사용하지 않는다. GT CSV와 GT mask는 각각 `dataset.gt_csv`, `dataset.gt_mask_template`(기본 `review/masks/{chip}`)로 지정한다. 예시 저장 경로는 실제 export에 맞춰 capture 디렉터리 기준 template으로 변경한다. NPY 목록에 없는 CSV·mask·AD 항목은 비교 대상이 아니며 info audit에 남긴다. 중복 chip 및 선택된 CSV row의 wafer 불일치는 fatal이다.

```yaml
dataset:
  image_input:
    kind: float_npy
    template: target_float/{stem}.npy
    scale: 4
    # native_shape: [81, 61]  # optional H,W assertion
  gt_csv: review/gt.csv
  gt_mask_template: review/masks/{chip}
  processing_grid: upsampled
  ad_output:
    kind: normalized_npy
    anomaly_map_template: results_{ad_model}/images/target/proc_float/{stem}.npy
    spatial_scale: 4
    normalization: unknown
    allow_proxy: true
```

- `processing_grid: native`는 float 배열을 area 평균으로 native H,W에 환원한 뒤 refinement를 실행한다. 원본 PNG + normalized_npy map 조합도 가능하다.
- `processing_grid: upsampled`는 두 float 배열의 배율이 동일하고 1보다 클 때 실제 확대 격자에서 연산한다. 저장된 normalized score를 재양자화하거나 LUT로 복원하지 않는다. 학습 GT는 nearest-neighbor 반복으로 확장하고, validation 선택 및 test 평가에서는 native pixel 블록의 score 최대값과 mask/ROI OR를 사용한다. 따라서 1 native pixel은 여전히 1px 결함이다. OR 환원은 작은 결함 검출을 보존하는 정책이며 FP에도 동일하게 적용한다. 세부 subpixel 경계 정확도를 평가하는 GT는 아니다.
- `normalization: unknown`은 정규화 범위의 provenance 미확인을 뜻한다. normalized_npy는 제공된 [0,1] 값을 직접 사용한다. 원래 AD mask 또는 확인된 global threshold가 없다면 ROI는 validation-fit score proxy로 표시한다. `global_confirmed`는 실제 전역 scale이 확인된 경우에만 사용한다.
- 해당 입력 모드는 padding/crop 없이 전체 chip 영역이 정확히 대응하는 export만 지원한다. 원본 H,W와 설정 배율에 맞지 않으면 차단한다. Native AD mask template은 확대 격자에서 nearest-neighbor로 확장된다.
- 확대 격자의 radius/window/LoG sigma 등은 working-grid pixel 단위이며 native 설정을 물리적으로 동일하게 환산하지 않는다. S14는 synthetic insertion 크기와 provider의 확대 격자 검증이 필요하므로 확대 모드에서 명시적으로 차단한다. 다른 방법의 실데이터 및 속도·메모리는 별도 검증 대상이다. Frozen-run은 입력/격자 설정이 같아야 한다.
- `--save-maps` 사용 시 기존 score/mask는 working-grid 해상도로 저장하고, 확대 모드에서는 `*_native_score.npy`, `*_native_mask.png`도 추가로 저장한다. HTML gallery는 working grid와 (새 실행에서 생성한) native grid를 모두 표시하며, 지표는 native grid 기준이다.
- CLI에서는 `--processing-grid native|upsampled`, `--image-input-kind float_npy`, `--image-template`, `--image-scale 4`, `--ad-output-kind normalized_npy`, `--ad-spatial-scale 4`를 지원한다. AD map 경로 template은 YAML에서 지정한다.

**기존 PaDiM export.** 아래 adapter는 기존 manifest 물리적 행 ID, 실제 원본 경로, split audit, scores의 장비·lot·label을 대조한다. 이동한 파일은 `--root-mapping` JSON으로 명시한다. 기존 lot 필드가 5자리 rootlot과 다르면 `--rootlot-mapping` JSON을 제공한다.

```bash
python refinement/csam_void/tools/prepare_ad_manifest.py \
  --source /local/ad-input.csv --experiment /local/protocol/experiment \
  --split-audit /local/protocol/split_audit.json --ad-run-id MODEL_VERSION \
  --out /local/refinement-input.csv
python refinement/csam_void/run.py --manifest /local/refinement-input.csv \
  --methods classical --out results/export01
```

PaDiM 실행에서 저장한 native `<id>.npy` 및 `<id>_normalized.npy`를 읽는다. Pred mask는 기존 normalized map의 strict `> 0.5`로 복원하고, raw만 있으면 `threshold.json`의 pixel 보정식을 적용한다. Panel PNG는 수치 입력으로 사용하지 않는다. 기존 val/test export에 없는 train map은 S10/S12/S13 학습에 별도로 공급해야 한다.

## 14. 외부 모델

| 방법 | 로컬 입력 계약 | 확인 범위 |
|---|---|---|
| S14 | `--ad-provider-config` YAML의 `checkpoint,sha256,ad_run_id`. Frozen TorchScript가 float32 `1×1×H×W` grayscale을 받아 같은 shape의 유한한 [0,1] map을 반환한다. 전처리·평활화·보정까지 export에 포함한다. | 합성 fixture에서 provider 호출, pretraining, fine-tuning 및 checkpoint 재사용. 실제 AD 모델은 사내에서 검증 필요 |
| S14 사전 export | 같은 YAML에서 `triplets` CSV 경로와 `sha256`을 지정한다. CSV 열은 `parent_id,rootlot,ad_run_id,provider_hash,image,mask,normalized_map`이며 파일은 CSV 기준이다. | Normal train parent와 provider 일치 여부 확인. Real 학습용 positive map이 없으면 synthetic-only로 표시 |
| S15 | `sam.model_type`에 `vit_b`, `vit_l`, `vit_h` 중 하나를 지정한다. 기본 `sam.pretrained: true`로 공식 가중치를 자동 다운로드/캐시하거나 `--sam-checkpoint`로 로컬 가중치를 연결한다. `sam.sha256`, `sam.mask_prompt` 선택 가능 | 패키지와 prompt·좌표 복원·빈 ROI 경로 검증. 실제 checkpoint 추론 미검증 |

**S15 자동 가중치 설정 (기본값)**

```yaml
sam:
  model_type: vit_b
  pretrained: true
  checkpoint: null
  mask_prompt: false
```

S15 선택 시에만 `torch.hub.get_dir()/checkpoints`에 Meta 공식 weight를 다운로드하고 캐시를 재사용한다. 명시한 `checkpoint` 또는 `--sam-checkpoint`가 우선이며, 잘못된 로컬 경로를 자동 다운로드로 숨기지 않는다. `pretrained: false`는 자동 다운로드를 금지한다. 최초 다운로드에는 네트워크가 필요하며 사내망에서는 승인된 반입 절차를 이용한다. 선택적으로 `sam.sha256`에 신뢰할 수 있는 전체 SHA-256을 지정하면 다운로드와 기존 캐시를 검증한다. 실제 파일 경로와 SHA-256은 기존 fingerprint/environment에 기록하며 frozen-run 검증도 유지한다. 다운로드 실패는 S15 blocked로 기록되고 `--allow-partial`에서는 다른 방법을 실행한다. `--preflight-only`도 S15 가중치를 준비한다. 이전 fingerprint와 달라진 실행은 새 output 디렉터리를 사용한다. Smoke 설정은 `pretrained: false`로 유지한다.

Provider의 기본 `output_space: fusion`은 연구에 사용한 실제 fusion scale을 요구한다. LUT 양자화 전 점수를 반환하는 모델은 `output_space: pre_lut`와 `lut_size: 256`을 지정한다. 이 경우 선형 index 내림 양자화와 설정된 rank 처리가 이어진다. 다른 양자화 규칙은 frozen wrapper에서 정확히 재현한다. SAM은 Meta Segment Anything의 고정 commit과 Apache-2.0 구현을 사용한다. 환경 파일에 패키지 버전과 실제 checkpoint checksum을 기록한다.

## 15. 검증과 보고서

합성 fixture는 기존 디렉터리에 덮어쓰지 않는다. 아래 전체 smoke 명령은 7개 가상 lot 디렉터리, 6개 rootlot, uint8/16 원본, 49개 chip, 색상 JET, CSV, optional mask, fixture 전용 frozen AD를 만든다.

```bash
python refinement/csam_void/tools/make_demo.py --out results/demo-input
python refinement/csam_void/run.py --config results/demo-input/dataset.yaml \
  --methods all --out results/demo-run --save-maps
(cd refinement/csam_void && python -m unittest discover -s tests -v)
```

자동 다운로드가 비활성화된 전체 smoke에서 SAM checkpoint가 없는 경우 예상 결과는 S0–S14 성공, S15 blocked, 종료 코드 2다. S14의 점수는 fixture 연결 검증용이다. 기본 CPU 환경만 설치했다면 생성 시 `--without-provider`, 실행 시 `--methods classical`을 사용한다. S11–S14 CNN은 stride-1 residual backbone을 사용하며 해상도를 유지한다. `configs/default.yaml`에는 구조별 후보, threshold, FP budget, 학습 budget이 있고 `configs/smoke.yaml`은 짧은 검증용이다.

| 확인 항목 | 확인할 산출물 또는 테스트 |
|---|---|
| 데이터·좌표·AD 출처 | `manifest.csv`, `audit.csv`, `data_audit.json`, `input_fingerprints.json`, fold별 `manifest.csv`. LUT exact/inexact/동률, CSV 충돌, rootlot, PaDiM 보정과 geometry 단위 테스트 |
| Split 및 선정 | `split_audit.json`, fold별 `calibration.json`, `proxy_trials.csv`, 방법별 `trials.csv`, `params.json`, `threshold.json`. Validation FP budget·tiny recall·Dice-best 운영점을 test에 고정 |
| 정량 평가 | `summary.csv`, `results.json`, 방법별 val/test의 `metrics.json`, `per_image.csv`, `components.csv`, `curves.csv`. Exact 일대일, IoU 0.1/0.5, 1px 거리 허용을 분리. 정상 빈 mask의 Dice=1을 평균에 넣지 않음 |
| 크기·편차·비용 | 1/2–4/5–9/10–25/26+ px bin, rootlot/equipment/resolution, bootstrap CI, ROI coverage. 처리 시간은 warmup 후 native 단일 이미지의 median/p95. 입력 decode+feature+refine, feature+refine, feature cache가 따뜻한 method 시간을 표시. AD 실행 시간은 제외 |
| 시각 비교 | `index.html`과 fold별 `report.html`. 동일 test chip의 GT·원본 heatmap·prior·mask·TP/FP/FN, S0/S1 대비 유실·신규·FP 증감. 결함 mask가 없는 chip에는 GT 미주석 표시 |
| 실패 격리·재현 | `run_status.json`, `run.log`, `environment.json`, 학습 history와 checkpoint. Strict/partial, test GT 교란, 재실행, frozen-run, fingerprint 변경을 integration test로 확인 |

### S15 CUDA deterministic 설정

`CUBLAS_WORKSPACE_CONFIG=:4096:8`는 PyTorch/CUDA 초기화 이전에 실제 Python 실행 프로세스 환경에 전달해야 한다. 이 변수는 cuBLAS 관련 조건이며 모든 CUDA 연산에 대한 deterministic 보장을 제공하지 않는다.

S11–S14는 strict deterministic 설정을 유지하고 각 방법 실행 후 이전 PyTorch 전역 상태로 복구한다. S15는 기본 `sam.deterministic_policy: warn_only`로 deterministic 구현이 있으면 사용하고 PyTorch가 deterministic 미지원 연산을 경고로 처리하도록 한다. 엄격한 재현성이 필요한 실험은 `sam.deterministic_policy: strict`로 설정한다. Warn-only는 완전한 deterministic 결과를 보장하지 않으며 다른 CUDA/설치/체크포인트 오류는 계속 실패 처리한다. 적용 정책 및 실제 프로세스의 cuBLAS 환경 변수는 run.log, environment.json에 기록한다. 방법별 정책은 params.json에 기록한다.

기존 run은 소스/config fingerprint 검증 때문에 새 코드로 resume하지 말고, 동일 config에 `--methods S15 --out <새로운_결과_경로>`를 사용한다.

### 평가용 void 연결성

- GT와 Prediction의 native-grid connected components는 4-connectivity(상하좌우)를 사용한다. 대각선 접촉만 있는 픽셀은 별도 객체로 센다. Void Recall, Tiny Recall, 객체 FP/image, 크기별 평가, 객체 매칭/merge/split 및 영역 기반 평가에 적용된다. Pixel Dice/IoU 자체의 계산식은 변경하지 않는다.
- S0–S15의 mask 생성 로직, ROI, hysteresis, SAM prompt 등 알고리즘 내부 connectivity와 탐색 설정은 변경하지 않는다. 단, validation 운영점 선택에는 새 평가 지표가 사용되므로 새 실험에서 선택되는 파라미터는 달라질 수 있다.
- 새 run의 `environment.json`, 방법별 `params.json`, HTML에 평가 connectivity를 기록한다. 기존 HTML만 재생성하면 기존 계산 결과를 표시하며 4-connectivity로 재평가하지 않는다. 이전 코드로 생성한 결과와 새 결과는 객체 평가 기준이 다르므로 직접 비교하지 않는다. 새 기준으로 평가할 경우 새 output을 사용한다.

### 시각화 리포트 사용법

- Paired test chips의 좌측은 Original, GT, 기존 AD anomaly map을 고정한다. 원본 컬러 heatmap이 저장되어 있으면 우선 사용하고 없으면 normalized AD prior(네이티브에서는 max projection)를 명시해 표시한다. 오른쪽에는 checkbox로 선택한 S0–S15 결과를 방법별 한 행씩 세로로 쌓고, 각 행은 Score / Mask / Overlay를 가로로 표시한다. 오른쪽 영역만 상하 스크롤하며 확대 시 가로 스크롤도 가능하다. 각 chip의 제목 및 상세 정보에 manifest 기준 Lot(rootlot), Wafer, Chip, Equipment, GT, Sample ID를 표시한다. 누락된 값은 N/A로 표시한다. 성공한 방법만 선택 가능하다. 기본 선택은 S0/S1과 첫 번째 사용 가능한 후보이며, 선택은 해당 fold의 모든 chip 및 working/native grid에 동일하게 적용된다. AD ROI 및 추가 prior는 접힌 Additional AD references에서 확인한다. 원본·GT·방법 패널의 확대와 crop은 동일 위치 및 표시 크기를 사용한다.


- Paired test chips는 첫 번째 저장 이미지가 있는 chip을 기본으로 펼쳐서 표시한다. `index.html`의 PNG는 실제 `<img src>`에 포함되므로 JavaScript가 비활성화되어도 첫 샘플 및 접기/펼치기 동작을 볼 수 있다(검색/필터/crop은 JavaScript 필요). Fold별 이미지 수, 이미지가 저장된 chip 수, 예상 PNG 누락 수 및 실패/미실행 원인을 화면에 표시한다. 샘플이 없으면 `run_status.json`, fold의 `test/per_image.csv`, `gallery/`, `test/panels/`를 확인한다. 기존 HTML 재생성 시 원본 결과 폴더 전체가 원격에 남아 있어야 한다.


- 원격 실행 후에는 단독 `index.html`만 복사한다. 전체 test 지표는 유지하고, 대표 chip만 손실 없는 Base64 PNG로 포함한다. 기본 전역 상한은 200 chip, Base64 이미지 데이터 24 MiB, 예상 decoded RGBA 이미지 96 MiB이며 성공 fold에 균등 배분한다. 세 상한 중 먼저 도달하는 기준에서 제외하므로 포함 chip은 더 적을 수 있다. 브라우저 실제 메모리 사용량은 별도이며 이 값으로 OOM 방지가 보장되지는 않는다.
- 대표 사례는 기존 검출 유실(lost), 신규 검출(new), 정상 FP, tiny missed/tiny void, regressed/improved, merge/split, 큰 void, FPN alarm/FPN, 정상 clean, mask 없는 abnormal을 우선 고려한다. 장비 다양성을 고려한 결정론적 선택이며 동점은 sample ID 순이다. 일부 유형은 데이터나 예산상 포함되지 않을 수 있다. 임의로 예측 mask를 변경하거나 일부 방법만 생략하지 않는다.
- `gallery_limit`는 페이지 크기이다. 단독 HTML의 chip 검색은 내장 샘플에 한정한다. 전체 이미지와 지표/CSV/JSON/NPY 파일은 원격 run 폴더에 그대로 남으며 fold별 `report.html`은 상대 경로를 이용해 전체 test chip을 표시한다.
- 기존 결과에서 경량 단독 HTML만 재생성:

```bash
(cd refinement/csam_void && python -m refinement.reporting /local/results/refine01 --index-only)
```

- 더 작은 파일이 필요하면 `--max-image-chips 10 --image-budget-mib 10 --decoded-budget-mib 40`를 추가한다. 기본값(`--native-only`)은 native PNG가 완비된 chip의 working grid를 내장하지 않아 더 많은 chip을 포함한다. Native 이미지가 불완전하면 working grid를 유지한다. 두 해상도가 모두 필요할 때 `--both-grids`를 사용한다. 더 많은 예시가 필요하면 `--max-image-chips 200 --image-budget-mib 48 --decoded-budget-mib 192`로 시도하되 브라우저 메모리 사용량이 증가할 수 있다. 보고서에는 fold별 상한 및 제외 이유별 개수를 표시한다. `--chip chip_X199_Y200`는 해당 문자열과 일치하는 chip만 내장한다. 모든 옵션은 시각화 전용이며 평가 기준·수치를 바꾸지 않는다.

- `index.html`에서 fold/split/method/equipment/size/operating point를 선택한다. 기본은 test와 primary point이며, size별 Recall, 장비별 Recall/FP, feature+refine latency, 전체 validation 탐색 후보 및 test의 validation-fixed 운영점, 기록된 학습 loss를 비교한다. Size는 native 기준이며 해당 GT가 없으면 N/A이다. 탐색 산점도는 모든 기록된 후보이지 test threshold sweep이나 보간된 ROC 곡선이 아니다.
- 크기별/장비별/latency 그래프는 방법을 행, 크기 또는 장비를 열로 표시하는 압축형 비교 매트릭스로 구성한다. 동일 fold의 primary 운영점은 방법별 실제 운영점이 달라도 한 매트릭스에서 비교하며 셀의 tooltip에 실제 operating point를 표시한다. 다른 운영점은 분리한다. 셀 막대는 그래프 내 공통 축을 사용하며 N/A는 0과 구분한다.
- Native full-chip zoom은 pane당 약 220px를 목표로 1–8배 정수배 자동 확대한다. 수동 1/2/3/4/6/8배 변경도 가능하며 working upsampled grid는 원래 크기를 유지한다. 큰 패널은 내부 스크롤로 확인한다. Crop 및 reset은 기존과 동일하다.
- Paired test chips에서 chip 파일명, sample ID, rootlot, wafer, equipment 또는 GT label을 검색하거나 improved/regressed/lost/new/normal FP 등 사례 유형을 선택한다. `gallery_limit`는 페이지당 chip 수로 사용된다. 단독 index는 내장 샘플만, 원격 fold report는 전체 test chip을 검색할 수 있다.
- 공통 원본/GT/prior/ROI와 방법별 score/mask/overlay를 그리드로 배치한다. Original의 관심 위치를 클릭하면 다른 방법 및 격자에서 동일한 상대 위치의 crop을 표시한다. Full chip 또는 Reset crop으로 돌아간다.
- 확대 격자에서 새로 실행한 경우 `test/native_panels/`와 `gallery/<sample_id>/native/`를 추가 생성한다. Native score는 max, mask/ROI는 OR, 배경 원본은 area 평균으로 환원하며 GT는 native annotation을 사용한다. 기존 run에 이 PNG가 없으면 native panel 미제공을 표시한다. 시각화는 primary test prediction만 사용하며 모델 선택이나 평가 수치는 수정하지 않는다.
- `--save-maps`와 무관하게 panel PNG를 생성한다. 수치 map의 별도 저장에는 기존처럼 `--save-maps`가 필요하다. HTML은 외부 서버나 CDN 없이 로컬에서 작동한다.

Case gallery용 이미지와 수치 파일을 유지하면 다음 명령으로 HTML을 다시 생성할 수 있다.

```bash
(cd refinement/csam_void && python -m refinement.reporting /local/results/refine01)
```

실제 데이터, 실행 결과와 로그에는 이미지·절대 경로·식별 정보가 들어간다. 내부 저장소나 승인된 로컬 output에 보관한다. 공개 버전에는 소스·예시 설정·합성 생성기·테스트만 포함한다.
