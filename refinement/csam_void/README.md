# CSAM Void Segmentation Refinement

원본 CSAM grayscale과 고정 AD 출력을 결합해 S0–S15를 동일 chip·split에서 비교한다. 저장소 루트에서 아래 명령을 실행한다. 알고리즘 계약과 평가식은 [PIPELINE_SPEC.md](PIPELINE_SPEC.md)에 있다.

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

## 5. 설치와 첫 실행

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

## 6. 데이터, GT 및 AD 연결

```text
<data-root>/<lot-directory>/<wafer>/<capture-resolution>/
  target/chip_X..._Y....png
  results_<ad-model>/images/target/proc/chip_X..._Y....png
  review/gt.csv
  review/masks/chip_X..._Y....png
```

- 원본을 기준으로 같은 디렉터리 범위와 chip 파일명을 매칭한다. 일부만 실험할 때는 `dataset.paths` 또는 반복 `--dataset-path`로 lot/wafer/capture 디렉터리를 지정한다. `--lot`, `--wafer`, `--capture-resolution`도 반복할 수 있다.
- `gt.csv` 필수 열은 `rootlot,wafer,chip,gt`다. rootlot은 5자리 문자열이며 leading zero를 보존한다. 폴더 이름에서 추측하지 않는다. 매핑과 CSV가 충돌하면 audit에 남긴다. `dataset.split.mapping` 또는 `--split-file`의 `rootlot,split`을 우선하고, 없으면 rootlot 단위로 seed 고정 60/20/20 분할한다.
- Image 평가에는 CSV의 abnormal과 normal을 사용한다. Mask 없는 abnormal도 positive다. Pixel·void 지표 및 학습은 완전히 주석된 abnormal과 confirmed normal에 한정한다. 모순되는 normal mask는 제외하고 strict에서 차단한다. Partial GT는 기본 benchmark에서 제외하며, `ignore_mask_template`이 있으면 알려진 픽셀의 TP/FP/FN을 별도로 집계한다. FPN은 별도 alarm rate와 예측 면적을 기록한다. 확인된 void-free FPN만 `fpn_confirmed_void_free: true`로 학습·평가에 포함할 수 있다.
- `equipment_map`은 lot 디렉터리에서 장비 alias로의 명시 매핑이다. Holdout은 해당 장비와 공유하는 rootlot 전체를 train/val에서 격리한다. Capture resolution은 촬영 간격(µm)이다. 장비별 holdout, resolution별 통계, native pixel 면적을 각각 기록한다.
- 실제 AD 학습·보정 이력을 알고 있으면 `dataset.provenance.<fold>`에 `ad_run_id,checkpoint_sha256,train_rootlots,calibration_rootlots`를 기입한다. 출처 미확인 결과에는 exploratory 표시가 붙는다. `require_ad_independence: true`는 출처 미확인 fold를 차단한다.

**Heatmap 검증.** `dataset.ad_output.kind`는 `heatmap_lut`, `score_png`, `raw_npy`, `binary_mask`, `visualization`을 받는다. 순수 컬러 PNG는 RGB에서 LUT와 대조한다. `colormap`에 `opencv_jet`, `matplotlib_jet`, 사용자 N×3 uint8 NPY 또는 후보 목록을 지정한다. `color_order`로 RGB/BGR 순서를 선택한다. 기본 허용 색 거리는 0이다. `tolerance`는 RGB 공간의 유클리드 거리, `max_outside_fraction`은 이를 넘는 픽셀 비율이다. 후보 동률, 동일 색상에 대응하는 여러 index, 과도한 색 오차, 명시 geometry 없는 shape 불일치는 차단한다. Audit과 manifest에 exact 비율, 거리 분포, 동률 비율, 선택 LUT를 남긴다. 색상만으로 구별할 수 없는 동일 LUT의 범례·오버레이는 생성 측의 pure-heatmap 확인이 필요하다.

`normalization`이 `unknown` 또는 `per_image_confirmed`이면 복원한 LUT index를 이미지 안의 동점 보존 rank로 바꿔 fusion에 사용한다. `--save-maps`로 저장하는 `*_lut_proxy.npy`와 `*_fusion_prior.npy`는 각각 복원 상대 점수와 fusion 입력이다. `global_confirmed`는 사용자가 전역 scale을 확인한 경우에 지정한다. 명시적인 AD threshold 재현에는 해당 scale과 `comparison`(`>` 또는 `>=`)이 필요하다. Proxy ROI는 pixel GT가 있는 validation에서만 정한다. S0의 exact/proxy 구분과 S1-proxy 표시는 결과에 남는다. 원팀 설정으로 고정 비교할 때는 `fixed_s1: {low: ..., high: ..., connectivity: 8}`을 사용할 수 있다. 원팀과의 동일성은 별도 검증 대상이다.

**Raw map과 geometry.** Capture 디렉터리 기준의 `dataset.ad_output.raw_template`로 raw NPY를 우선 탐색할 수 있다. `normalized_map_template`, `pred_mask_template`, `calibration_template`, `geometry_template`도 지원한다. 변수는 `{stem}`, `{chip}`, `{ad_model}`, `{lot_dir}`, `{wafer}`, `{capture_resolution_um}`이다. Raw는 유한한 2D float이며 기본은 high=anomalous다. `polarity: low_anomalous`는 부호를 반전해 사용하므로 threshold와 calibration은 방향 변환 후의 단위를 사용한다. 제공된 normalized map을 우선하고, 없으면 validation raw 1/99 percentile로 범위를 고정한다. Geometry JSON에는 `encoded_shape`, `native_shape`를 H,W로 지정한다. `padding`은 top,bottom,left,right, `crop_yxhw`는 native y,x,height,width다. 패딩 제거 후 crop 위치로 복원하며 외부는 0으로 채운다. Score는 bilinear, binary는 nearest 보간을 쓴다.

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

## 7. 외부 모델

| 방법 | 로컬 입력 계약 | 확인 범위 |
|---|---|---|
| S14 | `--ad-provider-config` YAML의 `checkpoint,sha256,ad_run_id`. Frozen TorchScript가 float32 `1×1×H×W` grayscale을 받아 같은 shape의 유한한 [0,1] map을 반환한다. 전처리·평활화·보정까지 export에 포함한다. | 합성 fixture에서 provider 호출, pretraining, fine-tuning 및 checkpoint 재사용. 실제 AD 모델은 사내에서 검증 필요 |
| S14 사전 export | 같은 YAML에서 `triplets` CSV 경로와 `sha256`을 지정한다. CSV 열은 `parent_id,rootlot,ad_run_id,provider_hash,image,mask,normalized_map`이며 파일은 CSV 기준이다. | Normal train parent와 provider 일치 여부 확인. Real 학습용 positive map이 없으면 synthetic-only로 표시 |
| S15 | `sam.model_type`에 `vit_b/l/h` 중 구현의 키(`vit_b`, `vit_l`, `vit_h`)를 지정하고 `--sam-checkpoint`로 로컬 가중치를 연결한다. `sam.sha256`, `sam.mask_prompt` 선택 가능 | 패키지와 prompt·좌표 복원·빈 ROI 경로 검증. 실제 checkpoint 추론 미검증 |

Provider의 기본 `output_space: fusion`은 연구에 사용한 실제 fusion scale을 요구한다. LUT 양자화 전 점수를 반환하는 모델은 `output_space: pre_lut`와 `lut_size: 256`을 지정한다. 이 경우 선형 index 내림 양자화와 설정된 rank 처리가 이어진다. 다른 양자화 규칙은 frozen wrapper에서 정확히 재현한다. SAM은 Meta Segment Anything의 고정 commit과 Apache-2.0 구현을 사용한다. 환경 파일에 패키지 버전과 실제 checkpoint checksum을 기록한다.

## 8. 검증과 보고서

합성 fixture는 기존 디렉터리에 덮어쓰지 않는다. 아래 전체 smoke 명령은 7개 가상 lot 디렉터리, 6개 rootlot, uint8/16 원본, 49개 chip, 색상 JET, CSV, optional mask, fixture 전용 frozen AD를 만든다.

```bash
python refinement/csam_void/tools/make_demo.py --out results/demo-input
python refinement/csam_void/run.py --config results/demo-input/dataset.yaml \
  --methods all --out results/demo-run --save-maps
(cd refinement/csam_void && python -m unittest discover -s tests -v)
```

SAM checkpoint가 없는 전체 smoke의 예상 결과는 S0–S14 성공, S15 blocked, 종료 코드 2다. S14의 점수는 fixture 연결 검증용이다. 기본 CPU 환경만 설치했다면 생성 시 `--without-provider`, 실행 시 `--methods classical`을 사용한다. S11–S14 CNN은 stride-1 residual backbone을 사용하며 해상도를 유지한다. `configs/default.yaml`에는 구조별 후보, threshold, FP budget, 학습 budget이 있고 `configs/smoke.yaml`은 짧은 검증용이다.

| 확인 항목 | 확인할 산출물 또는 테스트 |
|---|---|
| 데이터·좌표·AD 출처 | `manifest.csv`, `audit.csv`, `data_audit.json`, `input_fingerprints.json`, fold별 `manifest.csv`. LUT exact/inexact/동률, CSV 충돌, rootlot, PaDiM 보정과 geometry 단위 테스트 |
| Split 및 선정 | `split_audit.json`, fold별 `calibration.json`, `proxy_trials.csv`, 방법별 `trials.csv`, `params.json`, `threshold.json`. Validation FP budget·tiny recall·Dice-best 운영점을 test에 고정 |
| 정량 평가 | `summary.csv`, `results.json`, 방법별 val/test의 `metrics.json`, `per_image.csv`, `components.csv`, `curves.csv`. Exact 일대일, IoU 0.1/0.5, 1px 거리 허용을 분리. 정상 빈 mask의 Dice=1을 평균에 넣지 않음 |
| 크기·편차·비용 | 1/2–4/5–9/10–25/26+ px bin, rootlot/equipment/resolution, bootstrap CI, ROI coverage. 처리 시간은 warmup 후 native 단일 이미지의 median/p95. 입력 decode+feature+refine, feature+refine, feature cache가 따뜻한 method 시간을 표시. AD 실행 시간은 제외 |
| 시각 비교 | `index.html`과 fold별 `report.html`. 동일 test chip의 GT·원본 heatmap·prior·mask·TP/FP/FN, S0/S1 대비 유실·신규·FP 증감. 결함 mask가 없는 chip에는 GT 미주석 표시 |
| 실패 격리·재현 | `run_status.json`, `run.log`, `environment.json`, 학습 history와 checkpoint. Strict/partial, test GT 교란, 재실행, frozen-run, fingerprint 변경을 integration test로 확인 |

Case gallery용 이미지와 수치 파일을 유지하면 다음 명령으로 HTML을 다시 생성할 수 있다.

```bash
(cd refinement/csam_void && python -m refinement.reporting /local/results/refine01)
```

실제 데이터, 실행 결과와 로그에는 이미지·절대 경로·식별 정보가 들어간다. 내부 저장소나 승인된 로컬 output에 보관한다. 공개 버전에는 소스·예시 설정·합성 생성기·테스트만 포함한다.
