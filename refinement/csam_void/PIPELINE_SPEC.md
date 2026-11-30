# CSAM Void Refinement — Pipeline Implementation Specification

> Codex 구현용 명세. 기존 [연구 계획](README.md)의 S0–S15를 동일 조건에서 자동 실행·평가하는 것이 목적이다. 아래 CLI, 파일 구조 및 알고리즘 설정은 구현 요구사항/초기 실험값이며 아직 구현 또는 성능 검증된 것이 아니다.

## 1. 범위 및 완료 조건

- 작업 범위는 `refinement/csam_void/`로 제한한다. 기존 `anomaly-detection/` 모델 학습, 후처리, 의존성은 변경하지 않는다. AD는 외부 frozen provider 또는 미리 생성한 map으로 취급한다.
- 하나의 CLI 명령으로 데이터 감사 → 공통 split/feature → 각 방법 학습(필요 시) → validation parameter/threshold 선택 → 독립 test 추론·평가 → HTML 비교 리포트를 생성한다.
- S0–S15를 registry에 모두 실제 구현한다. 단일 방법 실행, 그룹 실행, 전체 실행을 동일 entry point로 지원한다. 서로 다른 방법을 동일 함수의 별칭으로 구현하거나 임의 예측으로 대체하지 않는다.
- 원본 pixel grid를 유지한다. 단일 픽셀 결함 제거, 이미지별 min-max 정규화, 이미지-level AD 판정에 따른 강제 mask 삭제를 기본으로 적용하지 않는다.
- 비교는 동일 입력 AD 버전, 동일 이미지/GT, 동일 split, 동일 평가 정의에서 수행한다. 결과 없이 SOTA라고 주장하지 않는다.
- 사내 이미지, 실제 장비/lot ID, raw map, checkpoint, 로그 및 결과는 승인된 내부 환경에만 보관한다. 공개 저장소에는 소스, 문서, 설정 예시, 무작위 합성 테스트만 포함한다.

## 2. 디렉터리 및 CLI

```text
refinement/csam_void/
  README.md
  PIPELINE_SPEC.md
  .gitignore
  requirements.txt              # 기본 CPU 영상처리/평가
  requirements-learning.txt     # PyTorch, LightGBM 등 추가
  requirements-sam.txt          # 고정한 SAM 버전의 선택 환경
  run.py                        # 단일 CLI
  configs/
    default.yaml                # 전체 방법, validation grid, 평가 기준
    smoke.yaml                  # 작은 합성 데이터 및 최소 학습
  refinement/
    data.py                     # manifest/adapter/audit/splits
    features.py                 # 정렬/공통 feature/calibration/cache
    registry.py                 # S0–S15 factory, dependency requirements
    methods/                    # 영상처리, graph, ML, CNN, synthetic, SAM
    runner.py                   # 학습/탐색/추론/실패 격리
    metrics.py                  # pixel/component/image/ROI/latency
    reporting.py                # HTML/CSV/JSON
    providers.py                # optional frozen AD inference contract
  tools/
    prepare_ad_manifest.py      # 기존 AD 출력 / root 탐색 → 공통 manifest
    make_demo.py                # 공개 가능한 deterministic synthetic fixture
  tests/
```

루트에서 실행하는 목표 명령(구현 후 동작해야 함):

```bash
python refinement/csam_void/run.py --manifest /data/refinement.csv --config refinement/csam_void/configs/default.yaml --methods all --protocol both --out /results/refine01 --device auto --seed 42
```

- `--methods all|classical|learning|S0,S1,S2,...`: all=S0–S15, classical=S0–S9, learning=S10–S15. 목록/중복/미등록 ID 검사.
- `--protocol pooled|holdout|both`, `--holdout-equipment`(선택), `--device cpu|cuda|auto`, `--seed`, `--jobs`, `--save-maps`, `--strict`(기본 true; `--allow-partial`로 완화), `--resume`(입력/config fingerprint 일치 시만).
- `--ad-provider-config`(S14), `--sam-checkpoint`(S15), `--preflight-only` 지원. YAML 기본값 < 명시 config < CLI override. 최종 resolved config 저장.
- 새 output 경로 사용. resume 외 덮어쓰기 금지. 진행률, 단계별 소요 시간, 방법/seed/fold 로그 제공. 독립 방법이므로 S14 실패가 S0 결과를 무효화하지는 않는다.
- 종료 코드: 0=요청한 모든 fold/method 성공, 2=하나 이상 failed/blocked/skipped(allow-partial이어도 불완전 실행 표시), 1=공통 입력 오류/치명적 실패. strict이면 필수 입력/의존성 누락을 preflight에서 보고하고 종료한다. partial이면 나머지 실행하고 누락을 리포트한다.

## 3. 입력 데이터와 AD 연결

### 3.1 공통 manifest (UTF-8 CSV)

| 열 | 의미 |
|---|---|
| sample_id | 고유하고 안정적인 ID, 파일명에 안전한 문자열 |
| image | 원본 grayscale 경로, uint8/uint16 PNG/TIFF |
| mask | binary GT 경로; 정상만 빈 값 허용, unlabeled는 미확정 |
| label | 0 정상, 1 결함, -1 unlabeled(train only) |
| split | train / val / test |
| equipment, lot | 장비 및 전체 장비에 걸쳐 유일한 root lot 그룹 |
| wafer | optional 문자열; leading zero 보존 |
| anomaly_map | native H×W float NPY (raw 권장); §3.3에서 확인된 score PNG는 adapter로 변환. mask-only 입력은 비워두고 method별 preflight |
| normalized_map | optional AD 정규화 NPY |
| pred_mask | optional AD binary mask, 원본 좌표계 |
| ad_run_id | AD 모델/weight/preprocessing/calibration 식별 |
| fold_id | pooled 또는 holdout 식별; fold별 map/calibration 별도 사용 |
| calibration | optional AD calibration JSON 경로 |
| geometry | optional 원본 복원 metadata JSON; non-native map이면 필수 |

- 모든 파일 경로는 manifest 기준 상대 또는 절대 경로. `sample_id,fold_id,ad_run_id`를 키로 사용하고 동일 fold 안 중복 금지. 동일 image/GT hash와 metadata 일치 검사. 서로 다른 AD run의 map을 한 비교에 섞지 않는다.
- 이미지 H,W는 실제 shape를 읽고 유지한다. RGB, NaN/Inf, 잘못된 dtype/shape, 잘못된 GT/label, duplicate, lot leakage는 fail. 정수 intensity는 dtype 최대값으로 나누어 float32 [0,1]로 변환하고 raw 보존.
- map은 float32, high=anomalous. native가 아니면 명시된 resize/crop/padding 역변환을 적용한다. bilinear continuous map, nearest binary mask. 좌표/방향 자동 추정·transpose 금지. map provenance(원본 shape, 변환, smoothing, checkpoint hash, AD 학습/보정 split)를 기록한다.
- GT와 pred_mask는 0/1 bool로 통일. positive GT 없으면 평가 불가(실패), label=-1은 normal GT로 취급하지 않는다. 추론 전용 무라벨 입력은 별도 predict 모드에서만 허용하며 metric N/A.
- fold별 AD model이 해당 test/holdout을 학습·보정에 사용하지 않았는지 확인한다. 출처 미확인 map은 exploratory로 명시하고 엄격한 일반화 비교에서 제외한다.

### 3.2 현재 저장소와 호환 (실제 코드 확인 사항)

기존 `anomaly-detection/csam_void/run.py`의 `load_manifest`, `save_eval`, `score_processing.py`를 참고한다. 기존 manifest 필수 열은 image, mask, label, split, equipment, lot이며 wafer 선택. 기존 ID는 CSV 물리적 행 번호(헤더 다음 행부터 2)이고 `scores.csv`에 id/image/equipment/lot/label/score/prediction/raw_score/wafer/native_map_max가 기록된다.

- AD 실행 시 `--save-raw-maps` 필요. 각 experiment의 val/test에 `<id>.npy`(native raw), `<id>_normalized.npy`, scores.csv 및 panel PNG가 생성된다. 상위 experiment에는 threshold.json, protocol에는 split_audit.json이 있다. PNG heatmap에서 score/mask 역추출하지 않는다.
- 기존 저장소 AD export에 한하여 S0/ROI용 pred_mask 파일이 없으면 기존 normalized map > 0.5 (strict >)로 복원. raw만 있으면 AD threshold.json의 pixel_threshold/min/max를 이용해 기존 `normalize_scores`와 동일 복원(동일 범위일 때 > threshold → 1, == → 0.5, < → 0); 재현 테스트 필수. `scores.csv.prediction`은 image label이므로 pixel mask로 사용 금지.
- 기존 AD export는 val/test만 제공한다. S10/S12/S13/S14의 train map 및 S14 synthetic map은 별도 export/provider가 필요하다. train map을 val/test로 대체하거나 GT를 blur해 실제 AD map이라고 속이지 않는다. S11은 image-only라 train AD map 불필요.
- adapter는 기존 manifest와 split_audit/scores를 ID와 실제 image path로 교차 확인하고 경로가 옮겨졌다면 명시적인 root mapping을 사용한다. 행 순서나 stem만으로 조인하지 않는다. 기존 AD 코드를 수정하지 않고 adapter/provider를 새 과제 안에 둔다.
- 외부 팀의 디렉터리 구조는 §3.3에 확인된 형태로 지원한다. proc PNG는 사용자가 anomaly-map heatmap이라고 설명했다. 다만 grayscale score 저장인지 컬러 시각화인지, LUT/normalization/threshold/geometry는 미확정이다. 이미 생성된 map을 쓰는 offline 경로가 기본이다.

### 3.3 현재 실데이터 폴더 구조 (우선 지원할 입력 방식)

사용자가 제공한 경로 구조를 일반화했다. 공개 저장소에는 실제 lot명 등 내부 식별자를 기록하지 않는다.

```text
<data-root>/
  <lot>/
    <wafer>/
      <group>/
        target/
          chip_X188_Y204.png                 # original
        results_<ad-model>/
          images/target/proc/
            chip_X188_Y204.png               # AD anomaly-map heatmap PNG
        review/masks/
          chip_X188_Y204.png                 # GT mask for reviewed abnormal chip
```

- `<lot>/<wafer>/<group>`은 디렉터리 계층 그대로 보존한다. group의 의미(설비 ID인지, 검사 조건/기타 ID인지)는 확인 전 단정하지 않는다. wafer와 chip 좌표는 문자열로도 보존하고 좌표를 array index로 사용하지 않는다.
- 사용자가 root와 AD model명(디렉터리의 `results_` 뒤 전체 문자열)만 지정하면 자동 탐색 및 manifest 생성이 가능해야 한다. 단, 입력 해석에 필요한 AD output kind, GT review coverage, split/equipment metadata는 CLI/config 또는 명시 metadata 파일에서 제공한다.
- `--data-root`와 `--manifest`는 상호 배타적 입력 방식이며 root 모드에서 `--ad-model` 필수. optional `--lot`, `--wafer`, `--group` 필터(복수 선택 가능). pathlib로 Windows 및 Linux 절대/상대 경로와 공백을 처리한다.
- 원본 `target/chip_X*_Y*.png`을 canonical sample 목록으로 삼는다. 동일 <lot>/<wafer>/<group> 하위의 선택된 results 폴더 및 review/masks에서 **동일 파일명**으로 매칭한다. 키는 (lot, wafer, group, chip filename), sample_id는 이 키의 안정적이고 충돌 없는 안전 문자열/hash. chip 파일명만으로 전체 root에서 조인하지 않는다. 동일 좌표가 다른 wafer/lot에 반복될 수 있다. 모델명이 다른 결과 폴더는 한 실행에 섞지 않는다.
- 정상/불량 GT를 발견한 목록으로만 샘플을 선정하지 말고 original 전체를 탐색한다. AD 미존재, GT orphan, AD orphan, shape mismatch, 중복, 손상 파일, 빈 mask, review 폴더 누락, 선택 결과 폴더 누락은 유형별로 audit.csv에 기록한다. AD 결과 미존재를 all-zero map이나 정상 판정으로 바꾸지 않는다. strict/partial 규칙에 따라 명시적으로 차단/제외하며 평가 대상 수를 표시한다.

**AD heatmap PNG 해석 및 fallback**

`proc`의 PNG는 사용자가 설명한 chip별 anomaly-map heatmap이다. 실제 파일과 생성 코드를 보지 않았으므로 단일 채널 score PNG인지, RGB colormap 렌더링인지, 원본과 합성된 overlay인지 및 score range/threshold는 미확정이다. 파일 확장자, 채널 수, 유일값 개수만으로 의미를 단정하지 않는다. Raw/normalized NPY 우선, 명시 encoding의 score PNG 차선, 아래 검증된 LUT proxy는 최후 대안으로 지원한다.

| 명시된 output kind | 입력 처리 |
|---|---|
| score_png | 단일 채널 uint8/uint16 등 명시 encoding을 사용. 원래 score와의 mapping, dtype/range, polarity, normalization 및 AD threshold를 기록하고 float32로 변환. 단순 /255 또는 /65535는 해당 encoding이 확인된 경우만 적용. 양자화된 PNG를 lossless raw float map이라고 부르지 않는다. |
| binary_mask | 명시된 foreground 값/encoding에 따라 bool pred_mask로 로드. S0~S5 등 mask ROI 기반 방법 지원. 연속형 score가 필요한 방법은 별도 map 없으면 blocked; binary prior ablation은 별도 variant로 명시. |
| heatmap_lut | 순수 컬러 heatmap이고 생성 LUT, 색상 순서, score→LUT index mapping 및 geometry가 명시된 경우에만 opt-in 근사 score 복원. LUT 최근접 색상 대응, 색상 거리/동률 audit, 복원 가능한 해상도와 양자화 오차 기록. raw score와 구분한 proxy 실험. |
| visualization / unknown | LUT/normalization 미확인 컬러 heatmap, overlay, panel 등은 정량 anomaly map으로 변환하지 않는다. AD 담당자로부터 raw/normalized score 또는 pred_mask export 요청. |

- `--ad-output-kind score_png|binary_mask|heatmap_lut|visualization`, score/mask encoding, `--ad-threshold`(값/스케일/비교연산 명시) 또는 calibration 파일, 별도 score/pred_mask 상대 경로 template을 config로 지원한다. `proc`에 두 종류가 모두 있다고 가정하지 않는다.
- LUT proxy는 RGB/BGR 순서를 명시하고 생성 colormap 전체 table을 사용한다. 원본 LUT와 일치하지 않는 색상, 비단사 LUT로 인한 모호한 index, overlay/legend/panel, interpolation으로 혼합된 색상을 검출하여 audit하고 허용 오차 밖이면 차단한다. 이미지별 자동 min-max가 적용된 heatmap은 이미지 간 score가 비교 가능하지 않으므로 전역 score threshold 및 calibration 실험의 기본 입력으로 사용 금지; 해당 proxy 연구는 별도 결과로만 취급한다. 원본 AD score가 있을 때는 proxy 오차 및 mask 일치도를 검증한다. heatmap을 grayscale로 단순 변환하거나 RGB의 R 채널을 score로 간주하지 않는다.
- AD threshold 또는 명시 pred_mask가 없으면 S0 및 ROI baseline은 blocked. Validation에서 새 threshold를 fit하는 경우 기존 AD baseline이 아니라 별도 proxy로 기록한다. S6/S7/S8/S9/S10/S12/S13/S14/S15 등 각 방법의 실제 continuous map 필요 여부를 registry에 명시한다. S11은 original-only. 모든 방법을 무조건 실행 가능하다고 주장하지 않는다.
- 원본/AD/GT는 native H×W 일치 필수. 불일치 시 확인된 geometry metadata가 있어야 복원한다. GT와 binary mask는 nearest, continuous map은 bilinear; 이미지 방향/transpose 추정 금지.

**GT 및 split 정책**

- review/masks에 대응되는 nonempty GT mask가 있으면 reviewed abnormal(label=1). GT mask의 foreground encoding은 명시(예: 0=background, 255=void). 빈 파일/빈 mask는 review metadata와 모순되는지 검사한다.
- GT mask가 없다는 사실만으로 normal(label=0)이라고 판단하지 않는다. 사용자가 해당 dataset 전체 review가 완료되어 mask 없는 칩은 정상임을 확인하면 `--missing-mask-policy normal` 사용 가능. 기본 `unknown`은 label=-1, 정상 평가 및 supervised loss에서 제외. 별도 review status CSV로 confirmed normal/abnormal/unreviewed 지정 지원. 미확정 칩의 임의 zero GT 생성 금지.
- `--split-file`로 lot별 train/val/test와 equipment mapping 제공 가능. group이 equipment라는 확인 또는 별도 mapping 없이는 equipment holdout blocked. split이 없는 경우 명시 `--generate-split`로 root lot 단위 deterministic group split을 생성하고 class/size/lot 분포 audit; 비율 초기 후보 60/20/20, seed 고정. 같은 root lot을 wafer/group 단위로 나누지 않는다. 충분한 lot과 양/음성 class가 없으면 blocked; 이미 AD 학습에 사용된 lot은 독립 test로 간주하지 않는다.
- 생성된 manifest와 review/split/AD provenance는 output 경로에 저장하고 기존 입력 디렉터리는 수정하지 않는다. 다음 실행부터 manifest 재사용 가능. 비교 대상 방법은 공통 평가 sample 집합 사용, 결측에 의한 방법별 임의 subset 비교 금지. unreviewed 제외 내역은 audit에 별도 저장한다.

Windows 예시 (실제 경로/모델명/threshold는 내부 환경에서 지정; score_png encoding이 확인된 경우의 명령):

```powershell
python refinement/csam_void/run.py --data-root "D:/data" --ad-model "MODEL_NAME" --ad-output-kind score_png --split-file "D:/metadata/splits.csv" --config refinement/csam_void/configs/default.yaml --methods all --protocol pooled --out "D:/results/refine01" --preflight-only
```

위 명령은 score PNG encoding이 확인된 경우의 예시이며 현재 proc에 적용할 수 있다는 의미가 아니다. 컬러 heatmap으로 확인되면 LUT 및 normalization metadata를 확보해 heatmap_lut 모드를 명시적으로 선택하거나 raw score export를 요청한다. preflight가 성공하고 필요한 checkpoint/provider까지 준비되면 `--preflight-only`를 제거하여 실행한다. Root adapter의 dry run 및 fixture 테스트에 동일 chip filename의 다른 wafer, 다중 AD model, missing GT의 unknown/confirmed-normal 분기, missing AD, orphan, 8/16-bit score/mask, 잘못된 PNG kind, LUT exact/inexact/tie 및 overlay rejection, per-image normalization 검출/제한, Windows 경로 및 split leakage를 포함한다.

## 4. Split 및 공통 처리

1. Manifest audit, class/size/equipment/lot 분포 및 map alignment 확인.
2. Pooled는 고정 split 사용. Equipment holdout은 해당 장비의 test만 평가하고 해당 장비와 그 장비에 연결된 모든 root lot을 train/val에서 제외한다. 여러 장비에서 같은 lot을 공유하면 group 단위로 격리한다. 클래스 부족은 fold blocked로 보고. 기존 AD fold와 실제 split의 적합성을 확인하고 불일치 시 재생성 요구.
3. Feature cache는 image/map hash, geometry, config, fold/calibration hash로 키 구성. mask는 feature 생성에 전달하지 않는다. train 또는 val에서 fit한 변환만 test에 apply한다.
4. AD raw score와 normalized score를 둘 다 보존. fusion용 score는 train normal 기반 robust scaling 또는 validation calibration 중 설정된 방식으로 변환. 기본은 제공된 AD normalized map; 없음이면 validation empirical quantile/robust scale을 fit하고 고정한다. 이미지마다 min-max 금지. constant map/zero MAD 처리 및 epsilon 고정. 보정 방식 비교는 별도 ablation.
5. 공통 특징: I, A, local median/robust MAD z, positive residual, white top-hat, scale-normalized positive LoG/DoG. 각 feature는 native grid에서 계산. mirror/reflect 경계, finite float32. window 3/5/7 및 큰 결함용 11(초기 후보), top-hat disk radius 1/2/3/5, LoG sigma 0.5/0.8/1.2/2/3.5 pixel. 크기 구간은 GT 분포를 보고 train에서만 조정한다.
6. ROI는 pred_mask에서 생성. ROI 없음이면 빈 ROI 반환(S1–S5), 확장은 native disk radius 0/1/2/4 후보. ROI 밖은 hard 방식에서 false. ROI 내부 주변 contrast 계산은 crop 경계의 가짜 구조 방지를 위해 full image에서 먼저 계산한다.
7. 모델 입력은 `Sample(image, anomaly_map, normalized_map, pred_mask, metadata)`와 별도로 학습용 GT. method API: `fit(train, val, config, context)`, `predict(sample, context) -> Prediction(score_map, binary_mask, diagnostics)`. threshold/구조 parameter 선택은 runner validation 단계; predict에 GT 금지. fit에 사용 가능한 split을 명시하고 저장된 모델/threshold로 test 추론 가능해야 한다.

## 5. 방법별 구현 계약

다음 수치는 논문 재현값이 아니라 초기 search 후보. 모든 방법은 명확한 algorithm, output score semantics 및 final mask rule을 설정에 기록한다. Hysteresis는 low 이상 connected component 중 high 이상 seed가 있는 component만 유지(8-connectivity 기본, 4 비교; high>=low). Hysteresis/graph처럼 mask가 non-monotone하거나 구조적으로 threshold가 여러 개인 방법의 operating point는 validation에서 전체 후보 mask를 평가한다.

| ID | 구현 및 탐색 | 필요한 데이터/비고 |
|---|---|---|
| S0 | 제공 pred_mask 그대로; 없으면 확인된 AD calibration으로 §3.2/3.3에 따라 복원. score는 사용 가능한 AD native map(없으면 binary, 명시) | AD baseline; 원래 threshold 변경 금지. 별도 sweep은 진단용 |
| S1 | AD pred_mask ROI + 원본 intensity hysteresis; low/high validation grid | 기존 팀 baseline 구현·threshold/대상 score를 확인하면 그대로 재현. 확인 전에는 S1-proxy 표시, 기존과 동일하다고 주장 금지 |
| S2 | S1 + ROI dilation; radius 0/1/2/4 | radius 0에서 S1과 일치 |
| S3 | hard/expanded ROI 내 robust local contrast Z=(I-local median)/(1.4826*MAD+eps), adaptive hysteresis | window, eps floor, low/high, ROI 확장; 큰 결함용 multi-window max 비교 |
| S4 | multi-scale white top-hat = I-opening(I,disk); scale별 train/val 고정 보정 후 max; ROI 내 hysteresis | radius, threshold; 큰 결함 대응 scale 포함 |
| S5 | scale-normalized -sigma² LoG(밝은 blob 양수) 또는 DoG local maxima seed, contrast 기반 region growing | sigma, seed threshold, growth threshold, ROI; response mask 자체를 GT로 취급 금지 |
| S6 | 원본 I를 guide로 하는 A의 guided filter, score threshold | radius 1/2/4, eps 1e-4/1e-3/1e-2 (I in [0,1]); constant guide 안전 |
| S7 | seeded Random Walker, foreground=높은 A와 contrast, background=낮은 A/contrast 또는 명시 ROI 외부; unlabeled는 미확정 | beta, seed threshold, 4/8 graph 명시; foreground seed 없으면 empty, background 없으면 보수적 fallback 또는 blocked 기록 |
| S8 | binary Graph Cut/min-cut: unary = -log(p), -log(1-p) (calibrated fused score), pairwise lambda*exp(-beta*(I_p-I_q)^2); foreground/background seed optional | lambda 0 포함, beta/seed/4-neighbor 비교; single pixel 과평활화 점검 |
| S9 | full-image soft prior weighted fusion A/Z/Top-hat/LoG; nonnegative weights sum 1, hysteresis 또는 single threshold | A-only/image-feature-only 포함, hard/expanded/soft ROI ablation; default weights .4/.3/.2/.1은 탐색 초기값 |
| S10 | LightGBM binary pixel classifier, feature I/A/Z/Top-hat/LoG + local statistics; train-only pixel sampling & class weights | labeled train maps 필수; hard negatives 포함; val early stopping/calibration, 모든 test pixel 추론 |
| S11 | full-resolution image-only CNN | labeled train; S12/S13과 동일 backbone, loss, 학습 budget, seed |
| S12 | S11에 A channel 추가 | labeled train maps; AD 기여도 |
| S13 | S12에 Z/Top-hat/LoG channel 추가 | labeled train maps; feature 기여도 |
| S14 | 정상 train 이미지에 synthetic void 및 GT 생성 → frozen AD provider로 map 추론 → S12/13 pretrain → 가능하면 real labeled train fine-tune | 실제 provider/checkpoint 또는 동일 조건에서 사전 export한 synthetic triplet 필수; real GT 없으면 synthetic-only 별도 태그, fine-tune 미완료 표시 |
| S15 | 고정 SAM checkpoint/구현에 ROI box, A local max positive point, 주변 negative point, 선택 mask prompt 전달. ROI별 후보 mask 중 GT 없이 model confidence 등 사전 고정 규칙으로 선택하고 합집합 | checkpoint/local 경로 필수, native mask inverse transform nearest. no prompt→empty. SAM2 등 대안은 별도 ID로 기록; 원본과 다른 해상도에서 평가 금지 |

S11–S14 공통 CNN 초기 설계: 3×3 stride-1 conv, residual blocks, dilation 1/2/4, hidden 16/32/64 후보, downsampling 없음, 1-channel logits. 기본 hidden=32, 4 residual blocks, weighted BCE + soft Dice(정상 mask에서도 수치 안정), AdamW, lr=1e-3, batch=8, epochs=30, patience=5, train-only class weight cap 설정. Focal/Tversky 및 gradient loss는 후속 ablation. train/val loss/metric, best checkpoint, seed, parameter count, 학습/추론 비용 저장. 모델 간 pretrained weight 공유 금지(통제된 동일 초기화만 허용).

S14 합성: 1px/tiny/large 불규칙 밝은 결함, contrast/PSF blur/배경 변화, 정상 밝은 구조를 hard negative로 포함. GT는 명시한 합성 지원 영역으로 생성하고 blur tail과 label 정책 기록. 실제 정상 train 이미지에만 삽입. 합성 파생본은 원본 root lot을 상속하며 val/test 원본 사용 금지. 합성 seed, 생성 parameter, parent ID, provider hash 저장. synthetic smoke용 가짜 map provider는 fixture 전용으로 표시하고 실데이터 pipeline에서는 허용하지 않는다.

## 6. Validation 탐색 및 모델 선정

- default YAML에서 모든 후보와 search budget을 명시한다. 공통 seed 42, 추가 안정성 확인 seed 1/2/3 선택 가능. 단일 threshold 후보: normalized [0,1]에서 0.05~0.95 step .05, all-negative/all-positive endpoint 포함. raw/local response는 validation quantile 후보(예: 50/75/90/95/97/99/99.5 percentile)에서 도출. Hysteresis low/high ordered pair 사용. score tie는 함께 처리한다.
- 전체 Cartesian product 폭증 방지: 방법별 구조 후보에 최대 50개 deterministic grid/random trial(설정 가능); 각 구조에 threshold sweep. CNN은 별도 제한된 학습 trial(기본 3) 후 best val checkpoint. 모든 후보, seed, 선택 기준, 실패 이유 및 비용 저장. test로 탐색 budget 조정 금지.
- 운영점 기본 후보: validation FP components/image <= 0.1, 0.5, 1.0 및 tiny recall 목표 0.90(예시 연구값, 양산 합의 필요). 사용자 선택 budget에서 1px+2–4px recall을 우선하고 전체 void recall, Dice, 낮은 FP 순으로 tie-break; tiny GT 없으면 전체 recall fallback 명시. 만족 불가이면 infeasible 상태와 가장 가까운 후보를 별도로 보고. unconstrained Dice-best도 별도 operating point. 고정 S0와 S1 baseline은 그대로 비교하고 sweep 결과와 구분.
- train 학습, val early stopping/calibration/threshold, test 최종 평가만. validation 재사용에 따른 과적합 가능성을 기록하고 필요시 group nested split. test 지표로 best method를 선정하지 않는다.
- Recall@fixed FP: validation에서 정한 각 FP budget의 운영점을 test에 적용하고 실제 달성 FP 및 recall을 함께 표시. test 자체 sweep 곡선은 진단용이며 운영점으로 사용 금지.

## 7. 평가 정의

동일 native grid, 동일 split, 동일 연결성(8 기본). 정상 이미지 빈 mask에서 Dice/IoU=1로 평균을 부풀리지 않는다. micro pooled counts, defect-only per-image macro, group/equipment별 값을 분리. undefined는 null/N/A와 denominator 기록.

| 지표 | 정의 |
|---|---|
| ROI coverage | GT∩ROI / GT pixels; GT component hit coverage(별도), ROI area/image 및 normal ROI 비율; empty GT는 coverage N/A |
| Void-level recall/precision/F1 | GT/Pred 8-connected components의 일대일 최대 cardinality overlap matching, 동률 최대 IoU; TP=matched, FN/FP=unmatched. exact overlap >0 및 IoU threshold(.1/.5 선택) 각각 보고 |
| Tolerant recall | GT/Pred 최소 pixel 거리 <=1 native px의 별도 일대일 matching; exact와 혼합 금지 |
| FP components/image | unmatched predicted components / 평가 이미지 수; normal-only와 defective-only 별도 |
| Normal image FPR | 정상 이미지 중 refined mask가 nonempty인 비율; 기존 AD image pred_label FPR은 별도 열 |
| Pixel precision/recall/Dice/IoU | pooled TP/FP/FN counts, GT 밖 FP pixels 및 background FPR 추가 |
| Pixel AP/AUROC/AUPRO | continuous score 기반. score가 binary인 경우 명시, raw rank가 무의미한 방식은 N/A. AUPRO FPR 0~0.30 정규화, component equal weight, tie/endpoint 보간 |
| Area error | 이미지별 total predicted vs GT pixel count의 MAE/bias + matched component area MAE/bias, missed/spurious 별도 집계 |
| Centroid error | matched component 중심 거리(px), 평균/median/p95 및 matched 수 |
| Latency | load 제외/포함 구분; feature+refine end-to-end 및 method-only median/p95, warmup 후 측정, CUDA sync, HW/threads/batch 기록; AD inference 제외 또는 별도 |

- GT component area bins: 1, 2–4, 5–9, 10–25, >=26 px (초기값). 각 bin GT count, TP, FN, recall 및 matched IoU/area error; unmatched pred는 별도 predicted-size FP bins. pooled/equipment/lot별 결과, worst equipment 및 sample count.
- 동일 GT component 기준 S0/S1 대비 retained/lost/newly detected/both missed. FP 감소/증가, merge/split 사례를 별도 기록. hard ROI의 pixel recall은 coverage를 넘지 않는지 자동 검증.
- 표본 수가 허용하면 root lot 단위 bootstrap CI(기본 1000, seed 고정)를 제공하고 부족하면 N/A. pixel 독립 bootstrap 금지.

## 8. 산출물 및 HTML 비교 리포트

```text
<out>/
  config.json / environment.json / data_audit.json / split_audit.json
  input_fingerprints.json / run_status.json / run.log
  summary.csv / results.json / selected.json / index.html
  <fold>/
    report.html / roi_coverage.csv / comparison.csv
    <method>/
      status.json / params.json / trials.csv / threshold.json
      checkpoint.* / history.csv           # 학습형만
      val/metrics.json / test/metrics.json
      val/per_image.csv / test/per_image.csv
      val/components.csv / test/components.csv
      val/curves.csv / test/curves.csv
      test/panels/<sample_id>.png
      test/maps/<sample_id>_score.npy       # --save-maps
      test/maps/<sample_id>_mask.png         # --save-maps
```

- summary row 단위=fold/method/split/operating point/seed. status ok/failed/blocked/skipped + reason. 요청한 모든 조합을 표에 남긴다. JSON NaN 금지(null), CSV undefined 빈 칸, HTML N/A. checkpoint는 사용한 방식/parameter를 재현할 수 있어야 한다.
- index.html은 외부 CDN/서버 없이 로컬 브라우저에서 열 수 있게 구성. val/test 전환, method/fold/equipment/size/operating-point 필터, baseline delta, Dice vs FP 및 recall vs FP, size별 recall/ROI coverage, runtime 비교, status/error 및 validation 선정 기준. 표/그래프의 sample count와 split 표기.
- 정성 비교: 동일 이미지 행에 Original | GT | AD map | AD mask/ROI | S1 mask | 후보 score/mask | TP/FP/FN overlay. 원본 nearest-neighbor 정수 확대, 공통 AD heatmap range, score 범례 명시. 1px 결함 확인 가능하도록 확대. 개선/악화/유실/신규/normal FP/large void/holdout 대표 사례와 총 개수, deterministic sample selection. 모든 method에 동일 사례를 보여주는 gallery.
- 테스트 이미지 선택은 리포트용이며 모델 선정과 분리. 데이터/리포트는 외부 공개 금지; 결과 폴더 gitignore와 CI artifact 제한. 보고서는 수치 파일에서 재생성 가능.

## 9. 의존성·테스트 및 구현 순서

- Python 3.11 CPU 기본 제안. NumPy/SciPy/scikit-image/scikit-learn/Pillow/OpenCV/PyYAML/tqdm, Graph Cut용 PyMaxflow 등 실제 import에 맞춰 독립 requirements에 호환 버전 고정. LightGBM/PyTorch와 SAM은 optional 환경으로 분리하고 자동 설치/다운로드 금지. SAM 버전·라이선스·checkpoint checksum 기록. AGENTS.md 준수: isolated pip install, pip check, smoke test; 기존 AD 환경 변경 금지.
- Unit: dtype/shape/transpose/padding, nonfinite/constant maps, empty ROI/GT, single pixel, hysteresis seed/connectivity/ties, ROI dilation monotonic coverage, S0 >0.5 복원 및 degenerate calibration, top-hat/LoG bright blob, graph seed/energy, soft weights, one-to-one matching(merge/split/adjacent), metric oracle, root lot leakage, test GT 미전달, threshold freeze, reproducibility, resume fingerprint, dependency failure.
- Synthetic integration: 독립 train/val/test 및 여러 장비·공유 root lot, tiny/large void, 정상 밝은 FPN, 위치 어긋난 map, empty ROI, uint8/uint16, native orientation fixtures. S0–S9 CPU smoke 전체 및 S10–S13 최소 학습. S14 fixture provider로 wiring 검증하되 실제 frozen AD provider로 별도 integration 필요. S15 local checkpoint로 integration; 없으면 blocked 명시. 모든 방법의 output H×W, finite score, binary mask, metrics/리포트 파일 및 exit code 확인. 실제 AD export adapter fixture도 포함.
- E2E: all 명령이 S0–S15를 빠짐없이 등록/실행하고, 의도된 오류에서 strict/partial 동작이 일치하는지 검증. JSON/CSV/HTML 수치 cross-check, broken links 검사, 동일 seed 재실행 비교. CI는 synthetic fixture만 사용; heavyweight checkpoint 검증은 별도 실행 안내. refinement 전용 CI 추가는 허용하되 기존 AD workflow 변경 금지.
- 구현 순서: (1) I/O, audit, adapter, metrics, registry/runner/report (2) S0–S9 (3) S10–S13 (4) S14 provider + S15 SAM (5) end-to-end tests/docs. 단계마다 test 실행하고 실패를 수정한 후 다음 단계로 이동.
- 최종 전달: 변경 파일, setup/run commands, dependency check/test 로그, all-run 결과, 구현한 method별 status, 외부 입력 blocker 목록. 설치하지 못한 의존성, 실행하지 못한 방법, 실제 데이터 미검증을 완료로 표시하지 않는다.

## 10. 실데이터 실행 전 확보할 사항 (사용자/AD 담당자)

- 기존 ROI + Hysteresis 원본 코드/설정 및 적용 대상 score, connectivity, 비교 연산.
- §3.3 root 구조 및 proc PNG가 chip별 anomaly-map heatmap이라는 사용자 설명은 확인됨. 실제 PNG encoding/LUT/normalization/threshold, 별도 score/pred_mask 경로, review 완료 범위(마스크 없는 칩이 정상인지), group 폴더 의미/설비 mapping, lot split, GT 수량과 크기 분포 및 정밀 mask 품질은 추가 확인 필요.
- Frozen AD 모델 버전 및 fold별 train/val/test anomaly map, pred mask 또는 calibration, 좌표 복원 방식. train export 및 합성 이미지 추론 provider/checkpoint 접근 여부.
- SAM checkpoint/사용 허가 및 실행 환경(CPU/GPU, 오프라인 여부), 목표 FP budget/최소 recall/허용 latency.
- 미확인 항목은 config placeholder 및 명시적 blocked 이유로 관리한다. 사용자에게 확인하기 전 사내 경로나 데이터 수치를 임의로 생성하지 않는다.

**현재 상태:** 명세 작성 완료. 코드·설치·테스트·실데이터 실행은 Codex 구현 단계의 작업이다. 모든 수치/CLI/디렉터리 설계는 별도 명시가 없으면 제안한 초기값이며 생산 승인값이 아니다.
