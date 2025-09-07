# FocusScore — Realtime Focus Monitor 

이 문서는 기존 README를 실제 동작과 일치하도록 보완/정리한 버전입니다. **Python 3.10+ (권장 3.11)**, Windows 기준으로 작성했습니다.

---


### 0) Environments

* Windows 10/11
* **Python 3.10 이상** (3.11 권장)
* 웹캠(내장/외장)

> Python 3.9에서 `Path | None` 같은 타입 표기(PEP 604)로 에러가 날 수 있습니다. 3.10+을 권장합니다. (대안: 관련 파일 상단에 `from __future__ import annotations` 추가)

### 1) Installation

```powershell
# 프로젝트 루트로 이동 (FocusScore 상위 폴더)
cd C:\FocusScore

# 가상환경 생성 및 활성화 (Python 3.11 예시)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

# requirements.txt 가 있다면
pip install -r requirements.txt

# requirements.txt 가 없다면 최소 패키지 수동 설치
pip install numpy pandas scikit-learn joblib tqdm plyer pywin32 opencv-python
pip install mediapipe==0.10.14
# (옵션) CPU 전용 PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

> ⚠️ GUI 프리뷰를 쓰려면 `opencv-python` 이어야 합니다. `opencv-python-headless` 가 설치되어 있으면 미리보기 창이 뜨지 않습니다.

### 2) 실시간 실행(heuristic 폴백 포함)

```powershell
python -u -X dev -m focus_monitor.run_realtime
```

* `-u` : 출력 버퍼링 끔 → 로그가 즉시 보임
* `-X dev` : 개발 모드(경고/디버그 활성화)
* 모델과 베이스라인이 없으면 **자동으로 히ュー리스틱(heuristic) 스코어**로 동작합니다.
* 창 제목 "FocusScore Preview" 가 뜨고, 좌상단에 State / FS / p 가 오버레이되며, 얼굴이 잡히면 박스/눈 랜드마크가 표시됩니다.
* `q` 또는 `Esc` 로 종료합니다.

---

## Configure

`focus_monitor/config.py`에서 다음 값을 조정할 수 있습니다.

* `video.camera_index`: 0/1/2 … 웹캠 장치 인덱스
* `video.ear_close_threshold`: EAR 임계치(기본 ≈ 0.21)
* `video.perclos_window_sec`: PERCLOS 윈도우(초)
* `video.fps`: 캡처 FPS
* `context.unrelated_keywords`: 작업과 무관한 창을 판정할 키워드 리스트 (예: youtube, netflix, game, discord 등)
* `thresholds.low`, `thresholds.very_low`: 개입(Intervention) 임계
* `runtime.update_period_sec`: 갱신 주기(초)

> 카메라가 안 열리면 `camera_index` 를 바꾸거나, 아래 트러블슈팅의 백엔드 점검을 참고하세요. 코드 레벨에선 DirectShow→MSMF→기본 순으로 백엔드를 자동 시도합니다.

---

## Heuristic FocusScore

웹캠/모델 유무와 관계없이 **실측 컨텍스트**(키보드/마우스, 창 전환 등)를 사용합니다. 웹캠이 꺼져 있으면 눈 관련 항목은 중립(영향 0)으로 계산합니다.

기본 로직(요약):

* **기본점수: 70**
* **PERCLOS**(최근 눈 감김 비율): 최대 **−35**
* **EAR**(눈벌림): 임계(≈0.21)보다 낮을수록 최대 **−25**
* **창 전환 수**: 1회당 **−3** (최대 10회 반영)
* **키보드** 활동 가점: 최대 **+6** (3타/초에서 포화)
* **마우스** 활동 가점: 최대 **+4** (2 이벤트/초에서 포화)
* **무관 창**(`unrelated=True`): **−10**
* 0\~100로 클램프 → `≥60: Focused`, `40~59: Distracted`, `<40: Highly Distracted`

코드 스니펫(참고): `focus_monitor/heuristic.py`

```python
def score_from_raw(perclos=0.0, ear_mean=0.0, switch_count=0,
                   keys_rate=0.0, mouse_rate=0.0, unrelated=False) -> int:
    # ... 위 로직대로 0~100 점수 계산 ...
    return score
```

> 컨트리뷰터가 쉽게 튜닝하도록 가중치/임계를 `config.py`로 빼두는 것을 권장합니다.

---

## Model Inference

heuristic 방법론 대신 ML 엔진(GB/LSTM)을 사용하려면 **모델과 베이스라인** 파일이 필요합니다.

### A) 합성 라벨로 빠르게 학습

```powershell
python -m focus_monitor.make_synth
python -m focus_monitor.train --csv logs/labeled_features.csv --mode gb
# 생성물(기본 경로):
#   models/gb_focus.pkl
#   focus_monitor_user_profile.json

python -u -X dev -m focus_monitor.run_realtime
```

### B) 수동 라벨링 → 학습

#### 1) 라벨링 툴 실행

```powershell
python -m focus_monitor.train_labeling_tool
```

* 프리뷰 창 오버레이 + 단축키:

  * **F**: Focused(1), **D**: Distracted(0), **C**: Clear(공란)
  * **S**: 즉시 저장(Flush), **Q/Esc**: 종료
* 저장: `logs/labeled_features_YYYYmmdd_HHMMSS.csv`

#### 2) 학습

```powershell
python -m focus_monitor.train --csv logs/labeled_features_YYYYmmdd_HHMMSS.csv --mode gb
python -u -X dev -m focus_monitor.run_realtime
```

> 실행 로그에 `[ok] ML engine ready` 가 보이면 모델 기반 추론으로 동작합니다.

---

## Debugging

* **어느 모듈이 실행되는지**

  ```powershell
  python -c "import importlib; m=importlib.import_module('focus_monitor.run_realtime'); print(m.__file__); m.run()"
  ```


- **프리뷰가 안 뜰 때**: `opencv-python-headless` 제거 후 `opencv-python` 설치
- **Python 3.9 타입 오류(`type | None`)**: Python 3.10+ 사용 또는 문제 파일 상단에 `from __future__ import annotations` 추가
- **Ctrl+C 후 `[WinError 6]`/`forrtl: error (200)`**: 무해한 종료 메시지(무시 가능)
- **Mediapipe 경고**: 정상(무시 가능). 조용히 하려면:
```powershell
setx TF_CPP_MIN_LOG_LEVEL 2
setx GLOG_minloglevel 2
````

---

## Components

* `data/webcam.py`: 웹캠→MediaPipe FaceMesh→EAR/깜빡임, PERCLOS 계산, 프레임/랜드마크/박스 저장
* `data/input_monitor.py`: 키보드/마우스 활동률(초당) 추정
* `data/window_monitor.py`: 창 전환 수, 활성 창 제목, 무관 키워드 매칭
* `features/aggregator.py`: 센서 스냅샷을 단일 feature로 구성
* `personalization.py`: 베이스라인 로딩·개인화 변환
* `focus_score.py`: GB/LSTM 엔진 래퍼(없으면 예외) → **런타임에서 히ュー리스틱 폴백**
* `interventions.py`: 임계/지속시간 기반 개입 트리거
* `train_labeling_tool.py`: GUI 라벨링(프리뷰 오버레이 + F/D/C/S/Q)

실행 명령 추천:

```powershell
python -u -X dev -m focus_monitor.run_realtime
```

---



## License

* 본 리포지터리의 라이선스 정책을 따릅니다. 외부 모델/패키지(Mediapipe, OpenCV 등)는 해당 라이선스에 따릅니다.

---
