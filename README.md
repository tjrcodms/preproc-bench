# preproc-bench

Gaussian Blur와 Sobel Edge Detection을 여러 하드웨어 백엔드에서 실행하고, **setup 비용·steady-state 지연·정확도·메모리·전력**을 따로 측정하는 벤치마크 도구입니다.

## 배경

이 도구는 SKKAI 팀 프로젝트 「전처리 함수 NPU 성능 분석 및 활용 전략」(CPU, NVIDIA GPU, FuriosaAI Warboy, Rebellions ATOM 비교)에서 제가 맡은 Gaussian Blur·Sobel 파트와 최종 성능 평가를 다시 구현한 것입니다. 원본 코드는 엘리스 클라우드 NPU 실습 환경에서 작성했는데, 과정이 끝나면서 환경이 회수되어 남아 있지 않습니다.

다시 만들면서 원본 프로젝트의 측정 방식에서 아쉬웠던 점을 고쳤습니다.

| 원본 프로젝트의 한계 | 이 도구에서 바꾼 점 |
|---|---|
| NPU 컴파일과 세션 생성 시간이 latency에 섞였을 가능성 | export·quantize·compile·session 생성을 `setup_*` 열로 따로 기록하고, warm-up 이후의 steady-state만 측정 |
| 첫 실행 지연(cold start)이 tail latency와 구분되지 않음 | `first_run_ms`를 별도로 기록 |
| Sobel 출력 정규화가 백엔드마다 달라 INT8 경로의 MSE가 커졌을 가능성 | 모든 백엔드가 고정 상수 4√2로 정규화하고, 경계 처리도 replicate로 통일 |
| CPU 결과를 기준선으로 사용 | FP64 기준 출력과 비교해 MSE와 max abs error를 계산 |
| INT8 calibration 데이터와 평가 데이터가 같았을 가능성 | calibration 이미지를 평가 셋과 분리된 seed로 생성 |
| 전송 비용과 연산 비용이 구분되지 않음 | `--mode e2e`(host→device→host)와 `--mode resident`(데이터가 이미 장치에 있음)로 분리 |
| 전력 미측정 | NVML(GPU)이나 RAPL(CPU)을 읽을 수 있으면 `avg_power_w`, `img_per_joule` 기록 |

## 실행 방법

```bash
pip install -r requirements.txt

# CPU만 있는 환경
python bench.py --backends opencv torch-cpu ort-cpu-fp32 ort-cpu-int8 \
    --batches 1 8 32 128 --repeats 10 --out results.csv

# CUDA GPU가 있는 환경 (전송 비용 제외 측정)
python bench.py --backends torch-cuda torch-cuda-compile --mode resident --out gpu.csv

python plot.py results.csv --outdir figures
```

`sample/` 폴더에 아래 예시 결과의 CSV와 그래프가 들어 있습니다.

주요 옵션은 다음과 같습니다.

| 옵션 | 설명 |
|---|---|
| `--ops` | `gaussian`, `sobel` |
| `--ksizes` | Gaussian 커널 크기 (기본값 3, 5). Gaussian은 `2d`와 `separable` 두 변형을 모두 실행 |
| `--images DIR` | 실제 이미지 폴더를 사용. 지정하지 않으면 seed가 고정된 합성 이미지 사용 |
| `--threads` | 모든 CPU 백엔드에 같은 스레드 수를 적용해 공정하게 비교 |
| `--calib-method` | INT8 calibration 방식: `minmax`, `percentile`, `entropy` |

백엔드 목록은 `opencv`, `torch-cpu`, `torch-cpu-compile`, `torch-cuda`, `torch-cuda-compile`, `ort-cpu-fp32`, `ort-cpu-int8`, `ort-cuda-fp32`입니다. 장치가 없는 백엔드는 자동으로 건너뜁니다.

결과 CSV와 함께 `*_env.json`에 버전, 장치, 실행 인자가 기록됩니다.

## NPU 백엔드 추가하기

`backends.py`의 `Backend`를 상속해서 두 메서드를 구현하면 됩니다.

- `setup()`: 모든 일회성 작업(ONNX 로드, 양자화, 컴파일, 세션 생성)을 여기서 하고 단계별 소요 시간을 dict로 반환합니다.
- `run(x)`: numpy 배열을 받아 numpy 배열을 돌려줍니다.

`export_onnx()`는 배치 크기마다 정적 shape의 ONNX 그래프를 만듭니다. NPU 컴파일러는 보통 입력 shape마다 그래프를 하나씩 컴파일하기 때문입니다. 이 파일을 각 NPU SDK의 컴파일러와 런타임에 넘기면 됩니다. `ort-cpu-int8` 백엔드는 static QDQ 양자화로 INT8 NPU 경로(예: Warboy)의 정확도 영향을 하드웨어 없이 재현합니다.

## 예시 결과 (참고용)

아래 수치는 클라우드 샌드박스에서 GPU 없이 CPU 1스레드, 224×224 이미지 256장, 5회 반복으로 측정한 값입니다. 절대값보다는 측정 방식이 무엇을 드러내는지 보여주는 예시입니다.

| 연산 | 백엔드 | p50 (ms, batch 1) | p99 (ms) | MSE vs FP64 |
|---|---|---|---|---|
| Gaussian 2D 3×3 | OpenCV | 0.027 | 0.071 | 6.6e-16 |
| Gaussian 2D 3×3 | PyTorch CPU | 0.364 | 0.511 | 6.6e-16 |
| Gaussian separable 3×3 | PyTorch CPU | 0.646 | 0.961 | 4.0e-16 |
| Gaussian 2D 3×3 | ORT INT8 | 0.734 | 1.253 | 2.6e-06 |
| Sobel 3×3 | OpenCV | 0.058 | 0.156 | 1.3e-16 |
| Sobel 3×3 | ORT FP32 | 0.425 | 0.546 | 1.3e-16 |
| Sobel 3×3 | ORT INT8 | 1.284 | 1.513 | 2.6e-04 |

이 결과에서 읽을 수 있는 점은 다음과 같습니다.

- **연산량 감소가 곧 속도 향상은 아닙니다.** PyTorch에서 separable(1D 두 번)은 2D 한 번보다 느렸습니다. 커널 호출이 두 번이 되고 중간 버퍼가 생기기 때문입니다. 원본 프로젝트에서 NPU에 separable을 적용했을 때 느려진 현상과 같은 원리입니다. 반면 OpenCV는 5×5에서 separable이 빨랐습니다. 결과는 구현 방식에 따라 달라집니다.
- **INT8 오차는 연산마다 다릅니다.** 같은 양자화 설정에서 Sobel의 MSE가 Gaussian보다 약 100배 컸습니다. 제곱과 제곱근 때문에 중간값의 범위가 넓어지기 때문으로 보입니다. INT8 경로에서 정밀도에 민감한 연산을 미리 골라내야 하는 이유입니다.
- **cold start와 steady-state는 다릅니다.** OpenCV Sobel의 첫 실행은 125ms였지만 steady-state p50은 0.06ms였습니다. 측정 시 둘을 분리하지 않으면 tail latency 해석이 틀어집니다.
- **배치를 키운다고 throughput이 늘지는 않습니다.** 가벼운 메모리 바운드 연산에서는 PyTorch CPU 처리량이 batch 128에서 오히려 크게 떨어졌습니다. 중간 텐서가 캐시를 벗어나기 때문입니다.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `ops.py` | 연산 정의 (PyTorch 모듈)와 FP64 기준 출력 |
| `backends.py` | OpenCV, PyTorch, ONNX Runtime(FP32/INT8) 백엔드와 ONNX export |
| `bench.py` | 측정 하네스와 CLI |
| `plot.py` | throughput, latency, 정확도 그래프 |
