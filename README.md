# 🍎 사과 품질 분류 딥러닝 시스템

PyTorch와 torchvision 기반 ResNet-18 모델을 사용한 사과 품질 분류 시스템입니다.

## 주요 기능

- **ResNet-18 기반 분류 모델**: 사전 학습된 ResNet-18을 사용한 이진 분류 (양품/불량)
- **상세한 학습 시각화**: Epochs별 정밀도, 재현율, 정확도, F1 스코어, PR 커브, Average Precision 그래프
- **C++ 변환 지원**: TorchScript를 통한 모델 변환으로 처리 속도 향상
- **GUI 애플리케이션**: 이미지 및 동영상 실시간 분류 지원
- **결과 저장**: 분류 결과를 JSON 형식으로 저장

## 프로젝트 구조

```
applee/
├── data/
│   ├── train/
│   │   ├── good/
│   │   └── bad/
│   ├── valid/
│   │   ├── good/
│   │   └── bad/
│   └── test/
│       ├── good/
│       └── bad/
├── train_resnet18.py          # ResNet-18 학습 스크립트
├── export_torchscript.py       # TorchScript 모델 내보내기
├── gui_app.py                  # GUI 애플리케이션
├── requirements.txt            # 패키지 의존성
└── README.md                   # 이 파일
```

## 설치

1. **의존성 설치**
```bash
pip install -r requirements.txt
```

2. **데이터 준비**
   - `data/train/`, `data/valid/`, `data/test/` 디렉토리에 각각 `good/`과 `bad/` 폴더를 만들고 이미지를 배치하세요.

## 사용 방법

### 1. 모델 학습

```bash
python train_resnet18.py --data_dir data --epochs 20 --batch_size 32 --lr 0.0001 --pretrained --checkpoint resnet18_apple_best.pth
```

**주요 인자:**
- `--data_dir`: 데이터 디렉토리 경로
- `--epochs`: 학습 에포크 수 (기본값: 20)
- `--batch_size`: 배치 크기 (기본값: 32)
- `--lr`: 학습률 (기본값: 0.0001)
- `--pretrained`: 사전 학습된 가중치 사용
- `--checkpoint`: 모델 저장 경로

**학습 결과:**
- `results/` 디렉토리에 다음 파일들이 생성됩니다:
  - `metrics_over_time.png`: 정밀도, 재현율, 정확도, F1 스코어 시간 그래프
  - `loss_over_time.png`: 손실 함수 그래프
  - `ap_over_time.png`: Average Precision 그래프
  - `pr_curves.png`: Precision-Recall 커브
  - `final_metrics_comparison.png`: 최종 메트릭 비교
  - `training_history.json`: 학습 히스토리 JSON 파일

### 2. 모델을 TorchScript로 변환 (C++ 사용)

```bash
python export_torchscript.py --checkpoint resnet18_apple_best.pth --output resnet18_apple.pt --device cpu
```

**인자:**
- `--checkpoint`: 학습된 모델 체크포인트 경로
- `--output`: 출력 TorchScript 모델 경로
- `--device`: 변환 디바이스 (cpu 또는 cuda)
- `--mode`: 변환 모드 (trace 또는 script)

### 3. GUI 애플리케이션 실행

```bash
python gui_app.py
```

**GUI 기능:**
- 📷 **이미지 선택**: 단일 이미지 파일 분류
- 🎥 **동영상 선택**: 동영상 파일의 프레임별 실시간 분류
- 📹 **웹캠 시작**: 웹캠을 통한 실시간 분류
- 💾 **결과 저장**: 분류 결과를 JSON 파일로 저장
- 📊 **결과 히스토리**: 최근 분류 결과 확인

## 모델 아키텍처

- **기본 모델**: ResNet-18 (torchvision)
- **입력 크기**: 224x224 RGB 이미지
- **출력**: 2개 클래스 (불량/양품)
- **전처리**: ImageNet 정규화 사용

## 성능 지표

학습 과정에서 다음 지표들이 추적됩니다:
- **Accuracy (정확도)**
- **Precision (정밀도)**
- **Recall (재현율)**
- **F1 Score**
- **Average Precision (AP)**

모든 지표는 epochs별로 시각화되어 `results/` 디렉토리에 저장됩니다.

## C++ 연동

변환된 TorchScript 모델은 LibTorch를 사용하여 C++에서 로드할 수 있습니다:

```cpp
#include <torch/script.h>

// 모델 로드
torch::jit::script::Module module = torch::jit::load("resnet18_apple.pt");
module.eval();

// 입력 텐서 생성 (1, 3, 224, 224)
std::vector<torch::jit::IValue> inputs;
inputs.push_back(torch::randn({1, 3, 224, 224}));

// 추론
auto output = module.forward(inputs).toTensor();
```

## 라이선스

이 프로젝트는 교육 및 연구 목적으로 제공됩니다.

## 문의

문제가 발생하거나 개선 사항이 있으면 이슈를 등록해주세요.



