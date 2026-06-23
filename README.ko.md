# LumiMatte

[RobustVideoMatting (RVM)](https://github.com/PeterL1n/RobustVideoMatting) 기반
실시간 인물 매팅 IPC 워커.

LumiMatte 는 RVM 추론을 **별도 프로세스**에서 실행하고, 호스트 애플리케이션과
**공유메모리 IPC**로 프레임·알파 매트를 주고받습니다. GPL 라이선스인 RVM 엔진과
호스트 앱이 코드 직접 링크 없이 **공유메모리+이벤트(arm's-length)** 로만 통신하도록
별도 워커로 분리한 것이 핵심입니다.

[English README](README.md)

## 개요

- **입력:** BGRA 비디오 프레임 (호스트가 공유메모리에 기록)
- **출력:** 프레임별 알파 매트 (float, 공유메모리로 반환)
- **추론:** RVM MobileNetV3 ONNX, ONNX Runtime + DirectML(GPU)
- **IPC:** named 공유메모리 + named 이벤트. 호스트가 채널을 만들고 이 워커를
  spawn 하면, 워커가 attach 하여 요청마다 프레임을 처리하고 완료를 알립니다.
  `shutdown` 신호를 받으면 종료합니다.

## 사용법

호스트가 IPC 베이스 이름과 모델 경로를 명령행 인자로 넘겨 실행합니다:

```
LumiMatte.exe <shm_base> <model_path> <use_dml:0|1> <infer_long> <downsample>
```

- `shm_base` — 공유메모리/이벤트 객체 베이스 이름 (예: `Local\lumi_matte_1234`)
- `model_path` — `rvm_mobilenetv3_fp16.onnx` 경로
- `use_dml` — `1`=DirectML(GPU), `0`=CPU
- `infer_long` — 추론 입력 긴 변 픽셀 (예: `512`)
- `downsample` — RVM downsample 비율 (예: `0.5`)

보통 호스트 애플리케이션이 자동으로 실행하며, 직접 실행하는 용도가 아닙니다.

## 빌드

onnxruntime-directml(1.24.4) 헤더/라이브러리가 필요합니다.

```
cmake -S . -B build -DONNXRUNTIME_DIR=<onnxruntime-directml 경로>
cmake --build build --config Release
```

`ONNXRUNTIME_DIR` 아래에 `include/` 와 `lib/`(onnxruntime.lib, onnxruntime.dll)가
있어야 합니다. DirectML.dll 은 시스템(Windows 11) 제공본을 사용합니다.

## 라이선스

**GPL-3.0.** 이 워커는 GPL-3.0 라이선스인 RVM 을 링크하므로 프로그램 전체가
GPL-3.0 입니다. [LICENSE](LICENSE) 참조.

Releases 에 포함된 사전학습 모델 `rvm_mobilenetv3_fp16.onnx` 역시 RVM 프로젝트의
것으로 GPL-3.0 입니다.
