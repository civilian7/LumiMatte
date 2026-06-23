//
// rvm_infer.h — RobustVideoMatting ONNX 추론 (순환상태 피드백)
//
// onnxruntime(C++ API). 기본 CPU EP, useDirectML=true 면 DirectML EP 추가 시도(가용 시).
// pha(알파)는 모델이 내부에서 원본 해상도로 업샘플하여 출력한다.
//
#pragma once
#include <cstdint>
#include <vector>
#include <string>

class RvmInfer
{
public:
    RvmInfer() = default;
    ~RvmInfer();

    // modelPath: ONNX 경로. downsample: 0.25~0.5 권장. useDirectML: GPU 가속 시도.
    bool Init(const wchar_t* modelPath, float downsample, bool useDirectML);

    // BGRA(또는 BGRX) 프레임 입력. 알파(0..1, width*height)를 내부 버퍼에 채운다.
    bool Run(const uint8_t* bgra, int width, int height, int stride);

    const float* Alpha() const { return m_alpha.data(); }
    int Width() const { return m_width; }
    int Height() const { return m_height; }

    // 새 스트림 시작 시 순환상태 초기화.
    void Reset();

    // 추론 입력 긴 변 픽셀(0=원본 그대로). 작을수록 빠름. 알파는 원본 해상도로 업스케일된다.
    // 변경 시 다음 Run 에서 순환상태가 자동 초기화된다.
    void SetInferLongSide(int px) { m_inferLong = px < 0 ? 0 : px; }

    const std::string& Backend() const { return m_backend; }

private:
    struct Impl;
    Impl* m_impl = nullptr;

    std::vector<float> m_src;     // 정규화 RGB CHW
    std::vector<float> m_alpha;   // width*height
    int m_width = 0;
    int m_height = 0;
    int m_inferLong = 0;          // 추론 입력 긴 변(0=원본)
    float m_downsample = 0.375f;
    std::string m_backend;
};
