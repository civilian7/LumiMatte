//
// rvm_infer.cpp
//
#define NOMINMAX
#include "rvm_infer.h"
#include <onnxruntime_cxx_api.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>

// DirectML EP — onnxruntime-directml 패키지 제공. 인클루드 경로에 dml_provider_factory.h 필요.
#include <dml_provider_factory.h>
#define SCVCAM_HAS_DML 1

struct RvmInfer::Impl
{
    Ort::Env env{ ORT_LOGGING_LEVEL_WARNING, "sc_vcam_rvm" };
    Ort::SessionOptions opts;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memInfo{ Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault) };

    // 순환상태 (r1..r4) 보관 — 다음 프레임의 입력으로 피드백(원시 바이트: fp32 4B / fp16 2B)
    std::vector<uint8_t> rec[4];
    std::array<int64_t, 4> recShape[4];  // 각 상태의 (B,C,H,W)
    float downsample = 0.375f;
    int lastInfW = 0;   // 직전 추론 입력 크기(변하면 순환상태 리셋)
    int lastInfH = 0;
    bool fp16 = false;  // 모델 src 입력이 float16 인지
    std::vector<uint16_t> src16;   // fp16 src 변환 버퍼
    std::vector<float>    phaTmp;  // fp16 pha -> float 변환 버퍼
};

// IEEE754 float32 <-> float16 (정상 범위 한정 — RVM 값은 [0,1]/유한이라 충분)
static uint16_t FloatToHalf(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0)
    {
        return (uint16_t)sign;             // 언더플로 -> 0
    }
    if (exp >= 31)
    {
        return (uint16_t)(sign | 0x7C00u); // 오버플로 -> inf
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float HalfToFloat(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0)
    {
        if (mant == 0)
        {
            f = sign;
        }
        else
        {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0)
            {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    }
    else
    if (exp == 31)
    {
        f = sign | 0x7F800000u | (mant << 13);
    }
    else
    {
        f = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

// bgra(width×height) → RGB float CHW(iw×ih) 다운/리사이즈(bilinear, [0,1])
static void BgraToRgbFloat(const uint8_t* bgra, int width, int height, int stride,
                           int iw, int ih, std::vector<float>& dst)
{
    const size_t plane = (size_t)iw * ih;
    dst.resize(plane * 3);
    float* pR = dst.data();
    float* pG = dst.data() + plane;
    float* pB = dst.data() + plane * 2;
    const float sx = (float)width / iw;
    const float sy = (float)height / ih;
    for (int y = 0; y < ih; ++y)
    {
        float fy = (y + 0.5f) * sy - 0.5f; if (fy < 0) fy = 0;
        int y0 = (int)fy; float ty = fy - y0;
        int y1 = y0 + 1; if (y1 >= height) y1 = height - 1; if (y0 >= height) y0 = height - 1;
        const uint8_t* row0 = bgra + (size_t)y0 * stride;
        const uint8_t* row1 = bgra + (size_t)y1 * stride;
        for (int x = 0; x < iw; ++x)
        {
            float fx = (x + 0.5f) * sx - 0.5f; if (fx < 0) fx = 0;
            int x0 = (int)fx; float tx = fx - x0;
            int x1 = x0 + 1; if (x1 >= width) x1 = width - 1; if (x0 >= width) x0 = width - 1;
            const uint8_t* p00 = row0 + (size_t)x0 * 4;
            const uint8_t* p01 = row0 + (size_t)x1 * 4;
            const uint8_t* p10 = row1 + (size_t)x0 * 4;
            const uint8_t* p11 = row1 + (size_t)x1 * 4;
            size_t idx = (size_t)y * iw + x;
            float b = (p00[0] * (1 - tx) + p01[0] * tx) * (1 - ty) + (p10[0] * (1 - tx) + p11[0] * tx) * ty;
            float g = (p00[1] * (1 - tx) + p01[1] * tx) * (1 - ty) + (p10[1] * (1 - tx) + p11[1] * tx) * ty;
            float r = (p00[2] * (1 - tx) + p01[2] * tx) * (1 - ty) + (p10[2] * (1 - tx) + p11[2] * tx) * ty;
            pB[idx] = b / 255.0f;
            pG[idx] = g / 255.0f;
            pR[idx] = r / 255.0f;
        }
    }
}

// 알파(sw×sh) → (dw×dh) bilinear 업스케일
static void UpscaleAlpha(const float* src, int sw, int sh, std::vector<float>& dst, int dw, int dh)
{
    dst.resize((size_t)dw * dh);
    if (sw == dw && sh == dh)
    {
        memcpy(dst.data(), src, (size_t)dw * dh * sizeof(float));
        return;
    }
    const float sx = (float)sw / dw;
    const float sy = (float)sh / dh;
    for (int y = 0; y < dh; ++y)
    {
        float fy = (y + 0.5f) * sy - 0.5f; if (fy < 0) fy = 0;
        int y0 = (int)fy; float ty = fy - y0;
        int y1 = y0 + 1; if (y1 >= sh) y1 = sh - 1; if (y0 >= sh) y0 = sh - 1;
        float* drow = dst.data() + (size_t)y * dw;
        for (int x = 0; x < dw; ++x)
        {
            float fx = (x + 0.5f) * sx - 0.5f; if (fx < 0) fx = 0;
            int x0 = (int)fx; float tx = fx - x0;
            int x1 = x0 + 1; if (x1 >= sw) x1 = sw - 1; if (x0 >= sw) x0 = sw - 1;
            float top = src[(size_t)y0 * sw + x0] * (1 - tx) + src[(size_t)y0 * sw + x1] * tx;
            float bot = src[(size_t)y1 * sw + x0] * (1 - tx) + src[(size_t)y1 * sw + x1] * tx;
            drow[x] = top * (1 - ty) + bot * ty;
        }
    }
}

RvmInfer::~RvmInfer()
{
    delete m_impl;
    m_impl = nullptr;
}

void RvmInfer::Reset()
{
    if (!m_impl) return;
    const size_t elemSize = m_impl->fp16 ? 2 : 4;
    for (int i = 0; i < 4; ++i)
    {
        m_impl->rec[i].assign(elemSize, 0);   // 1요소 0.0 (fp16/fp32 모두 0바이트=0.0)
        m_impl->recShape[i] = { 1, 1, 1, 1 };
    }
}

bool RvmInfer::Init(const wchar_t* modelPath, float downsample, bool useDirectML)
{
    delete m_impl;   // 재초기화(백엔드 전환) 지원 — 기존 세션 해제
    m_impl = nullptr;
    m_impl = new Impl();
    m_downsample = downsample;
    m_impl->downsample = downsample;
    m_impl->opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    // CPU EP 경로 기본 스레드 수 — 0(=전체 논리코어)은 iGPU 공유램 환경에서 머신을 점유하므로 캡한다.
    // (DirectML 경로는 아래에서 1로 덮어씀)
    m_impl->opts.SetIntraOpNumThreads(4);
    // intra/inter-op 스레드풀의 busy-wait(spin) 비활성화.
    // 기본값(spin ON)은 op 사이 대기에서 CPU 코어를 바쁜 대기로 점유한다 →
    // 연산이 DirectML(GPU)로 돌아도 CPU 가 60~70% 점유되는 주원인. 블록 대기로 전환.
    m_impl->opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
    m_impl->opts.AddConfigEntry("session.inter_op.allow_spinning", "0");

    m_backend = "CPU";
#ifdef SCVCAM_HAS_DML
    if (useDirectML)
    {
        try
        {
            m_impl->opts.DisableMemPattern();
            m_impl->opts.SetExecutionMode(ORT_SEQUENTIAL);
            m_impl->opts.SetIntraOpNumThreads(1);   // DML 권장: 연산은 GPU 담당, CPU 스레드 최소화
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(m_impl->opts, 0));
            m_backend = "DirectML";
        }
        catch (...)
        {
            m_backend = "CPU(DML fallback)";
        }
    }
#else
    (void)useDirectML;
#endif

    try
    {
        m_impl->session = std::make_unique<Ort::Session>(m_impl->env, modelPath, m_impl->opts);
    }
    catch (const Ort::Exception&)
    {
        return false;
    }

    // src(입력0) 타입으로 fp16 모델 판별
    try
    {
        auto ti = m_impl->session->GetInputTypeInfo(0);
        auto el = ti.GetTensorTypeAndShapeInfo().GetElementType();
        m_impl->fp16 = (el == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    }
    catch (...)
    {
        m_impl->fp16 = false;
    }
    m_backend += m_impl->fp16 ? " fp16" : " fp32";

    Reset();
    return true;
}

bool RvmInfer::Run(const uint8_t* bgra, int width, int height, int stride)
{
    if (!m_impl || !m_impl->session || bgra == nullptr) return false;

    m_width = width;
    m_height = height;

    // 추론 입력 해상도 산정(긴 변 = m_inferLong, 종횡비 유지, 4의 배수). 0/과대면 원본.
    int iw = width, ih = height;
    if (m_inferLong > 0 && m_inferLong < std::max(width, height))
    {
        float scale = (float)m_inferLong / std::max(width, height);
        iw = std::max(16, (int)std::lround(width * scale) & ~3);   // 4의 배수
        ih = std::max(16, (int)std::lround(height * scale) & ~3);
    }

    // 입력 크기가 바뀌면 순환상태 리셋(텐서 모양 불일치 방지)
    if (iw != m_impl->lastInfW || ih != m_impl->lastInfH)
    {
        Reset();
        m_impl->lastInfW = iw;
        m_impl->lastInfH = ih;
    }

    // BGRA -> RGB float CHW [0,1] (필요 시 다운스케일)
    BgraToRgbFloat(bgra, width, height, stride, iw, ih, m_src);

    const bool fp16 = m_impl->fp16;
    const ONNXTensorElementDataType FT =
        fp16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;

    std::array<int64_t, 4> srcShape{ 1, 3, ih, iw };
    Ort::Value srcT{ nullptr };
    if (fp16)
    {
        m_impl->src16.resize(m_src.size());
        for (size_t i = 0; i < m_src.size(); ++i)
        {
            m_impl->src16[i] = FloatToHalf(m_src[i]);
        }
        srcT = Ort::Value::CreateTensor(m_impl->memInfo, m_impl->src16.data(), m_impl->src16.size() * 2,
                                        srcShape.data(), srcShape.size(), FT);
    }
    else
    {
        srcT = Ort::Value::CreateTensor<float>(m_impl->memInfo, m_src.data(), m_src.size(),
                                               srcShape.data(), srcShape.size());
    }

    Ort::Value recT[4] = {
        Ort::Value::CreateTensor(m_impl->memInfo, m_impl->rec[0].data(), m_impl->rec[0].size(), m_impl->recShape[0].data(), 4, FT),
        Ort::Value::CreateTensor(m_impl->memInfo, m_impl->rec[1].data(), m_impl->rec[1].size(), m_impl->recShape[1].data(), 4, FT),
        Ort::Value::CreateTensor(m_impl->memInfo, m_impl->rec[2].data(), m_impl->rec[2].size(), m_impl->recShape[2].data(), 4, FT),
        Ort::Value::CreateTensor(m_impl->memInfo, m_impl->rec[3].data(), m_impl->rec[3].size(), m_impl->recShape[3].data(), 4, FT),
    };
    // 이미 다운스케일했으면 내부 추가 다운샘플 불필요(1.0). downsample_ratio 는 항상 float32.
    float dsr[1] = { (iw < width || ih < height) ? 1.0f : m_impl->downsample };
    int64_t dsrShape[1] = { 1 };
    Ort::Value dsrT = Ort::Value::CreateTensor<float>(m_impl->memInfo, dsr, 1, dsrShape, 1);

    const char* inNames[] = { "src", "r1i", "r2i", "r3i", "r4i", "downsample_ratio" };
    Ort::Value ins[6] = { std::move(srcT), std::move(recT[0]), std::move(recT[1]), std::move(recT[2]), std::move(recT[3]), std::move(dsrT) };
    const char* outNames[] = { "pha", "r1o", "r2o", "r3o", "r4o" };

    std::vector<Ort::Value> outs;
    try
    {
        outs = m_impl->session->Run(Ort::RunOptions{ nullptr }, inNames, ins, 6, outNames, 5);
    }
    catch (const Ort::Exception&)
    {
        return false;
    }

    // pha(추론 해상도) -> 원본 해상도로 업스케일하여 m_alpha 채움
    {
        auto info = outs[0].GetTensorTypeAndShapeInfo();
        auto shp = info.GetShape();  // (1,1,H,W)
        int ph = (int)shp[2];
        int pw = (int)shp[3];
        if (fp16)
        {
            const uint16_t* p = (const uint16_t*)outs[0].GetTensorData<Ort::Float16_t>();
            size_t n = (size_t)ph * pw;
            m_impl->phaTmp.resize(n);
            for (size_t i = 0; i < n; ++i)
            {
                m_impl->phaTmp[i] = HalfToFloat(p[i]);
            }
            UpscaleAlpha(m_impl->phaTmp.data(), pw, ph, m_alpha, width, height);
        }
        else
        {
            const float* p = outs[0].GetTensorData<float>();
            UpscaleAlpha(p, pw, ph, m_alpha, width, height);
        }
        m_width = width;
        m_height = height;
    }

    // 순환상태 갱신 (r1o..r4o -> rec) — 원시 바이트 복사(타입 유지, 변환 없음)
    const size_t elemSize = fp16 ? 2 : 4;
    for (int i = 0; i < 4; ++i)
    {
        auto info = outs[1 + i].GetTensorTypeAndShapeInfo();
        auto shp = info.GetShape();
        size_t n = 1; for (auto d : shp) n *= (size_t)d;
        const uint8_t* p = fp16
            ? (const uint8_t*)outs[1 + i].GetTensorData<Ort::Float16_t>()
            : (const uint8_t*)outs[1 + i].GetTensorData<float>();
        m_impl->rec[i].assign(p, p + n * elemSize);
        for (int k = 0; k < 4; ++k) m_impl->recShape[i][k] = shp[k];
    }
    return true;
}
