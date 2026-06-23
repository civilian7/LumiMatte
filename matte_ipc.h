//
// matte_ipc.h — 매팅 IPC 프로토콜(공유메모리 레이아웃·이벤트 이름). 메인+워커 공용 자체 헤더.
//
// RVM(GPL) 워커와 메인 DLL(상업) 사이의 표준 IPC 계약. 이 헤더에는 RVM 코드가 없으며,
// 단순 픽셀 데이터(BGRA in / alpha out)와 스칼라 헤더만 교환한다(GPL 격리 보강).
//
#pragma once
#include <cstdint>
#include <string>

constexpr uint32_t MATTE_IPC_VERSION = 1;
constexpr int      MATTE_MAX_W = 1280;
constexpr int      MATTE_MAX_H = 720;

// 명령/상태(cmd 필드)
enum : uint32_t
{
    MATTE_CMD_NONE = 0,
    MATTE_CMD_FRAME = 1,    // 메인→워커: 새 프레임 처리 요청
    MATTE_CMD_SHUTDOWN = 2  // 메인→워커: 종료
};

#pragma pack(push, 4)
struct MatteIpcHeader
{
    uint32_t version;     // = MATTE_IPC_VERSION (핸드셰이크 검증)
    uint32_t cmd;         // MATTE_CMD_*
    uint32_t in_seq;      // 입력 프레임 시퀀스(메인이 증가)
    int32_t  in_w;        // 입력 프레임 폭(원본, ≤MATTE_MAX_W)
    int32_t  in_h;        // 입력 프레임 높이(원본, ≤MATTE_MAX_H)
    int32_t  in_stride;   // 입력 BGRA stride(바이트)
    int32_t  infer_long;  // 추론 입력 긴변(0=원본)
    float    downsample;  // RVM downsample_ratio
    uint32_t out_seq;     // 출력 시퀀스(워커가 in_seq 복사)
    int32_t  out_aw;      // 출력 alpha 폭(추론 해상도)
    int32_t  out_ah;      // 출력 alpha 높이
    uint32_t out_valid;   // 1=유효 alpha, 0=무효(추론 실패)
    uint32_t _pad;
};
#pragma pack(pop)

// 공유메모리 레이아웃: [헤더][프레임 BGRA 평면][alpha float 평면]
struct MatteIpcLayout
{
    static constexpr size_t HeaderSize() { return sizeof(MatteIpcHeader); }
    static constexpr size_t FrameBytes() { return (size_t)MATTE_MAX_W * MATTE_MAX_H * 4; }
    static constexpr size_t AlphaBytes() { return (size_t)MATTE_MAX_W * MATTE_MAX_H * sizeof(float); }
    static constexpr size_t FrameOffset() { return HeaderSize(); }
    static constexpr size_t AlphaOffset() { return FrameOffset() + FrameBytes(); }
    static constexpr size_t TotalBytes() { return AlphaOffset() + AlphaBytes(); }
};

// 베이스 이름(예: "Local\\lumi_matte_12345")에서 객체 이름 파생
inline std::wstring MatteShmName(const std::wstring& base)      { return base; }
inline std::wstring MatteReqName(const std::wstring& base)      { return base + L"_req"; }
inline std::wstring MatteRespName(const std::wstring& base)     { return base + L"_resp"; }
inline std::wstring MatteReadyName(const std::wstring& base)    { return base + L"_ready"; }
inline std::wstring MatteShutdownName(const std::wstring& base) { return base + L"_shutdown"; }
