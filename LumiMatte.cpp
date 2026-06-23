//
// LumiMatte.cpp — RVM 매팅 IPC 워커(GPL).
//
// 메인(sc_vcam.dll)이 만든 공유메모리에 attach 해, req 이벤트마다 프레임을 받아
// RVM 추론을 수행하고 원본 해상도 alpha 를 써준 뒤 resp 로 응답한다. shutdown 시 종료.
//
// 이 실행 파일만 RVM(GPL) 코드를 링크한다. 메인 DLL 은 RVM 코드를 포함하지 않는다.
//
#define NOMINMAX
#include <windows.h>
#include <string>
#include "rvm_infer.h"
#include "ipc_channel.h"
#include "matte_ipc.h"

int wmain(int argc, wchar_t** argv)
{
    if (argc < 6)
    {
        return 2;
    }

    const std::wstring base = argv[1];
    const std::wstring model = argv[2];
    const bool useDml = wcstol(argv[3], nullptr, 10) != 0;
    const int inferLong = (int)wcstol(argv[4], nullptr, 10);
    const float downsample = (float)wcstod(argv[5], nullptr);

    IpcChannel ch;
    if (!ch.OpenClientSide(base))
    {
        return 3;
    }

    RvmInfer rvm;
    if (!rvm.Init(model.c_str(), downsample, useDml))
    {
        return 4;   // 모델 로드 실패 → ready 신호 없이 종료 → 메인이 폴백
    }
    rvm.SetInferLongSide(inferLong);

    ch.Signal(ch.Ready());   // 핸드셰이크: 준비 완료

    HANDLE waits[2] = { ch.Shutdown(), ch.Req() };
    for (;;)
    {
        DWORD r = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
        if (r == WAIT_OBJECT_0)
        {
            break;   // shutdown
        }
        if (r != WAIT_OBJECT_0 + 1)
        {
            continue;   // 예외/타임아웃(없음)
        }

        MatteIpcHeader* h = ch.Header();
        if (h->cmd == MATTE_CMD_SHUTDOWN)
        {
            break;
        }

        const int w = h->in_w;
        const int hh = h->in_h;
        const int stride = h->in_stride;
        bool ok = (w > 0 && hh > 0) && rvm.Run(ch.FramePtr(), w, hh, stride);
        if (ok)
        {
            // RvmInfer 는 원본 해상도 alpha(Alpha(), w*hh)를 반환. 그대로 alpha 평면에 복사.
            // (v1: 추론해상도 전송 최적화는 생략 — 720p float ≈ 3.6MB/frame 로 충분히 빠름)
            const float* a = rvm.Alpha();
            memcpy(ch.AlphaPtr(), a, (size_t)w * hh * sizeof(float));
            h->out_aw = w;
            h->out_ah = hh;
            h->out_valid = 1;
        }
        else
        {
            h->out_valid = 0;
        }
        h->out_seq = h->in_seq;
        ch.Signal(ch.Resp());
    }
    return 0;
}
