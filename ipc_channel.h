//
// ipc_channel.h — 매팅 IPC 공유메모리+이벤트 Win32 래퍼. 메인(서버)+워커(클라이언트) 공용.
//
#pragma once
#define NOMINMAX
#include <windows.h>
#include <string>
#include "matte_ipc.h"

class IpcChannel
{
public:
    ~IpcChannel();

    bool CreateServerSide(const std::wstring& base);  // 메인: 매핑/이벤트 생성
    bool OpenClientSide(const std::wstring& base);     // 워커: 기존 매핑/이벤트 열기

    MatteIpcHeader* Header() { return reinterpret_cast<MatteIpcHeader*>(m_view); }
    uint8_t* FramePtr() { return m_view + MatteIpcLayout::FrameOffset(); }
    float*   AlphaPtr() { return reinterpret_cast<float*>(m_view + MatteIpcLayout::AlphaOffset()); }

    void Signal(HANDLE e) { if (e) SetEvent(e); }
    bool Wait(HANDLE e, DWORD ms) { return e && WaitForSingleObject(e, ms) == WAIT_OBJECT_0; }

    HANDLE Req() const { return m_req; }
    HANDLE Resp() const { return m_resp; }
    HANDLE Ready() const { return m_ready; }
    HANDLE Shutdown() const { return m_shutdown; }

private:
    void Close();
    HANDLE m_map = nullptr;
    uint8_t* m_view = nullptr;
    HANDLE m_req = nullptr;
    HANDLE m_resp = nullptr;
    HANDLE m_ready = nullptr;
    HANDLE m_shutdown = nullptr;
};
