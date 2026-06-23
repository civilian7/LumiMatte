//
// ipc_channel.cpp
//
#define NOMINMAX
#include "ipc_channel.h"

IpcChannel::~IpcChannel()
{
    Close();
}

void IpcChannel::Close()
{
    if (m_view)
    {
        UnmapViewOfFile(m_view);
        m_view = nullptr;
    }
    for (HANDLE* h : { &m_map, &m_req, &m_resp, &m_ready, &m_shutdown })
    {
        if (*h)
        {
            CloseHandle(*h);
            *h = nullptr;
        }
    }
}

bool IpcChannel::CreateServerSide(const std::wstring& base)
{
    Close();
    const DWORD total = (DWORD)MatteIpcLayout::TotalBytes();
    m_map = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, total, MatteShmName(base).c_str());
    if (!m_map)
    {
        return false;
    }

    m_view = (uint8_t*)MapViewOfFile(m_map, FILE_MAP_ALL_ACCESS, 0, 0, total);
    if (!m_view)
    {
        return false;
    }
    ZeroMemory(m_view, total);

    // req/resp/shutdown = auto-reset, ready = manual-reset
    m_req = CreateEventW(nullptr, FALSE, FALSE, MatteReqName(base).c_str());
    m_resp = CreateEventW(nullptr, FALSE, FALSE, MatteRespName(base).c_str());
    m_shutdown = CreateEventW(nullptr, FALSE, FALSE, MatteShutdownName(base).c_str());
    m_ready = CreateEventW(nullptr, TRUE, FALSE, MatteReadyName(base).c_str());
    return m_req && m_resp && m_shutdown && m_ready;
}

bool IpcChannel::OpenClientSide(const std::wstring& base)
{
    Close();
    const DWORD total = (DWORD)MatteIpcLayout::TotalBytes();
    m_map = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, MatteShmName(base).c_str());
    if (!m_map)
    {
        return false;
    }

    m_view = (uint8_t*)MapViewOfFile(m_map, FILE_MAP_ALL_ACCESS, 0, 0, total);
    if (!m_view)
    {
        return false;
    }

    m_req = OpenEventW(EVENT_ALL_ACCESS, FALSE, MatteReqName(base).c_str());
    m_resp = OpenEventW(EVENT_ALL_ACCESS, FALSE, MatteRespName(base).c_str());
    m_shutdown = OpenEventW(EVENT_ALL_ACCESS, FALSE, MatteShutdownName(base).c_str());
    m_ready = OpenEventW(EVENT_ALL_ACCESS, FALSE, MatteReadyName(base).c_str());
    return m_req && m_resp && m_shutdown && m_ready;
}
