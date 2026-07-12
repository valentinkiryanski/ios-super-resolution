// Native Win32 GUI for the Handheld Multi-Frame Super-Resolution port.
//
// - "Select DNGs" : pick up to 10 .dng frames of the same scene.
// - "Process"     : runs the algorithm on a background thread with a live
//                   progress bar, then saves one final (×2, e.g. 48 MP) DNG.
//
// No external UI toolkit — pure Win32 + common controls, reusing the portable
// C++ core. Runs on any Windows PC (CPU); Vulkan (AMD Radeon) is opt-in.
//
#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <string>
#include <vector>
#include <mutex>
#include <thread>

#include "core/pipeline.h"
#include "core/raw_io.h"

#pragma comment(lib, "comctl32.lib")
#pragma comment(lib, "comdlg32.lib")

using namespace hhsr;

enum {
    ID_SELECT = 1001,
    ID_PROCESS = 1002,
    ID_GPU = 1003,
    ID_LIST = 1004,
    ID_PROGRESS = 1005,
    ID_STATUS = 1006,
};
#define WM_APP_PROGRESS (WM_APP + 1)
#define WM_APP_DONE     (WM_APP + 2)

struct AppState {
    HWND hwnd = nullptr, hList = nullptr, hProgress = nullptr, hStatus = nullptr;
    HWND hSelect = nullptr, hProcess = nullptr, hGpu = nullptr;
    std::vector<std::string> paths;
    std::string outPath;
    std::mutex mtx;
    std::string status;
    int outW = 0, outH = 0;
    bool busy = false;
    bool useGpu = false;
};
static AppState g;

static void setStatus(const std::string& s) {
    if (g.hStatus) SetWindowTextA(g.hStatus, s.c_str());
}

// Parse the OFN_ALLOWMULTISELECT buffer into absolute paths.
static std::vector<std::string> parseMultiSelect(const char* buf) {
    std::vector<std::string> out;
    std::string dir = buf;
    const char* p = buf + dir.size() + 1;
    if (*p == 0) {                       // single selection: `dir` is a full path
        out.push_back(dir);
    } else {
        while (*p) {                     // multi: dir \0 file1 \0 file2 \0 ... \0\0
            std::string f = p;
            out.push_back(dir + "\\" + f);
            p += f.size() + 1;
        }
    }
    return out;
}

static void doSelect() {
    char buf[16384] = {0};
    OPENFILENAMEA ofn = {0};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = g.hwnd;
    ofn.lpstrFilter = "DNG / RAW files\0*.dng;*.DNG;*.arw;*.cr2;*.nef\0All files\0*.*\0";
    ofn.lpstrFile = buf;
    ofn.nMaxFile = sizeof(buf);
    ofn.lpstrTitle = "Select up to 10 DNG frames";
    ofn.Flags = OFN_ALLOWMULTISELECT | OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    if (!GetOpenFileNameA(&ofn)) return;

    g.paths = parseMultiSelect(buf);
    if (g.paths.size() > 10) {
        g.paths.resize(10);
        MessageBoxA(g.hwnd, "More than 10 files selected — using the first 10.",
                    "Notice", MB_OK | MB_ICONINFORMATION);
    }
    SendMessageA(g.hList, LB_RESETCONTENT, 0, 0);
    for (const auto& p : g.paths) {
        size_t s = p.find_last_of("\\/");
        std::string name = (s == std::string::npos) ? p : p.substr(s + 1);
        SendMessageA(g.hList, LB_ADDSTRING, 0, (LPARAM)name.c_str());
    }
    setStatus(std::to_string(g.paths.size()) + " frame(s) selected. Click Process.");
    EnableWindow(g.hProcess, g.paths.size() >= 2);
}

static bool askSavePath(std::string& out) {
    char buf[MAX_PATH] = "handheld_sr_x2.dng";
    OPENFILENAMEA ofn = {0};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = g.hwnd;
    ofn.lpstrFilter = "DNG files\0*.dng\0All files\0*.*\0";
    ofn.lpstrFile = buf;
    ofn.nMaxFile = sizeof(buf);
    ofn.lpstrDefExt = "dng";
    ofn.lpstrTitle = "Save super-resolved DNG";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
    if (!GetSaveFileNameA(&ofn)) return false;
    out = buf;
    return true;
}

static void workerRun() {
    Config cfg;
    cfg.scale = 2.0f;                    // ×2 → 12 MP burst yields a 48 MP DNG
    cfg.bayer_mode = true;
    cfg.use_gpu = g.useGpu;              // captured on the UI thread

    {
        std::lock_guard<std::mutex> lk(g.mtx);
        g.status = "Decoding DNG frames...";
    }
    PostMessageA(g.hwnd, WM_APP_PROGRESS, 0, 0);

    std::vector<Image> burst = load_raw_burst(g.paths, cfg);
    if (burst.empty()) {
        PostMessageA(g.hwnd, WM_APP_DONE, 0, 0);
        return;
    }
    g.outW = (int)(cfg.scale * burst[0].w);
    g.outH = (int)(cfg.scale * burst[0].h);

    ProgressFn progress = [&](const std::string& stage, float f) {
        {
            std::lock_guard<std::mutex> lk(g.mtx);
            g.status = std::to_string((int)(f * 100)) + "% - " + stage;
        }
        PostMessageA(g.hwnd, WM_APP_PROGRESS, (WPARAM)(int)(f * 100), 0);
    };

    Image preview = process_burst_to_dng(burst, cfg, g.outPath, progress);
    PostMessageA(g.hwnd, WM_APP_DONE, (WPARAM)(preview.w > 0 ? 1 : 0), 0);
}

static void doProcess() {
    if (g.paths.size() < 2) {
        MessageBoxA(g.hwnd, "Select at least 2 DNG frames of the same scene.",
                    "Not enough frames", MB_OK | MB_ICONWARNING);
        return;
    }
    if (!askSavePath(g.outPath)) return;

    g.useGpu = (SendMessageA(g.hGpu, BM_GETCHECK, 0, 0) == BST_CHECKED);
    g.busy = true;
    EnableWindow(g.hSelect, FALSE);
    EnableWindow(g.hProcess, FALSE);
    SendMessageA(g.hProgress, PBM_SETPOS, 0, 0);

    std::thread(workerRun).detach();
}

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE: {
        g.hwnd = hwnd;
        g.hSelect = CreateWindowA("BUTTON", "Select DNGs (up to 10)", WS_CHILD | WS_VISIBLE,
                                  20, 20, 220, 32, hwnd, (HMENU)ID_SELECT, nullptr, nullptr);
        g.hGpu = CreateWindowA("BUTTON", "Use GPU (Vulkan)", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
                               260, 24, 180, 24, hwnd, (HMENU)ID_GPU, nullptr, nullptr);
        g.hList = CreateWindowA("LISTBOX", "", WS_CHILD | WS_VISIBLE | WS_BORDER | WS_VSCROLL | LBS_NOSEL,
                                20, 64, 540, 200, hwnd, (HMENU)ID_LIST, nullptr, nullptr);
        g.hProgress = CreateWindowExA(0, PROGRESS_CLASSA, "", WS_CHILD | WS_VISIBLE,
                                      20, 278, 540, 24, hwnd, (HMENU)ID_PROGRESS, nullptr, nullptr);
        SendMessageA(g.hProgress, PBM_SETRANGE, 0, MAKELPARAM(0, 100));
        g.hStatus = CreateWindowA("STATIC", "Select 2-10 DNG frames of the same scene to begin.",
                                  WS_CHILD | WS_VISIBLE, 20, 312, 540, 24, hwnd, (HMENU)ID_STATUS, nullptr, nullptr);
        g.hProcess = CreateWindowA("BUTTON", "Process → Save 48 MP DNG", WS_CHILD | WS_VISIBLE,
                                   20, 346, 540, 40, hwnd, (HMENU)ID_PROCESS, nullptr, nullptr);
        EnableWindow(g.hProcess, FALSE);
        return 0;
    }
    case WM_COMMAND:
        if (g.busy) return 0;
        if (LOWORD(wp) == ID_SELECT) doSelect();
        else if (LOWORD(wp) == ID_PROCESS) doProcess();
        return 0;

    case WM_APP_PROGRESS: {
        SendMessageA(g.hProgress, PBM_SETPOS, (WPARAM)wp, 0);
        std::string s;
        { std::lock_guard<std::mutex> lk(g.mtx); s = g.status; }
        setStatus(s);
        return 0;
    }
    case WM_APP_DONE: {
        g.busy = false;
        EnableWindow(g.hSelect, TRUE);
        EnableWindow(g.hProcess, g.paths.size() >= 2);
        if (wp) {
            SendMessageA(g.hProgress, PBM_SETPOS, 100, 0);
            std::string m = "Saved " + std::to_string(g.outW) + "x" + std::to_string(g.outH) +
                            " DNG to:\n" + g.outPath;
            setStatus("Done. " + std::to_string(g.outW) + "x" + std::to_string(g.outH) + " DNG saved.");
            MessageBoxA(hwnd, m.c_str(), "Success", MB_OK | MB_ICONINFORMATION);
        } else {
            setStatus("Failed. Check the files are valid DNGs (LibRaw enabled?).");
            MessageBoxA(hwnd, "Processing failed. Ensure the inputs are valid DNGs and that "
                              "the app was built with LibRaw.", "Error", MB_OK | MB_ICONERROR);
        }
        return 0;
    }
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE, LPSTR, int nShow) {
    INITCOMMONCONTROLSEX icc = {sizeof(icc), ICC_PROGRESS_CLASS | ICC_STANDARD_CLASSES};
    InitCommonControlsEx(&icc);

    WNDCLASSA wc = {0};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
    wc.lpszClassName = "HandheldSRWindow";
    RegisterClassA(&wc);

    HWND hwnd = CreateWindowA("HandheldSRWindow", "Handheld Multi-Frame Super-Resolution (x2)",
                              WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
                              CW_USEDEFAULT, CW_USEDEFAULT, 600, 440,
                              nullptr, nullptr, hInst, nullptr);
    ShowWindow(hwnd, nShow);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessage(&msg, nullptr, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessage(&msg);
    }
    return 0;
}
