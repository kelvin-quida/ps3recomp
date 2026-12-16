/* Win32 host for the asynchronous cellOskDialog lifecycle. */
#include "osk_native.h"
#if defined(_WIN32) && defined(PS3RECOMP_NATIVE_OSK)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdlib.h>

enum { INPUT_ID = 100, CLOSE_DIALOG = WM_APP + 1 };
static SRWLOCK window_lock = SRWLOCK_INIT;
static HWND active_window;
static uint64_t active_token;

static HWND control(HWND dialog, DWORD ex, const wchar_t* cls, const wchar_t* text,
                    DWORD style, int id, RECT bounds)
{
    MapDialogRect(dialog, &bounds);
    HWND widget = CreateWindowExW(ex, cls, text, WS_CHILD | WS_VISIBLE | style,
        bounds.left, bounds.top, bounds.right - bounds.left, bounds.bottom - bounds.top,
        dialog, (HMENU)(INT_PTR)id, GetModuleHandleW(NULL), NULL);
    if (widget) SendMessageW(widget, WM_SETFONT, (WPARAM)GetStockObject(DEFAULT_GUI_FONT), TRUE);
    return widget;
}

static INT_PTR CALLBACK dialog_proc(HWND dialog, UINT message, WPARAM wp, LPARAM lp)
{
    OskNativeRequest* request = (OskNativeRequest*)GetWindowLongPtrW(dialog, DWLP_USER);
    switch (message) {
    case WM_INITDIALOG: {
        request = (OskNativeRequest*)lp;
        SetWindowLongPtrW(dialog, DWLP_USER, (LONG_PTR)request);
        HWND label = control(dialog, 0, L"STATIC", (const wchar_t*)request->message,
                             SS_LEFT, -1, (RECT){8, 8, 252, 30});
        HWND input = control(dialog, WS_EX_CLIENTEDGE, L"EDIT", (const wchar_t*)request->initial,
                             WS_TABSTOP | ES_AUTOHSCROLL | ((request->panels & 0x20000000u) ? ES_PASSWORD : 0),
                             INPUT_ID, (RECT){8, 34, 252, 51});
        HWND ok = control(dialog, 0, L"BUTTON", L"OK", WS_TABSTOP | BS_DEFPUSHBUTTON,
                          IDOK, (RECT){144, 59, 195, 75});
        HWND cancel = control(dialog, 0, L"BUTTON", L"Cancel", WS_TABSTOP | BS_PUSHBUTTON,
                              IDCANCEL, (RECT){201, 59, 252, 75});
        if (!label || !input || !ok || !cancel) {
            EndDialog(dialog, -1);
            return TRUE;
        }
        SendMessageW(input, EM_SETLIMITTEXT, request->limit ? request->limit : 1, 0);
        if (!request->limit) SendMessageW(input, EM_SETREADONLY, TRUE, 0);
        SendMessageW(dialog, DM_SETDEFID, IDOK, 0);
        AcquireSRWLockExclusive(&window_lock);
        active_window = dialog;
        active_token = request->token;
        ReleaseSRWLockExclusive(&window_lock);
        osk_native_did_open(request->token);
        if (!osk_native_is_open(request->token)) {
            EndDialog(dialog, -1);
            return TRUE;
        }
        SetForegroundWindow(dialog);
        SetFocus(input);
        SendMessageW(input, EM_SETSEL, 0, -1);
        return FALSE;
    }
    case WM_COMMAND:
        if (LOWORD(wp) == IDOK) {
            wchar_t value[513];
            int length = GetDlgItemTextW(dialog, INPUT_ID, value, 513);
            osk_native_did_finish(request->token, 0, (const uint16_t*)value, (uint32_t)length);
            EndDialog(dialog, IDOK);
            return TRUE;
        }
        if (LOWORD(wp) != IDCANCEL) break;
        /* fall through */
    case WM_CLOSE:
        osk_native_did_finish(request->token, 1, NULL, 0);
        EndDialog(dialog, IDCANCEL);
        return TRUE;
    case CLOSE_DIALOG:
        EndDialog(dialog, -1);
        return TRUE;
    case WM_NCDESTROY:
        AcquireSRWLockExclusive(&window_lock);
        if (active_window == dialog) {
            active_window = NULL;
            active_token = 0;
        }
        ReleaseSRWLockExclusive(&window_lock);
        break;
    }
    return FALSE;
}

static DWORD WINAPI dialog_thread(void* arg)
{
    OskNativeRequest* request = arg;
    if (osk_native_is_pending(request->token)) {
        DWORD owner_pid = 0;
        HWND owner = GetForegroundWindow();
        if (owner) GetWindowThreadProcessId(owner, &owner_pid);
        if (owner_pid != GetCurrentProcessId()) owner = NULL;

        /* Zeroes denote no menu, the default dialog class, and an empty title
         * after the explicitly terminated UTF-16 title. */
        struct {
            DLGTEMPLATE dialog;
            WORD menu, window_class;
            wchar_t title[32];
        } definition = {0};
        definition.dialog.style = DS_CENTER | WS_POPUP | WS_CAPTION | WS_SYSMENU | DS_MODALFRAME;
        definition.dialog.dwExtendedStyle = WS_EX_TOPMOST;
        definition.dialog.cx = 260;
        definition.dialog.cy = 83;
        lstrcpyW(definition.title, L"MLB Recomp - Text input");
        DialogBoxIndirectParamW(GetModuleHandleW(NULL), &definition.dialog,
                               owner, dialog_proc, (LPARAM)request);
    }
    osk_native_host_closed(request->token);
    free(request);
    return 0;
}

int osk_native_available(void) { return 1; }

void osk_native_open(const OskNativeRequest* request)
{
    OskNativeRequest* copy = malloc(sizeof(*copy));
    if (!copy) {
        osk_native_host_closed(request->token);
        return;
    }
    *copy = *request;
    HANDLE thread = CreateThread(NULL, 0, dialog_thread, copy, 0, NULL);
    if (thread) {
        CloseHandle(thread);
    } else {
        free(copy);
        osk_native_host_closed(request->token);
    }
}

static void post_for_token(uint64_t token, UINT message, WPARAM wp)
{
    AcquireSRWLockShared(&window_lock);
    if (active_window && active_token == token)
        PostMessageW(active_window, message, wp, 0);
    ReleaseSRWLockShared(&window_lock);
}

void osk_native_close(uint64_t token) { post_for_token(token, CLOSE_DIALOG, 0); }
void osk_native_confirm(uint64_t token) { post_for_token(token, WM_COMMAND, IDOK); }
#endif
