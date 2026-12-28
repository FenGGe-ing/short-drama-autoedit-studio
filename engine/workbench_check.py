"""No-window WebView2 self-test. Load the packaged UI and require a completed settings round trip."""
import tempfile
import threading
import time


class ReadOnlyBridge:
    def __init__(self, api):
        self._api = api
        self._initial = None
        self._confirmed = threading.Event()

    def get_initial_state(self):
        state = self._api.get_initial_state()
        self._initial = state["preferences"]["ui_theme"]
        return state

    def get_desktop_backdrop(self):
        return self._api.get_desktop_backdrop()

    def window_set_theme(self, theme):
        # The initial theme is queued only after the real page has consumed its settings.
        ok = self._initial in ("dark", "light") and theme == self._initial
        if ok:
            self._confirmed.set()
        return {"ok": ok}


def check(index_html, api):
    import webview
    from webview import http

    gui = webview.initialize("edgechromium")
    if not gui.is_chromium:
        return False
    from System.Threading import ApartmentState, Thread, ThreadStart
    from System.Windows.Forms import Application, Timer

    bridge = ReadOnlyBridge(api)
    window = webview.create_window("工作台自检", url=index_html, js_api=bridge,
        hidden=True, transparent=False, focus=False, frameless=True, easy_drag=False,
        width=1180, height=760)
    http.start_global_server(urls=[window.original_url])
    if not window._initialize(gui, server_args={}):
        return False

    confirmed = threading.Event()

    def render():
        form = timer = None
        try:
            with tempfile.TemporaryDirectory(prefix="autoedit-webview-", ignore_cleanup_errors=True) as cache:
                # pywebview.start() calls Show()/Hide() even for hidden windows.
                # Construct only the host and pump its STA message loop, with no visible form.
                form = gui.BrowserView.BrowserForm(window, cache)
                gui.BrowserView.instances[window.uid] = form
                _ = form.webview.Handle
                deadline = time.monotonic() + 22
                timer = Timer()

                def tick(_sender, _event):
                    if form.Visible or time.monotonic() >= deadline:
                        Application.ExitThread()
                    elif bridge._confirmed.is_set() and window.events.loaded.is_set():
                        confirmed.set()
                        Application.ExitThread()

                timer.Interval = 75
                timer.Tick += tick
                timer.Start()
                Application.Run()
                timer.Stop()
                timer.Dispose()
                timer = None
                form.browser.clear_user_data()
                form.Dispose()
                form = None
        except Exception:
            confirmed.clear()
        finally:
            gui.BrowserView.instances.pop(window.uid, None)
            if timer is not None:
                timer.Stop()
                timer.Dispose()
            if form is not None:
                form.Dispose()

    thread = Thread(ThreadStart(render))
    thread.SetApartmentState(ApartmentState.STA)
    thread.IsBackground = True
    thread.Start()
    deadline = time.monotonic() + 28
    while thread.IsAlive and time.monotonic() < deadline:
        thread.Join(100)
    return not thread.IsAlive and confirmed.is_set()
