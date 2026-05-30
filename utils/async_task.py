# ── 비동기 태스크 (YOLO·FER 스레드 분리) ─────────────────────────────────────
import threading

class AsyncTask:
    """백그라운드 스레드에서 함수를 실행하고 최신 결과를 캐싱."""
    def __init__(self):
        self.result = None
        self._lock  = threading.Lock()
        self._busy  = False

    def run(self, fn, *args):
        if self._busy:
            return
        self._busy = True
        threading.Thread(target=self._worker, args=(fn,) + args, daemon=True).start()

    def _worker(self, fn, *args):
        try:    r = fn(*args)
        except: r = None
        with self._lock:
            self.result = r
        self._busy = False

    def get(self):
        with self._lock:
            return self.result