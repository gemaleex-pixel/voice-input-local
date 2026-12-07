"""Голосовой ввод — локальное распознавание речи в любое активное поле Windows.

Режим: push-to-talk (держать кнопку). Модель: faster-whisper (CUDA, при сбое — CPU).
Вставка: буфер обмена + Ctrl+V с восстановлением прежнего содержимого.

Публичная сборка. Распознавание идёт только на этом компьютере. В сеть уходит
единственный запрос — скачивание модели при первом запуске или при выборе ещё
не скачанной модели. Установка — INSTALL_AI.md, ограничения — README.md,
данные и хуки — PRIVACY.md.

Необязательные переменные окружения:
  VOICEINPUT_HOME         папка для config.json и app.log (по умолчанию — папка программы)
  VOICEINPUT_CUDA_DIRS    доп. папки с cublas64_12.dll / cudnn64_9.dll, через «;»
  VOICEINPUT_LOG_TEXT=1   писать в журнал распознанный текст (по умолчанию только длина)
  VOICEINPUT_NO_HOOKS=1   не ставить глобальные хуки (диагностика)
  VOICEINPUT_SKIP_MODEL=1 не загружать модель при старте (диагностика)
  VOICEINPUT_SELFTEST_MS  закрыть окно через N мс (автоматическая проверка)
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import logging
import logging.handlers
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

from window_position import clamp_position, format_geometry, monitor_rects

import numpy as np
import pyperclip
import sounddevice as sd

APP_VERSION = "0.3-public"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_RATE = 16000
MODELS = ["base", "small", "medium", "large-v3"]
# размер файла модели в кэше Hugging Face (первая загрузка идёт по сети)
MODEL_SIZES = {"base": "142 МБ", "small": "464 МБ", "medium": "1,5 ГБ", "large-v3": "3 ГБ"}
# размер плавающего окна; применяется и при привязке позиции к мониторам
WINDOW_SIZE = (236, 52)

_DLL_HANDLES: list = []
LOG_LEVEL = logging.DEBUG if os.environ.get("VOICEINPUT_DEBUG") else logging.INFO


def _state_dir() -> str:
    """Папка для config.json и app.log.

    Портативный режим: рядом с программой. Если папка только для чтения
    (установка в Program Files), берётся %APPDATA%\\VoiceInput.
    VOICEINPUT_HOME переопределяет оба варианта.
    """
    override = os.environ.get("VOICEINPUT_HOME")
    if override:
        os.makedirs(override, exist_ok=True)
        return override
    probe = os.path.join(APP_DIR, ".write-test")
    try:
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("ok")
        os.unlink(probe)
        return APP_DIR
    except OSError:
        target = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "VoiceInput")
        os.makedirs(target, exist_ok=True)
        return target


STATE_DIR = _state_dir()
CONFIG_PATH = os.path.join(STATE_DIR, "config.json")
LOG_PATH = os.path.join(STATE_DIR, "app.log")


def _bootstrap_cuda_dirs() -> list[str]:
    """Подключает cuBLAS/cuDNN для GPU-режима, если они есть на этом компьютере.

    Ищутся нейтральные места: pip-пакеты nvidia-*-cu12 текущего окружения,
    каталоги из VOICEINPUT_CUDA_DIRS и подпапка cuda рядом с программой.
    Если ничего не найдено, приложение работает на CPU и сообщает об этом в окне.
    """
    import site

    dirs: list[str] = []
    roots: list[str] = []
    try:
        roots.extend(site.getsitepackages())
    except Exception:  # noqa: BLE001
        pass
    try:
        roots.append(site.getusersitepackages())
    except Exception:  # noqa: BLE001
        pass
    roots.append(os.path.join(sys.prefix, "Lib", "site-packages"))
    for root in dict.fromkeys(p for p in roots if p and os.path.isdir(p)):
        for sub in ("cublas", "cudnn", "cuda_nvrtc"):
            candidate = os.path.join(root, "nvidia", sub, "bin")
            if os.path.isdir(candidate) and candidate not in dirs:
                dirs.append(candidate)
    for extra in (os.environ.get("VOICEINPUT_CUDA_DIRS") or "").split(os.pathsep):
        extra = extra.strip()
        if extra and os.path.isdir(extra) and extra not in dirs:
            dirs.append(extra)
    local_cuda = os.path.join(APP_DIR, "cuda")
    if os.path.isdir(local_cuda) and local_cuda not in dirs:
        dirs.append(local_cuda)
    for path in dirs:
        try:
            _DLL_HANDLES.append(os.add_dll_directory(path))
        except OSError:
            pass
    if dirs:
        os.environ["PATH"] = os.pathsep.join(dirs) + os.pathsep + os.environ.get("PATH", "")
    return dirs


CUDA_DIRS = _bootstrap_cuda_dirs()

DEFAULTS = {
    # публичная сборка: запись — удержание F8, отправка по умолчанию выключена
    "trigger": {"buttons": [], "keys": ["f8"]},
    "send_trigger": {"buttons": [], "keys": []},
    "model": "small",
    "language": "ru",
    "input_device": None,
    "input_device_name": None,
    "insert_mode": "paste",
    "ignore_injected": True,
    "send_button": "middle",
    "send_tap": "double",
    "send_key": "enter",
    "opacity": 1.0,
    "pos": [80, 80],
    "autostart": False,
}

COLORS = {
    "idle": "#8a8a8a",
    "rec": "#e53935",
    "work": "#f9a825",
    "ok": "#43a047",
    "err": "#d81b60",
}

_log_handler = logging.handlers.RotatingFileHandler(
    LOG_PATH, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
)
_log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logging.basicConfig(level=LOG_LEVEL, handlers=[_log_handler])
# распознанный текст — личные данные, поэтому по умолчанию в журнал пишется только длина
LOG_TEXT = os.environ.get("VOICEINPUT_LOG_TEXT") == "1"


# ---------------------------------------------------------------- настройки
def load_config() -> dict:
    cfg = dict(DEFAULTS)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
            cfg.update(json.load(fh))
    except FileNotFoundError:
        save_config(cfg)
    except Exception as exc:  # noqa: BLE001
        logging.warning("config read failed: %s", exc)
    return cfg


def save_config(cfg: dict) -> None:
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, CONFIG_PATH)


# ---------------------------------------------------------------- хук мыши
WM_XBUTTONDOWN, WM_XBUTTONUP = 0x020B, 0x020C
WM_MBUTTONDOWN, WM_MBUTTONUP = 0x0207, 0x0208
WM_LBUTTONDOWN, WM_LBUTTONUP = 0x0201, 0x0202
WM_RBUTTONDOWN, WM_RBUTTONUP = 0x0204, 0x0205
DOWN_EVENTS = (WM_XBUTTONDOWN, WM_MBUTTONDOWN, WM_LBUTTONDOWN, WM_RBUTTONDOWN)
WH_MOUSE_LL = 14
XBUTTON_NAMES = {1: "x1", 2: "x2"}


class MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wt.POINT),
        ("mouseData", wt.DWORD),
        ("flags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class MouseHook(threading.Thread):
    """Ловит кнопки мыши; умеет гасить событие, если оно часть комбинации."""

    def __init__(self, sink: "queue.Queue[tuple[str, str]]"):
        super().__init__(daemon=True)
        self.sink = sink
        self.pressed: set[str] = set()
        self.swallowed: set[str] = set()
        self.suppress_policy = None  # callable(button, kind, pressed) -> bool
        self.ready = threading.Event()
        self._proc = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, ctypes.c_int, wt.WPARAM, wt.LPARAM
        )(self._callback)
        self._user32 = ctypes.windll.user32
        self._user32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                wt.WPARAM, wt.LPARAM]
        self._user32.CallNextHookEx.restype = ctypes.c_ssize_t
        self._user32.SetWindowsHookExW.argtypes = [ctypes.c_int, ctypes.c_void_p,
                                                  ctypes.c_void_p, wt.DWORD]
        self._user32.SetWindowsHookExW.restype = ctypes.c_void_p

    def _callback(self, code, wparam, lparam):  # noqa: ANN001
        if code == 0:
            try:
                info = ctypes.cast(lparam, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                button = None
                if wparam in (WM_XBUTTONDOWN, WM_XBUTTONUP):
                    button = XBUTTON_NAMES.get((info.mouseData >> 16) & 0xFFFF)
                elif wparam in (WM_MBUTTONDOWN, WM_MBUTTONUP):
                    button = "middle"
                elif wparam in (WM_LBUTTONDOWN, WM_LBUTTONUP):
                    button = "left"
                elif wparam in (WM_RBUTTONDOWN, WM_RBUTTONUP):
                    button = "right"
                if button:
                    kind = "down" if wparam in DOWN_EVENTS else "up"
                    injected = bool(info.flags & 0x1)  # LLMHF_INJECTED
                    if kind == "down":
                        self.pressed.add(button)
                    else:
                        self.pressed.discard(button)
                    swallowed = False
                    if self.suppress_policy is not None:
                        try:
                            swallowed = bool(self.suppress_policy(button, kind, set(self.pressed)))
                        except Exception:  # noqa: BLE001
                            swallowed = False
                    if swallowed:
                        if kind == "down":
                            self.swallowed.add(button)
                    elif kind == "up" and button in self.swallowed:
                        self.swallowed.discard(button)
                        swallowed = True
                    logging.info("mouse event: %s %s injected=%s%s", button, kind, injected,
                                 " (подавлено для окон)" if swallowed else "")
                    # событие всё равно отдаём приложению: оно ведёт состояние комбинации
                    self.sink.put((kind, button + ("|inj" if injected else "")))
                    if swallowed:
                        return 1
            except Exception:  # noqa: BLE001
                pass
        return self._user32.CallNextHookEx(None, code, wparam, lparam)

    def run(self) -> None:
        self.ready.set()
        self.hook = self._user32.SetWindowsHookExW(WH_MOUSE_LL, self._proc, None, 0)
        if not self.hook:
            logging.error("mouse hook failed: %s", ctypes.GetLastError())
            return
        logging.info("mouse hook installed")
        msg = wt.MSG()
        while self._user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            self._user32.TranslateMessage(ctypes.byref(msg))
            self._user32.DispatchMessageW(ctypes.byref(msg))


# ---------------------------------------------------------------- звук
def _resample(x: np.ndarray, sr_from: int, sr_to: int = SAMPLE_RATE) -> np.ndarray:
    if sr_from == sr_to or x.size == 0:
        return x.astype(np.float32, copy=False)
    n = max(1, int(round(x.size * sr_to / sr_from)))
    src = np.linspace(0.0, x.size - 1, n)
    return np.interp(src, np.arange(x.size), x).astype(np.float32)


def resolve_input_device(device, name: str | None = None):  # noqa: ANN001, ANN201
    """Возвращает номер входного устройства или None (системное по умолчанию).

    Если задано имя, ищем устройство по части имени: у Bluetooth-гарнитур индекс
    меняется при каждом подключении, а имя остаётся. Среди совпадений берём
    вариант с наибольшей частотой дискретизации (у гарнитур бывают 8 кГц и 44,1 кГц).
    """
    if name:
        matches = []
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if dev["max_input_channels"] > 0 and name.lower() in dev["name"].lower():
                    matches.append((int(dev["default_samplerate"]), idx))
        except Exception:  # noqa: BLE001
            matches = []
        if matches:
            # у Bluetooth-гарнитур микрофон живёт в режиме wideband (16 кГц),
            # а «наушниковые» входы 44,1/48 кГц отдают тишину
            order = {16000: 0, 48000: 1, 44100: 2, 8000: 3}
            matches.sort(key=lambda item: (order.get(item[0], 9), -item[0]))
            return matches[0][1]
        logging.warning("устройство «%s» не найдено — беру системное по умолчанию", name)
    if device is not None:
        return int(device)
    try:
        default_in = sd.default.device[0]
        if default_in is not None and int(default_in) >= 0:
            return int(default_in)
    except Exception:  # noqa: BLE001
        pass
    try:
        info = sd.query_devices(kind="input")
        return int(info["index"]) if "index" in info else None
    except Exception:  # noqa: BLE001
        return None


def input_device_info(device, name: str | None = None):  # noqa: ANN001, ANN201
    idx = resolve_input_device(device, name)
    if idx is None:
        return sd.query_devices(kind="input")
    return sd.query_devices(idx)


class Recorder:
    def __init__(self) -> None:
        self.stream: sd.InputStream | None = None
        self.chunks: list[np.ndarray] = []
        self.sr = SAMPLE_RATE

    def start(self, device, name: str | None = None) -> None:  # noqa: ANN001
        """Открывает поток в фоне: у Bluetooth-гарнитуры это занимает до секунды,
        и блокировать обработку кнопки нельзя."""
        if getattr(self, "_opener", None) is not None and self._opener.is_alive():
            raise RuntimeError("предыдущий микрофон ещё закрывается")
        self.chunks = []
        self._ready = threading.Event()
        self._close_requested = threading.Event()
        self._error: Exception | None = None
        idx = resolve_input_device(device, name)
        info = input_device_info(device, name)
        self.sr = int(info["default_samplerate"] or SAMPLE_RATE)

        def open_stream() -> None:
            com_initialized = False
            try:
                com_initialized = ctypes.windll.ole32.CoInitializeEx(None, 0) in (0, 1)
                stream = None
                try:
                    stream = sd.InputStream(
                        samplerate=self.sr, channels=1, dtype="float32", device=idx,
                        callback=self._cb,
                    )
                    stream.start()
                except Exception:  # noqa: BLE001
                    if stream is not None:
                        stream.close()
                    if idx is None:
                        raise
                    logging.warning("микрофон %s недоступен — откат на системный", idx)
                    stream = sd.InputStream(
                        samplerate=self.sr, channels=1, dtype="float32", device=None,
                        callback=self._cb,
                    )
                    stream.start()
                self.stream = stream
                self._ready.set()
                self._close_requested.wait()
                try:
                    stream.stop()
                finally:
                    stream.close()
                    self.stream = None
            except Exception as exc:  # noqa: BLE001
                self._error = exc
            finally:
                self._ready.set()
                if com_initialized:
                    ctypes.windll.ole32.CoUninitialize()

        self._opener = threading.Thread(target=open_stream, daemon=True)
        self._opener.start()

    def _cb(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            logging.debug("audio status: %s", status)
        self.chunks.append(indata.copy())

    def stop(self) -> np.ndarray:
        opener = getattr(self, "_opener", None)
        if opener is not None:
            self._close_requested.set()
            opener.join(timeout=3.0)  # ждём открытия микрофона в фоне
        if getattr(self, "_error", None) is not None:
            logging.error("микрофон не открылся: %s", self._error)
        if not self.chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(self.chunks).reshape(-1)
        return _resample(audio, self.sr)

    def cancel(self) -> None:
        opener = getattr(self, "_opener", None)
        if opener is not None:
            self._close_requested.set()
            opener.join(timeout=3.0)
        self.chunks = []


# ---------------------------------------------------------------- модель
class Recognizer:
    def __init__(self) -> None:
        self.model = None
        self.name = None
        self.device = None
        self.compute = None
        self.lock = threading.Lock()

    def load(self, name: str) -> tuple[str, str]:
        from faster_whisper import WhisperModel

        with self.lock:
            if self.model is not None and self.name == name:
                return self.device, self.compute
            self.model = None
            try:
                model = WhisperModel(name, device="cuda", compute_type="float16")
                self.device, self.compute = "GPU", "float16"
            except Exception as exc:  # noqa: BLE001
                logging.warning("CUDA load failed (%s) — fallback CPU", exc)
                model = WhisperModel(name, device="cpu", compute_type="int8")
                self.device, self.compute = "CPU", "int8"
            self.model = model
            self.name = name
            return self.device, self.compute

    def transcribe(self, audio: np.ndarray, language: str) -> str:
        if self.model is None or audio.size < SAMPLE_RATE * 0.25:
            return ""
        def run() -> str:
            segments, _info = self.model.transcribe(
                audio, language=language or None, vad_filter=True,
                beam_size=5, condition_on_previous_text=False,
            )
            return " ".join(seg.text.strip() for seg in segments).strip()

        try:
            return run()
        except RuntimeError as exc:
            if self.device != "GPU":
                raise
            logging.warning("GPU inference failed (%s) — fallback CPU", exc)
            from faster_whisper import WhisperModel
            with self.lock:
                self.model = None
                self.model = WhisperModel(self.name, device="cpu", compute_type="int8")
                self.device, self.compute = "CPU", "int8"
            return run()


# ---------------------------------------------------------------- приложение
class VoiceInputApp:
    def __init__(self) -> None:
        self.cfg = load_config()
        self.recorder = Recorder()
        self.recognizer = Recognizer()
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.state = "idle"
        self.recording = False
        self.cancel_flag = False
        self.pressed: set[str] = set()
        self.last_text = ""
        self._capture_cb = None
        self._capture_state = None
        self._capture_label = None
        self.pressed_buttons: set[str] = set()
        self._send_latch = False
        self._stop_timer = None
        self._block_record = False
        self._build_ui()
        self._start_hooks()
        self._load_model_async()
        if os.environ.get("VOICEINPUT_OPEN_SETTINGS"):
            self.root.after(1500, self.open_settings)
        selftest_ms = os.environ.get("VOICEINPUT_SELFTEST_MS")
        if selftest_ms:
            try:
                self.root.after(int(selftest_ms), self.quit)
            except ValueError:
                logging.warning("некорректный VOICEINPUT_SELFTEST_MS=%r", selftest_ms)

    # ------------------------------------------------------------ окно
    def _build_ui(self) -> None:
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", float(self.cfg.get("opacity", 0.93)))
        self.root.configure(bg="#202124")
        # позиция от текущей конфигурации мониторов: сохранённое место могло
        # оказаться на мониторе, которого больше нет (в т.ч. отрицательные координаты)
        x, y = clamp_position(self.cfg.get("pos", [80, 80]), WINDOW_SIZE, monitor_rects())
        self.root.geometry(format_geometry(WINDOW_SIZE[0], WINDOW_SIZE[1], x, y))

        frame = tk.Frame(self.root, bg="#202124", highlightthickness=1,
                         highlightbackground="#3c4043")
        frame.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(frame, width=18, height=18, bg="#202124",
                                highlightthickness=0, cursor="hand2")
        self.lamp = self.canvas.create_oval(3, 3, 15, 15, fill=COLORS["idle"], outline="")
        self.canvas.pack(side="left", padx=(8, 6), pady=8)

        text_box = tk.Frame(frame, bg="#202124")
        text_box.pack(side="left", fill="both", expand=True)
        self.lbl_main = tk.Label(text_box, text="загрузка модели…", fg="#e8eaed",
                                 bg="#202124", font=("Segoe UI", 8), anchor="w")
        self.lbl_main.pack(anchor="w", pady=(7, 0))
        self.lbl_sub = tk.Label(text_box, text="", fg="#9aa0a6", bg="#202124",
                                font=("Segoe UI", 7), anchor="w")
        self.lbl_sub.pack(anchor="w")

        self.btn_gear = tk.Label(frame, text="⚙", fg="#9aa0a6", bg="#202124",
                                 font=("Segoe UI", 11), cursor="hand2")
        self.btn_gear.pack(side="right", padx=(4, 0))
        self.btn_gear.bind("<Button-1>", lambda _e: self.open_settings())

        self.btn_close = tk.Label(frame, text="✕", fg="#9aa0a6", bg="#202124",
                                  font=("Segoe UI", 9), cursor="hand2")
        self.btn_close.pack(side="right", padx=(6, 6))
        self.btn_close.bind("<Button-1>", lambda _e: self.quit())

        for widget in (frame, self.canvas, self.lbl_main, self.lbl_sub):
            widget.bind("<ButtonPress-1>", self._drag_start)
            widget.bind("<B1-Motion>", self._drag_move)
            widget.bind("<ButtonRelease-1>", self._drag_end)

        self.root.after(40, self._poll)

    def _drag_start(self, event) -> None:  # noqa: ANN001
        self._drag_origin = (event.x_root, event.y_root,
                             self.root.winfo_x(), self.root.winfo_y())
        self._dragged = False
        self._drag_active = True

    def _drag_move(self, event) -> None:  # noqa: ANN001
        ox, oy, wx, wy = self._drag_origin
        dx, dy = event.x_root - ox, event.y_root - oy
        if abs(dx) > 3 or abs(dy) > 3:
            self._dragged = True
        self.root.geometry(f"+{wx + dx}+{wy + dy}")

    def _drag_end(self, event) -> None:  # noqa: ANN001
        self._drag_active = False
        if getattr(self, "_dragged", False):
            x, y = clamp_position([self.root.winfo_x(), self.root.winfo_y()],
                                  WINDOW_SIZE, monitor_rects())
            self.cfg["pos"] = [x, y]
            if [x, y] != [self.root.winfo_x(), self.root.winfo_y()]:
                self.root.geometry(f"+{x}+{y}")
            save_config(self.cfg)
        elif event.widget is self.canvas:
            self.toggle_recording()

    # ------------------------------------------------------------ позиция окна
    def _ensure_on_screen(self) -> None:
        """Переносит окно на экран, если место не пересекает ни один монитор.

        Нужен на случай смены раскладки мониторов, пока приложение работает:
        сохранённая позиция указывает на зону с отрицательными координатами или
        на индекс экрана, которых больше нет.
        """
        if getattr(self, "_drag_active", False):
            return  # во время перетаскивания окно «ведёт» курсор — не перехватываем
        try:
            x, y = self.root.winfo_x(), self.root.winfo_y()
        except Exception:  # noqa: BLE001
            return
        safe = clamp_position([x, y], WINDOW_SIZE, monitor_rects())
        if (safe[0], safe[1]) == (x, y):
            return
        logging.info("позиция окна (%d, %d) вне мониторов — переставляю на (%d, %d)",
                     x, y, safe[0], safe[1])
        self.root.geometry(f"+{safe[0]}+{safe[1]}")
        self.cfg["pos"] = [safe[0], safe[1]]
        save_config(self.cfg)

    # ------------------------------------------------------------ состояние
    def set_state(self, state: str, text: str | None = None, sub: str | None = None) -> None:
        self.state = state
        color = {"idle": "idle", "rec": "rec", "work": "work",
                 "ok": "ok", "err": "err"}.get(state, "idle")
        self.canvas.itemconfigure(self.lamp, fill=COLORS[color])
        if text is not None:
            self.lbl_main.configure(text=text)
        if sub is not None:
            self.lbl_sub.configure(text=sub)

    def _model_line(self) -> str:
        name = self.recognizer.name or self.cfg.get("model", "medium")
        device = self.recognizer.device or "…"
        lang = self.cfg.get("language") or "auto"
        return f"{name} · {device} · {lang}"

    def _mic_line(self) -> str:
        try:
            info = input_device_info(self.cfg.get("input_device"), self.cfg.get("input_device_name"))
            sr = int(info["default_samplerate"])
            name = info["name"].split("(")[0].strip()
            warn = " ⚠8к" if sr <= 8000 else ""
            return f"🎤 {name[:24]}{warn}"
        except Exception:  # noqa: BLE001
            return "🎤 по умолчанию"

    def _load_model_async(self) -> None:
        name = self.cfg.get("model", "medium")
        if os.environ.get("VOICEINPUT_SKIP_MODEL") == "1":
            logging.info("загрузка модели пропущена (VOICEINPUT_SKIP_MODEL=1)")
            self.set_state("idle", "модель не загружена", self._mic_line())
            return

        def work() -> None:
            try:
                self.recognizer.load(name)
            except Exception as exc:  # noqa: BLE001
                logging.exception("model load failed")
                self.events.put(("model_error", str(exc)))
            else:
                logging.info("model ready: %s on %s (%s)", name, self.recognizer.device, self.recognizer.compute)
                self.events.put(("model_ready", ""))

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------ хуки
    def _start_hooks(self) -> None:
        self.keyboard = None
        self.mouse_hook = None
        if os.environ.get("VOICEINPUT_NO_HOOKS") == "1":
            # диагностический режим: приложение запускается без глобальных перехватов
            logging.warning("глобальные хуки отключены (VOICEINPUT_NO_HOOKS=1)")
            return
        try:
            import keyboard

            self.keyboard = keyboard
            keyboard.hook(self._on_key_event)
            keyboard.add_hotkey("esc", self._on_escape, suppress=False)
            logging.info("keyboard hook installed")
        except Exception as exc:  # noqa: BLE001
            logging.error("keyboard hook failed: %s", exc)
            self.keyboard = None
        self.mouse_hook = MouseHook(self.events)
        self.mouse_hook.suppress_policy = self._should_suppress
        self.mouse_hook.start()

    def _on_escape(self) -> None:
        if self.recording:
            self.cancel_flag = True
            self._stop_recording()

    def _on_key_event(self, event) -> None:  # noqa: ANN001
        name = (event.name or "").lower()
        if name:
            self.events.put(("key_" + event.event_type, name))

    def _handle_key(self, kind: str, name: str) -> None:
        if kind == "down":
            self.pressed.add(name)
        else:
            self.pressed.discard(name)
        if self._capture_state:
            keys = self._capture_state.setdefault("keys", [])
            if kind == "down" and name not in keys:
                keys.append(name)
                self._update_capture_label()
            elif kind == "up" and keys:
                self._finish_capture()
            return
        self._evaluate()

    # ---- комбинации «кнопка мыши + клавиша» ----------------------------------
    @staticmethod
    def _normalize_trigger(trig) -> dict:  # noqa: ANN001
        """Приводит любой старый формат к {'buttons': [...], 'keys': [...]}."""
        if not isinstance(trig, dict):
            return {"buttons": [], "keys": []}
        buttons: list[str] = [str(b).lower() for b in trig.get("buttons", [])]
        if trig.get("kind") == "mouse" and trig.get("button"):
            buttons = [str(trig["button"]).lower()]
        if trig.get("kind") == "keys":
            return {"buttons": [], "keys": [str(k).lower() for k in trig.get("combo", [])]}
        keys = [str(k).lower() for k in trig.get("keys", [])]
        if trig.get("mouse"):
            buttons.append(str(trig["mouse"]).lower())
        return {"buttons": buttons, "keys": keys}

    def _is_active(self, trig) -> bool:  # noqa: ANN001
        norm = self._normalize_trigger(trig)
        buttons, keys = norm["buttons"], norm["keys"]
        if not buttons and not keys:
            return False
        if any(btn not in self.pressed_buttons for btn in buttons):
            return False
        return all(key in self.pressed for key in keys)

    def _should_suppress(self, button: str, kind: str, pressed: set[str]) -> bool:
        """Гасим второй клик комбинации, чтобы не открывалось меню/автопрокрутка."""
        if self._capture_state or button == "left":
            return False
        for key in ("trigger", "send_trigger"):
            trig = self.cfg.get(key) or {}
            buttons = self._normalize_trigger(trig)["buttons"]
            if button not in buttons:
                continue
            others = [b for b in buttons if b != button]
            # одиночная кнопка занята целиком; в комбинации — только когда вторая уже зажата
            if not others or all(b in pressed for b in others):
                return True
        return False

    def _evaluate(self) -> None:
        if self._capture_state:
            return
        send_trig = self.cfg.get("send_trigger") or {}
        send_on = self._is_active(send_trig) if send_trig else False
        if send_on and not self._send_latch:
            self._send_latch = True
            if time.time() - getattr(self, "_last_send", 0.0) >= 0.5:  # защита от дребезга
                self._last_send = time.time()
                logging.info("send combo active")
                if self.recording:
                    self.cancel_flag = True
                    self._stop_recording()
                self._send_key()
                self._block_record = True  # пока кнопка не отпущена, запись не начинаем
        if not send_on:
            self._send_latch = False
        if send_on:
            return
        active = self._is_active(self.cfg.get("trigger", {}))
        if not active:
            self._block_record = False
        if active:
            if self._stop_timer is not None:
                self.root.after_cancel(self._stop_timer)
                self._stop_timer = None
            if not self.recording and not self._block_record:
                self._press_ts = time.time()
                logging.info("trigger active")
                self._start_recording()
        elif self.recording and self._stop_timer is None:
            # боковая кнопка дребезжит: даём 150 мс на «перезахват», иначе запись рвётся
            self._stop_timer = self.root.after(150, self._delayed_stop)

    def _delayed_stop(self) -> None:
        self._stop_timer = None
        if self.recording and not self._is_active(self.cfg.get("trigger", {})):
            self._stop_recording()

    def _on_mouse(self, kind: str, button: str) -> None:
        injected = button.endswith("|inj")
        button = button.replace("|inj", "")
        if injected and self.cfg.get("ignore_injected", True):
            return
        if kind == "down":
            self.pressed_buttons.add(button)
        else:
            self.pressed_buttons.discard(button)
        if self._capture_state:
            if kind == "down":
                buttons = self._capture_state.setdefault("buttons", [])
                if button not in buttons:
                    buttons.append(button)
                self._update_capture_label()
                if len(buttons) >= 2:
                    self._finish_capture()
            elif self._capture_state.get("buttons"):
                self._finish_capture()
            return
        self._evaluate()

    def _mouse_name(self, button: str) -> str:
        return {"left": "ЛКМ", "right": "ПКМ", "middle": "средняя",
                "x1": "назад (X1)", "x2": "вперёд (X2)"}.get(button, button)

    def _trigger_text(self, trig) -> str:  # noqa: ANN001
        norm = self._normalize_trigger(trig)
        parts = [self._mouse_name(b) for b in norm["buttons"]]
        parts.extend(k.upper() if len(k) == 1 else k.capitalize() for k in norm["keys"])
        return " + ".join(parts) if parts else "не задана"

    def _start_capture(self, target: str, label_var) -> None:  # noqa: ANN001
        self._capture_state = {"target": target, "buttons": [], "keys": []}
        logging.info("capture start: %s", target)
        self._capture_label = label_var
        label_var.set("нажмите клавиши или кнопки мыши…")

    def _update_capture_label(self) -> None:
        state = self._capture_state or {}
        if self._capture_label is None:
            return
        buttons = state.get("buttons") or []
        keys = state.get("keys") or []
        if buttons or keys:
            names = self._trigger_text({"buttons": buttons, "keys": keys})
            self._capture_label.set(f"{names} … отпустите")
        else:
            self._capture_label.set("нажмите клавиши или кнопки мыши…")

    def _finish_capture(self) -> None:
        state = self._capture_state or {}
        target = state.get("target", "trigger")
        buttons = state.get("buttons") or []
        keys = state.get("keys") or []
        if not buttons and not keys:
            self._capture_state = None
            self._capture_label = None
            return
        self.cfg[target] = {"buttons": buttons, "keys": keys}
        label = self._capture_label
        self._capture_state = None
        self._capture_label = None
        self.pressed.clear()
        self.pressed_buttons.clear()
        save_config(self.cfg)
        logging.info("новый триггер %s: %s", target, self._trigger_text(self.cfg[target]))
        if label is not None:
            label.set(self._trigger_text(self.cfg[target]))

    def _send_key(self) -> None:
        key = self.cfg.get("send_key", "enter")
        if not self.keyboard:
            self.set_state("err", "клавиатура недоступна", str(key)[:20])
            return
        try:
            self.keyboard.send(key)
            logging.info("send key: %s", key)
            self.set_state("ok", "отправлено", self._mic_line())
        except Exception as exc:  # noqa: BLE001
            logging.exception("send key failed")
            self.set_state("err", "не удалось отправить", str(exc)[:40])
        self.root.after(900, lambda: self.set_state("idle", self._model_line(), self._mic_line()))

    # ------------------------------------------------------------ запись
    def _start_recording(self) -> None:
        if self.state in ("work",):
            return
        self.cancel_flag = False
        try:
            self.recorder.start(self.cfg.get("input_device"), self.cfg.get("input_device_name"))
        except Exception as exc:  # noqa: BLE001
            logging.exception("recording start failed")
            self.set_state("err", "микрофон недоступен", str(exc)[:40])
            self.root.after(1500, lambda: self.set_state("idle", self._model_line(), self._mic_line()))
            return
        self.recording = True
        self._rec_start = time.time()
        logging.info("recording start (device=%s, sr=%s)", self.cfg.get("input_device"), self.recorder.sr)
        self.set_state("rec", "слушаю…", self._mic_line())

    def _stop_recording(self) -> None:
        if not self.recording:
            return
        self.recording = False
        if self.cancel_flag:
            self.recorder.cancel()
            self.set_state("idle", self._model_line(), self._mic_line())
            return
        audio = self.recorder.stop()
        logging.info("recording stop: %.2f s", audio.size / SAMPLE_RATE)
        if audio.size < SAMPLE_RATE * 0.25:
            self.set_state("idle", "слишком коротко", self._mic_line())
            self.root.after(800, lambda: self.set_state("idle", self._model_line(), self._mic_line()))
            return
        self.set_state("work", "распознаю…", self._mic_line())
        threading.Thread(target=self._transcribe_async, args=(audio,), daemon=True).start()

    def _transcribe_async(self, audio: np.ndarray) -> None:
        try:
            self.recognizer.load(self.cfg.get("model", "medium"))
            text = self.recognizer.transcribe(audio, self.cfg.get("language", "ru"))
        except Exception as exc:  # noqa: BLE001
            logging.exception("transcribe failed")
            self.events.put(("error", str(exc)))
            return
        if LOG_TEXT:
            logging.info("transcript: %r", text[:200])
        else:
            logging.info("transcript: %d символов", len(text))
        self.events.put(("text", text))

    def _insert(self, text: str) -> None:
        if not text:
            return
        if self.cfg.get("insert_mode") == "type" and self.keyboard:
            self.keyboard.write(text, delay=0.002)
            return
        try:
            previous = pyperclip.paste()
        except Exception:  # noqa: BLE001
            previous = ""
        pyperclip.copy(text)
        time.sleep(0.06)
        if self.keyboard:
            self.keyboard.send("ctrl+v")
        time.sleep(0.25)
        try:
            pyperclip.copy(previous)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ события
    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind in ("down", "up"):
                    self._on_mouse(kind, payload)
                elif kind in ("key_down", "key_up"):
                    self._handle_key(kind[4:], payload)
                elif kind == "text":
                    self.last_text = payload
                    if payload:
                        threading.Thread(target=self._insert, args=(payload,), daemon=True).start()
                        self.set_state("ok", "вставлено", self._mic_line())
                    else:
                        self.set_state("idle", "не расслышал", self._mic_line())
                    self.root.after(1200, lambda: self.set_state("idle", self._model_line(), self._mic_line()))
                elif kind == "error":
                    self.set_state("err", "ошибка распознавания", payload[:40])
                    self.root.after(2000, lambda: self.set_state("idle", self._model_line(), self._mic_line()))
                elif kind == "model_ready":
                    self.set_state("idle", self._model_line(), self._mic_line())
                elif kind == "model_error":
                    self.set_state("err", "модель не загрузилась", payload[:40])
        except queue.Empty:
            pass
        # предохранитель: не держать запись дольше двух минут
        if self.recording and time.time() - getattr(self, "_rec_start", 0) > 120:
            logging.warning("recording auto-stop after 120 s")
            self._stop_recording()
        # пересчёт позиции окна: раскладка мониторов могла измениться на ходу
        if time.time() - getattr(self, "_last_screen_check", 0.0) >= 2.0:
            self._last_screen_check = time.time()
            self._ensure_on_screen()
        self.root.after(40, self._poll)

    # ------------------------------------------------------------ настройки
    def open_settings(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("Настройки голосового ввода")
        win.configure(bg="#202124")
        win.attributes("-topmost", True)
        win.geometry("460x540")

        rows = tk.Frame(win, bg="#202124")
        rows.pack(fill="both", expand=True, padx=10, pady=8)

        def add_row(label: str, factory):  # noqa: ANN001, ANN201
            holder = tk.Frame(rows, bg="#202124")
            holder.pack(fill="x", pady=4)
            tk.Label(holder, text=label, fg="#e8eaed", bg="#202124",
                     font=("Segoe UI", 9), width=15, anchor="w").pack(side="left")
            widget = factory(holder)
            widget.pack(side="left", fill="x", expand=True)
            return widget

        installed = self._installed_models()
        model_labels = [
            f"{m} ({MODEL_SIZES[m]}{', скачана' if m in installed else ''})" for m in MODELS
        ]
        current_model = self.cfg.get("model", "medium")
        model_var = tk.StringVar(
            value=next((l for l in model_labels if l.split(" ")[0] == current_model), model_labels[2])
        )
        add_row("Модель", lambda p: ttk.Combobox(p, textvariable=model_var,
                                                 values=model_labels, state="readonly"))

        trig_text = tk.StringVar(value=self._trigger_text(self.cfg.get("trigger", {})))
        btn_trigger = add_row("Запись", lambda p: tk.Button(
            p, textvariable=trig_text, bg="#303134", fg="#e8eaed",
            activebackground="#3c4043", relief="flat", anchor="w"))

        send_text = tk.StringVar(value=self._trigger_text(self.cfg.get("send_trigger", {})))
        btn_send = add_row("Отправка", lambda p: tk.Button(
            p, textvariable=send_text, bg="#303134", fg="#e8eaed",
            activebackground="#3c4043", relief="flat", anchor="w"))

        devices = [(-1, "по умолчанию")]
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if dev["max_input_channels"] > 0:
                    devices.append((idx, f"{dev['name'][:30]} ({int(dev['default_samplerate'])} Гц)"))
        except Exception:  # noqa: BLE001
            pass
        dev_labels = [label for _idx, label in devices]
        cur_name = self.cfg.get("input_device_name")
        cur_idx = resolve_input_device(self.cfg.get("input_device"), cur_name)
        cur_idx = -1 if cur_idx is None else cur_idx
        dev_var = tk.StringVar(
            value=next((label for idx, label in devices if idx == cur_idx), devices[0][1])
        )
        add_row("Микрофон", lambda p: ttk.Combobox(p, textvariable=dev_var,
                                                  values=dev_labels, state="readonly"))

        lang_var = tk.StringVar(value=self.cfg.get("language", "ru"))
        add_row("Язык (ru, en…)", lambda p: tk.Entry(
            p, textvariable=lang_var, bg="#303134", fg="#e8eaed",
            insertbackground="#e8eaed", relief="flat"))

        mode_var = tk.StringVar(value=self.cfg.get("insert_mode", "paste"))
        add_row("Вставка", lambda p: ttk.Combobox(p, textvariable=mode_var,
                                                 values=["paste", "type"], state="readonly"))

        send_key_var = tk.StringVar(value=self.cfg.get("send_key", "enter"))
        add_row("Клавиша отправки", lambda p: tk.Entry(
            p, textvariable=send_key_var, bg="#303134", fg="#e8eaed",
            insertbackground="#e8eaed", relief="flat"))

        opacity_var = tk.DoubleVar(value=float(self.cfg.get("opacity", 0.93)))
        add_row("Прозрачность", lambda p: tk.Scale(
            p, from_=0.4, to=1.0, resolution=0.02, orient="horizontal",
            variable=opacity_var, bg="#202124", fg="#e8eaed",
            highlightthickness=0, length=180))

        auto_var = tk.BooleanVar(value=bool(self.cfg.get("autostart", False)))
        tk.Checkbutton(rows, text="Запускать при входе в Windows", variable=auto_var,
                       bg="#202124", fg="#e8eaed", selectcolor="#303134",
                       activebackground="#202124", activeforeground="#e8eaed").pack(anchor="w", pady=6)

        tk.Label(rows, text=f"Данные: {STATE_DIR}", fg="#9aa0a6", bg="#202124",
                 font=("Segoe UI", 7), anchor="w", wraplength=400,
                 justify="left").pack(anchor="w")
        tk.Label(rows, text="Нужны глобальные хуки клавиатуры и мыши: они только сравнивают "
                            "нажатия с назначенной кнопкой (подробности в PRIVACY.md)",
                 fg="#9aa0a6", bg="#202124", font=("Segoe UI", 7), anchor="w",
                 wraplength=400, justify="left").pack(anchor="w", pady=(2, 0))

        btn_trigger.configure(command=lambda: self._start_capture("trigger", trig_text))
        btn_send.configure(command=lambda: self._start_capture("send_trigger", send_text))

        def save() -> None:
            self.cfg["model"] = model_var.get().split(" ")[0]
            idx = next((i for i, label in devices if label == dev_var.get()), -1)
            self.cfg["input_device"] = None if idx == -1 else idx
            if idx == -1:
                self.cfg["input_device_name"] = None
            else:
                try:
                    self.cfg["input_device_name"] = sd.query_devices(idx)["name"]
                except Exception:  # noqa: BLE001
                    self.cfg["input_device_name"] = None
            self.cfg["language"] = lang_var.get().strip() or "ru"
            self.cfg["insert_mode"] = mode_var.get()
            self.cfg["send_key"] = send_key_var.get().strip() or "enter"
            self.cfg["opacity"] = round(float(opacity_var.get()), 2)
            self.cfg["autostart"] = bool(auto_var.get())
            save_config(self.cfg)
            self.root.attributes("-alpha", self.cfg["opacity"])
            self._apply_autostart()
            self.set_state("idle", "загрузка модели…", self._mic_line())
            self._load_model_async()
            win.destroy()

        btns = tk.Frame(win, bg="#202124")
        btns.pack(side="bottom", pady=10)
        tk.Button(btns, text="Сохранить", command=save, bg="#3c6df0", fg="white",
                  relief="flat", width=12).pack(side="left", padx=6)
        tk.Button(btns, text="Отмена", command=win.destroy, bg="#303134", fg="#e8eaed",
                  relief="flat", width=10).pack(side="left", padx=6)

    def _installed_models(self) -> set[str]:
        found: set[str] = set()
        try:
            from huggingface_hub import try_to_load_from_cache

            for name in MODELS:
                hit = try_to_load_from_cache(f"Systran/faster-whisper-{name}", "model.bin")
                if isinstance(hit, str):
                    found.add(name)
        except Exception:  # noqa: BLE001
            pass
        return found

    def _trigger_label(self) -> str:
        trigger = self.cfg.get("trigger", {})
        if trigger.get("kind") == "mouse":
            names = {"x1": "мышь: назад (X1)", "x2": "мышь: вперёд (X2)", "middle": "мышь: средняя"}
            return names.get(trigger.get("button"), str(trigger.get("button")))
        return " + ".join(trigger.get("combo", []))

    def _apply_autostart(self) -> None:
        try:
            import winreg

            key_path = r"Software\Microsoft\Windows\CurrentVersion\Run"
            launcher = os.path.join(APP_DIR, "start.cmd")
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE) as key:
                if self.cfg.get("autostart"):
                    winreg.SetValueEx(key, "VoiceInput", 0, winreg.REG_SZ, f'"{launcher}"')
                else:
                    try:
                        winreg.DeleteValue(key, "VoiceInput")
                    except FileNotFoundError:
                        pass
        except Exception as exc:  # noqa: BLE001
            logging.warning("autostart failed: %s", exc)

    # ------------------------------------------------------------ выход
    def quit(self) -> None:
        try:
            x, y = clamp_position([self.root.winfo_x(), self.root.winfo_y()],
                                  WINDOW_SIZE, monitor_rects())
            self.cfg["pos"] = [x, y]  # в конфиг пишется только позиция на экране
            save_config(self.cfg)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.recorder.cancel()
        finally:
            self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def _log_uncaught(exc_type, exc, tb) -> None:  # noqa: ANN001
    logging.error("uncaught %s: %s", exc_type.__name__, exc, exc_info=(exc_type, exc, tb))


def main() -> None:
    sys.excepthook = _log_uncaught
    cfg = load_config()
    logging.info("start %s, state=%s, model=%s, trigger=%s",
                 APP_VERSION, STATE_DIR, cfg.get("model"), cfg.get("trigger"))
    if CUDA_DIRS:
        logging.info("CUDA-каталоги: %s", "; ".join(CUDA_DIRS))
    else:
        logging.info("CUDA-каталоги не найдены — GPU-режим может быть недоступен, будет CPU")
    # единственный экземпляр: именованный мьютекс ядра (имя своё, чтобы не
    # конфликтовать с частными сборками на том же компьютере)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    mutex = kernel32.CreateMutexW(None, False, "VoiceInputPublicMutex")
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        logging.info("второй экземпляр не нужен — выход")
        sys.exit(0)
    app = VoiceInputApp()
    app._apply_autostart()
    app.run()
    _ = mutex


if __name__ == "__main__":
    main()
