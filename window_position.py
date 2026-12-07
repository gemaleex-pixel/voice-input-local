# -*- coding: utf-8 -*-
"""Позиция плавающего окна: окно не должно теряться за пределами мониторов.

Windows в любой момент может сменить раскладку мониторов (док-станция, сон/пробуждение,
изменение параметров экранов). Сохранённая в конфиге позиция тогда может указывать
на монитор, которого больше нет (в том числе зоны с отрицательными координатами), —
окно открывается невидимым и мышью по нему не добраться.

Публичный минимум:
 - monitor_rects()      — прямоугольники текущих мониторов (виртуальный рабочий стол);
 - clamp_position(...)  — позиция, гарантированно пересекающая хотя бы один монитор;
 - is_visible_on_any()  — проверка «окно ещё видно хотя бы на одном мониторе»;
 - format_geometry()    — корректная Tk-geometry, включая отрицательные координаты
                          (вид «236x52+-247+400»; Tk такие строки принимает).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os

DEFAULT_POS = (80, 80)
# Окно «видимо», если по каждой оси с монитором пересекаются минимум MIN_VISIBLE_PX
# пикселей: за такой свисающий край его можно ухватить мышью.
MIN_VISIBLE_PX = 8
# Отступ от краёв монитора при привязке полностью потерянного окна.
EDGE_MARGIN = 8


def format_geometry(width: int, height: int, x: int, y: int) -> str:
    """Тк-строка геометрии; отрицательные координаты допустимы (f"+{int}+{int}")."""
    return f"{int(width)}x{int(height)}+{int(x)}+{int(y)}"


def clamp_position(pos, size, monitors, fallback: tuple[int, int] = DEFAULT_POS) -> tuple[int, int]:
    """Возвращает (x, y), видимые хотя бы на одном мониторе.

    pos      — сохранённая позиция (кортеж/список/None; мусор → fallback);
    size     — (width, height) окна;
    monitors — [(left, top, right, bottom), ...]; пусто → позиция не меняется.
    Окно, пересекающее монитор хотя бы на MIN_VISIBLE_PX по каждой оси, не трогаем:
    привычные пользователю «подсунутые» позиции сохраняются. Полностью потерянную
    позицию привязываем к ближайшему монитору, целиком внутрь с EDGE_MARGIN.
    """
    w, h = _as_size(size)
    px, py = _as_pos(pos, fallback)
    if not monitors:
        return px, py
    if is_visible_on_any(px, py, (w, h), monitors):
        return px, py
    left, top, right, bottom = _nearest_monitor(px, py, w, h, monitors)
    px = _clamp(px, left + EDGE_MARGIN, right - w - EDGE_MARGIN)
    py = _clamp(py, top + EDGE_MARGIN, bottom - h - EDGE_MARGIN)
    return px, py


def is_visible_on_any(x: int, y: int, size, monitors) -> bool:
    w, h = _as_size(size)
    return any(is_visible_on(x, y, w, h, m) for m in monitors)


def is_visible_on(x: int, y: int, w: int, h: int, monitor) -> bool:
    left, top, right, bottom = monitor
    overlap_x = min(x + w, right) - max(x, left)
    overlap_y = min(y + h, bottom) - max(y, top)
    return overlap_x >= MIN_VISIBLE_PX and overlap_y >= MIN_VISIBLE_PX


# ------------------------------------------------------------------ внутренности
def _as_pos(pos, fallback) -> tuple[int, int]:
    try:
        if pos is None:
            return int(fallback[0]), int(fallback[1])
        xs, ys = pos
        return int(round(float(xs))), int(round(float(ys)))
    except (TypeError, ValueError, OverflowError):
        return int(fallback[0]), int(fallback[1])


def _as_size(size) -> tuple[int, int]:
    w, h = size
    return int(w), int(h)


def _clamp(value: int, low: int, high: int) -> int:
    if low > high:  # монитор уже окна (с отступами) — прижимаем к самому краю монитора
        return low
    return min(high, max(low, value))


def _nearest_monitor(x: int, y: int, w: int, h: int, monitors):
    center = (x + w / 2.0, y + h / 2.0)

    def dist(m):
        left, top, right, bottom = m
        mx, my = (left + right) / 2.0, (top + bottom) / 2.0
        return (center[0] - mx) ** 2 + (center[1] - my) ** 2

    return min(monitors, key=dist)


# ------------------------------------------------------------------ WinAPI
class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("rcMonitor", _RECT),
        ("rcWork", _RECT),
        ("dwFlags", wt.DWORD),
        ("szDevice", wt.WCHAR * 32),
    ]


_MONITORENUMPROC = ctypes.WINFUNCTYPE(
    wt.BOOL, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_RECT), ctypes.c_void_p
)


def monitor_rects() -> list[tuple[int, int, int, int]]:
    """Прямоугольники текущих мониторов: [(left, top, right, bottom), ...].

    Координаты — виртуального рабочего стола (левые мониторы дают отрицательные
    left правого монитора — см. EnumDisplayMonitors). При неудаче — параметры
    основного экрана; на не-Windows список пуст.
    """
    if os.name != "nt":
        return []
    rects: list[tuple[int, int, int, int]] = []
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MONITORINFOEXW)]
        user32.GetMonitorInfoW.restype = wt.BOOL
        user32.EnumDisplayMonitors.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, _MONITORENUMPROC, ctypes.c_void_p]
        user32.EnumDisplayMonitors.restype = wt.BOOL

        def on_monitor(hmon, hdc, lprect, lparam):  # noqa: ANN001
            info = _MONITORINFOEXW()
            info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
            if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
                r = info.rcMonitor
                rects.append((r.left, r.top, r.right, r.bottom))
            return True

        enum_proc = _MONITORENUMPROC(on_monitor)  # держать ссылку пока длится вызов
        user32.EnumDisplayMonitors(None, None, enum_proc, 0)
        if not rects:
            rects = [_primary_rect(user32)]
    except Exception:
        rects = [_primary_rect(None)]
    return [rect for rect in rects if rect]


def _primary_rect(user32) -> tuple:  # noqa: ANN001
    try:
        if user32 is not None:
            return (0, 0, int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1)))
    except Exception:
        pass
    return ()