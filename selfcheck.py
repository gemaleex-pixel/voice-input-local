"""Самопроверка установки «Голосовой ввод» — без окна и без глобальных хуков.

Запуск (из папки программы):
    .venv\\Scripts\\python.exe selfcheck.py
    .venv\\Scripts\\python.exe selfcheck.py --transcribe probe.wav
    .venv\\Scripts\\python.exe selfcheck.py --transcribe probe.wav --model small --device cpu
    .venv\\Scripts\\python.exe selfcheck.py --offline      # не обращаться в интернет

Что проверяется:
    1. Python: разрядность и версия.
    2. Пакеты: импорт и версии (faster-whisper, ctranslate2, sounddevice, keyboard, ...).
    3. Папка данных: запись config.json во временном каталоге, чтение обратно.
    4. Микрофоны: сколько входных устройств видит Windows и какое по умолчанию.
    5. Модели: какие модели уже лежат в кэше Hugging Face.
    6. GPU: видит ли CTranslate2 CUDA и найдены ли DLL cuBLAS/cuDNN.
    7. По флагу --transcribe: распознавание реального файла той же моделью.

Коды выхода: 0 — обязательное в порядке, 2 — только предупреждения, 1 — ошибка.
Скрипт ничего не устанавливает и не меняет настройки системы.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import os
import shutil
import sys
import tempfile
import time

RESULTS: list[tuple[str, str, str]] = []


def emit(level: str, name: str, text: str) -> None:
    mark = {"OK": "[OK]  ", "WARN": "[WARN]", "FAIL": "[FAIL]", "INFO": "[info]"}[level]
    print(f"{mark} {name}: {text}")
    RESULTS.append((level, name, text))


def ok(name: str, text: str) -> None:
    emit("OK", name, text)


def warn(name: str, text: str) -> None:
    emit("WARN", name, text)


def fail(name: str, text: str) -> None:
    emit("FAIL", name, text)


def info(name: str, text: str) -> None:
    emit("INFO", name, text)


def pkg_version(name: str) -> str | None:
    try:
        return md.version(name)
    except Exception:  # noqa: BLE001
        return None


def check_python() -> None:
    v = sys.version_info
    bits = 64 if sys.maxsize > 2**32 else 32
    text = f"{v.major}.{v.minor}.{v.micro}, {bits} бит, {sys.prefix}"
    if bits != 64:
        fail("python", text + " — нужен 64-битный Python")
    elif v < (3, 9):
        fail("python", text + " — нужен Python 3.9+, рекомендуется 3.11 x64")
    elif v[:2] != (3, 11):
        warn("python", text + " — версия отличается от проверенной 3.11")
    else:
        ok("python", text)


def check_imports() -> None:
    modules = [
        ("numpy", "numpy"),
        ("sounddevice", "sounddevice"),
        ("keyboard", "keyboard"),
        ("pyperclip", "pyperclip"),
        ("faster_whisper", "faster-whisper"),
        ("ctranslate2", "ctranslate2"),
        ("huggingface_hub", "huggingface-hub"),
        ("tkinter", "tkinter"),
    ]
    missing = []
    for module, package in modules:
        try:
            __import__(module)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{module} ({exc.__class__.__name__})")
            continue
        version = pkg_version(package) or ("встроен в Python" if package == "tkinter" else "версия не определяется")
        info("пакет", f"{package} {version}")
    if missing:
        fail("импорты", "не загрузились: " + ", ".join(missing) + " — повторите install.cmd")
    else:
        ok("импорты", f"{len(modules)} модулей загружены")


def check_config(app) -> None:
    from app import DEFAULTS, load_config, save_config, STATE_DIR, CONFIG_PATH  # noqa: F401

    cfg = load_config()
    unknown = sorted(set(cfg) - set(DEFAULTS))
    text = f"{CONFIG_PATH}"
    if unknown:
        warn("настройки", text + f"; лишние ключи: {', '.join(unknown)}")
    else:
        ok("настройки", text + f"; модель={cfg.get('model')}, язык={cfg.get('language')}")
    probe = os.path.join(STATE_DIR, "config.selfcheck.json")
    data = dict(cfg)
    data["_selfcheck"] = int(time.time())
    try:
        import app as app_module

        original = app_module.CONFIG_PATH
        app_module.CONFIG_PATH = probe
        save_config(data)
        import json

        with open(probe, encoding="utf-8") as fh:
            back = json.load(fh)
        app_module.CONFIG_PATH = original
        os.unlink(probe)
        if back.get("_selfcheck") == data["_selfcheck"]:
            ok("запись конфига", "config.json читается и пишется")
        else:
            fail("запись конфига", "данные не совпали после записи")
    except Exception as exc:  # noqa: BLE001
        fail("запись конфига", f"{exc.__class__.__name__}: {exc}")


def clean(name: str, limit: int = 34) -> str:
    """Имя устройства Windows иногда приходит с переводами строк и служебными хвостами."""
    text = " ".join(str(name).replace("\r", " ").replace("\n", " ").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def check_audio() -> None:
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        inputs = [d for d in devices if d["max_input_channels"] > 0]
        if not inputs:
            fail("микрофоны", "Windows не отдала ни одного входного устройства")
            return
        try:
            default_in = sd.query_devices(kind="input")
            name = clean(default_in["name"], 40)
            sr = int(default_in["default_samplerate"])
        except Exception:  # noqa: BLE001
            name, sr = "не определяется", 0
        ok("микрофоны", f"входов: {len(inputs)}; по умолчанию: {name} ({sr} Гц)")
        low = [clean(d["name"], 28) for d in inputs if int(d["default_samplerate"]) <= 8000]
        if low:
            warn("микрофоны", "узкополосные входы (8 кГц) дают хуже качество: " + "; ".join(low[:3]))
    except Exception as exc:  # noqa: BLE001
        fail("микрофоны", f"{exc.__class__.__name__}: {exc}")


def check_models(offline: bool) -> None:
    names = ["base", "small", "medium", "large-v3"]
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception as exc:  # noqa: BLE001
        warn("модели", f"huggingface_hub недоступен: {exc}")
        return
    found = []
    for name in names:
        try:
            hit = try_to_load_from_cache(f"Systran/faster-whisper-{name}", "model.bin")
        except Exception:  # noqa: BLE001
            hit = None
        if isinstance(hit, str):
            size = os.path.getsize(hit) / (1024**2)
            found.append(f"{name} ({size:.0f} МБ)")
    cache = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    if found:
        ok("модели", "в кэше: " + ", ".join(found) + f" [{cache}]")
    elif offline:
        fail("модели", "в кэше нет ни одной модели, а сеть отключена (--offline)")
    else:
        warn("модели", f"кэш пуст [{cache}] — модель скачается при первом запуске (нужен интернет)")


def check_gpu(app) -> None:
    try:
        import ctranslate2

        count = ctranslate2.get_cuda_device_count()
    except Exception as exc:  # noqa: BLE001
        fail("GPU", f"ctranslate2 не отвечает: {exc}")
        return
    dirs = getattr(app, "CUDA_DIRS", [])
    dlls = []
    for folder in dirs:
        for name in ("cublas64_12.dll", "cudnn64_9.dll", "cudnn64_8.dll"):
            if os.path.isfile(os.path.join(folder, name)):
                dlls.append(name)
    if count > 0 and dlls:
        ok("GPU", f"CUDA-устройств: {count}; DLL: {', '.join(sorted(set(dlls)))}")
    elif count > 0:
        warn("GPU", f"CUDA-устройств: {count}, но DLL cuBLAS/cuDNN не найдены — "
                    "будет CPU. Поставьте требования из requirements-cuda.txt "
                    "или укажите каталог в VOICEINPUT_CUDA_DIRS")
    else:
        warn("GPU", "CUDA-устройств нет (драйвер NVIDIA не найден) — приложение будет работать на CPU")
    if dirs:
        info("GPU", "каталоги DLL: " + "; ".join(dirs))


def check_transcribe(path: str, model_name: str, device: str) -> bool:
    if not os.path.isfile(path):
        fail("распознавание", f"файл не найден: {path}")
        return False
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:  # noqa: BLE001
        fail("распознавание", f"faster_whisper не загрузился: {exc}")
        return False

    attempts = [device] if device != "auto" else ["cuda", "cpu"]
    last_error = None
    for dev in attempts:
        compute = "float16" if dev == "cuda" else "int8"
        try:
            started = time.perf_counter()
            model = WhisperModel(model_name, device=dev, compute_type=compute)
            load_s = time.perf_counter() - started
            started = time.perf_counter()
            segments, info = model.transcribe(
                path, language="ru", vad_filter=True, beam_size=5, condition_on_previous_text=False
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
            took = time.perf_counter() - started
            ok("распознавание", f"модель {model_name} на {dev.upper()} ({compute}): "
                                f"загрузка {load_s:.1f} с, текст {took:.2f} с, "
                                f"аудио {info.duration:.2f} с")
            print(f"       текст: {text!r}")
            return bool(text)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if dev == "cuda":
                warn("распознавание", f"CUDA не сработала ({exc.__class__.__name__}: {exc}) — пробую CPU")
                continue
            break
    fail("распознавание", f"{last_error.__class__.__name__}: {last_error}")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Самопроверка «Голосовой ввод»")
    parser.add_argument("--transcribe", metavar="FILE", help="распознать указанный аудиофайл")
    parser.add_argument("--model", default="small", help="модель для --transcribe (по умолчанию small)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--offline", action="store_true", help="не обращаться в сеть за метаданными моделей")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # состояние проверки — во временной папке, чтобы не засорять комплект
    if not os.environ.get("VOICEINPUT_HOME"):
        os.environ["VOICEINPUT_HOME"] = tempfile.mkdtemp(prefix="voiceinput-selfcheck-")
    state = os.environ["VOICEINPUT_HOME"]

    print("=" * 64)
    print(" Самопроверка «Голосовой ввод»")
    print(f" папка программы: {os.path.dirname(os.path.abspath(__file__))}")
    print(f" папка данных:    {state}")
    print("=" * 64)

    check_python()
    check_imports()

    app = None
    try:
        import app as app_module

        app = app_module
        info("сборка", f"app.py {app_module.APP_VERSION}")
        check_config(app)
    except Exception as exc:  # noqa: BLE001
        fail("app.py", f"не импортируется: {exc.__class__.__name__}: {exc}")

    check_audio()
    check_models(args.offline)
    if app is not None:
        check_gpu(app)

    rec_ok = True
    if args.transcribe:
        rec_ok = check_transcribe(args.transcribe, args.model, args.device)

    failures = [r for r in RESULTS if r[0] == "FAIL"]
    warnings = [r for r in RESULTS if r[0] == "WARN"]
    print("-" * 64)
    print(f"Итог: ошибок {len(failures)}, предупреждений {len(warnings)}")
    if failures:
        return 1
    if warnings or not rec_ok:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
