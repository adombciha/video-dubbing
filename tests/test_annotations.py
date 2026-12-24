"""Type-annotation checks for the shared protocol, common, translation, CosyVoice worker, live captions and dubbing pipeline modules."""

from __future__ import annotations

import argparse
import ast
import collections.abc
import inspect
import subprocess
import sys
import types
import typing
import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

import cosyvoice_protocol
import cosyvoice_worker
import dubbing
import dubbing_common
import live_bar
import translation

SHARED_MODULES = [cosyvoice_protocol, dubbing_common, translation]
ANNOTATED_MODULES = [*SHARED_MODULES, cosyvoice_worker, live_bar, dubbing]
BARE_GENERICS = (dict, list, tuple, collections.abc.Callable, typing.Callable)


def module_functions(module: object) -> list[object]:
    return [
        fn
        for _, fn in inspect.getmembers(module, inspect.isfunction)
        if fn.__module__ == module.__name__
    ]


def module_classes(module: object) -> list[type]:
    return [
        cls
        for _, cls in inspect.getmembers(module, inspect.isclass)
        if cls.__module__ == module.__name__
    ]


def has_bare_generic(hint: object) -> bool:
    if hint in BARE_GENERICS:
        return True
    for arg in typing.get_args(hint):
        if isinstance(arg, list):
            continue
        if has_bare_generic(arg):
            return True
    return False


@pytest.mark.parametrize("module", ANNOTATED_MODULES, ids=lambda m: m.__name__)
def test_shared_module_functions_are_fully_annotated(module):
    missing = {}
    for fn in module_functions(module):
        expected = set(inspect.signature(fn).parameters) | {"return"}
        hints = typing.get_type_hints(fn)
        absent = sorted(expected - hints.keys())
        if absent:
            missing[fn.__name__] = absent
    assert missing == {}


@pytest.mark.parametrize("module", ANNOTATED_MODULES, ids=lambda m: m.__name__)
def test_shared_module_annotations_have_no_bare_generics(module):
    bare = [
        f"{owner.__name__}.{field}"
        for owner in (*module_functions(module), *module_classes(module))
        for field, hint in typing.get_type_hints(owner).items()
        if has_bare_generic(hint)
    ]
    assert bare == []


def test_protocol_annotations_describe_the_wire_helpers():
    assert typing.get_type_hints(cosyvoice_protocol.parse_reply) == {
        "line": str,
        "return": str | None,
    }
    assert typing.get_type_hints(cosyvoice_protocol.read_request) == {
        "line": str,
        "return": Path,
    }
    assert typing.get_type_hints(cosyvoice_protocol.timed_phase)["path"] == Path | None


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("speech_name", dict(segment_id=int, return_=str)),
        ("format_request", dict(path=Path, return_=str)),
        ("reply", dict(stream=typing.TextIO, status=str, details=typing.Any, return_=type(None))),
        ("timed_phase", dict(path=Path | None, phase=str, details=typing.Any,
                             return_=collections.abc.Iterator[None])),
    ],
)
def test_protocol_signatures_match_what_callers_pass_and_get(name, expected):
    hints = typing.get_type_hints(getattr(cosyvoice_protocol, name))
    hints["return_"] = hints.pop("return")
    assert hints == expected


def test_protocol_annotations_are_not_evaluated_by_the_worker_interpreter():
    # The worker may run an older Python, where evaluating `str | None` at import fails.
    for fn in module_functions(cosyvoice_protocol):
        assert all(isinstance(value, str) for value in fn.__annotations__.values()), fn.__name__


@pytest.mark.parametrize(
    ("owner", "field", "expected"),
    [
        (dubbing_common.Settings, "ollama_opener", collections.abc.Callable[..., typing.Any] | None),
        (translation.TranslationAttempt, "schema", dict[str, typing.Any] | None),
        (translation.TranslationAttempt, "extra_options", dict[str, typing.Any] | None),
    ],
)
def test_formerly_bare_fields_declare_their_type_arguments(owner, field, expected):
    assert typing.get_type_hints(owner)[field] == expected


def test_worker_signatures_match_what_main_passes():
    assert typing.get_type_hints(cosyvoice_worker.synthesize) == {
        "model": typing.Any,
        "request_path": Path,
        "torch": typing.Any,
        "torchaudio": typing.Any,
        "timings": Path | None,
        "return": type(None),
    }
    assert typing.get_type_hints(cosyvoice_worker.serve) == {
        "model": typing.Any,
        "torch": typing.Any,
        "torchaudio": typing.Any,
        "timings": Path | None,
        "stream": typing.TextIO,
        "return": type(None),
    }
    assert typing.get_type_hints(cosyvoice_worker.main) == {
        "return": type(None),
    }


def test_worker_annotations_are_not_evaluated_at_import():
    for fn in module_functions(cosyvoice_worker):
        assert fn.__annotations__, fn.__name__
        assert all(isinstance(value, str) for value in fn.__annotations__.values()), fn.__name__


def test_worker_types_resolve_without_the_model_packages(tmp_path):
    # Only the worker's own environment has these; annotating must not require them.
    for name in ("torch", "torchaudio", "cosyvoice"):
        (tmp_path / f"{name}.py").write_text(f'raise AssertionError("{name} imported")\n', encoding="utf-8")
    root = Path(cosyvoice_worker.__file__).parent
    code = (
        f"import sys, typing; sys.path[:0] = [{str(tmp_path)!r}, {str(root)!r}]; "
        "import cosyvoice_worker as w; "
        "[typing.get_type_hints(f) for f in (w.synthesize, w.serve, w.main)]; "
        "assert not {'torch', 'torchaudio', 'cosyvoice'} & sys.modules.keys()"
    )
    result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_worker_uses_syntax_the_python_310_environment_can_parse():
    source = Path(cosyvoice_worker.__file__).read_text(encoding="utf-8")
    ast.parse(source, filename="cosyvoice_worker.py", feature_version=(3, 10))


@pytest.mark.parametrize("module", ANNOTATED_MODULES, ids=lambda m: m.__name__)
def test_methods_and_nested_functions_are_fully_annotated(module):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    missing = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = [
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *(arg for arg in (node.args.vararg, node.args.kwarg) if arg is not None),
        ]
        absent = [arg.arg for arg in params if arg.arg not in {"self", "cls"} and arg.annotation is None]
        if node.returns is None:
            absent.append("return")
        if absent:
            missing[node.name] = absent
    assert missing == {}


def test_live_engine_signatures_match_what_the_websocket_passes():
    assert typing.get_type_hints(live_bar.LiveEngine.__init__) == {
        "settings": dubbing_common.Settings,
        "source": str,
        "target": str,
        "return": type(None),
    }
    assert typing.get_type_hints(live_bar.LiveEngine.process) == {
        "audio": npt.NDArray[np.float32],
        "return": dict[str, typing.Any],
    }
    assert typing.get_type_hints(live_bar.LiveEngine.translate) == {
        "source": str,
        "return": str,
    }
    assert typing.get_type_hints(live_bar.decode_audio) == {
        "data": object,
        "return": npt.NDArray[np.float32],
    }
    assert typing.get_type_hints(live_bar.parse_config) == {
        "text": typing.Any,
        "return": tuple[str, str],
    }


def test_live_return_types_and_engine_runner_match_the_plan():
    for method in ("open", "_sync_ollama_context", "close"):
        assert typing.get_type_hints(getattr(live_bar.LiveEngine, method)) == {"return": type(None)}
    assert typing.get_type_hints(live_bar.main) == {"return": type(None)}
    assert typing.get_type_hints(live_bar.create_app) == {
        "settings": dubbing_common.Settings | None,
        "return": live_bar.FastAPI,
    }
    # run_engine hands back whatever the engine method returns.
    runner = typing.get_type_hints(live_bar.run_engine)
    result = runner["return"]
    assert isinstance(result, typing.TypeVar)
    assert runner["function"] == collections.abc.Callable[..., result]
    assert runner["args"] is typing.Any


def test_live_route_annotations_resolve_and_add_no_response_model(monkeypatch):
    # FastAPI reads these at runtime; a non-Response return type would start filtering the response.
    monkeypatch.delenv("DUBBING_USERNAME", raising=False)
    monkeypatch.delenv("DUBBING_PASSWORD", raising=False)
    app = live_bar.create_app(dubbing_common.Settings())
    routes = {route.path: route for route in app.routes if hasattr(route, "endpoint")}
    assert typing.get_type_hints(routes["/"].endpoint) == {"return": live_bar.FileResponse}
    assert routes["/"].response_model is None
    assert typing.get_type_hints(routes["/ws/live"].endpoint) == {
        "websocket": live_bar.WebSocket,
        "return": type(None),
    }


def test_dubbing_signatures_match_what_the_ui_and_live_mode_use():
    assert typing.get_type_hints(dubbing.check_environment)["return"] == list[tuple[str, bool, str]]
    prepare_hints = typing.get_type_hints(dubbing.prepare_video)
    assert prepare_hints["return"] is dubbing.Job
    assert prepare_hints["progress"] == collections.abc.Callable[..., object]
    assert typing.get_type_hints(dubbing.apply_edits) == {
        "job": dubbing.Job,
        "rows": object,
        "return": type(None),
    }
    assert typing.get_type_hints(dubbing.assemble_audio)["return"] == tuple[Path, list[float]]
    render_hints = typing.get_type_hints(dubbing.render_job)
    assert render_hints["return"] == tuple[Path, Path, Path]
    assert render_hints["reference"] == str | None
    assert typing.get_type_hints(dubbing.load_whisper) == {
        "model": str,
        "device": str,
        "cuda_compute_type": str,
        "return": typing.Any,
    }


def test_cosyvoice_session_signatures_match_the_render_loop():
    assert typing.get_type_hints(dubbing.CosyVoiceSession.__enter__)["return"] is dubbing.CosyVoiceSession
    assert typing.get_type_hints(dubbing.CosyVoiceSession.synthesize) == {
        "request": Path,
        "return": type(None),
    }
    assert typing.get_type_hints(dubbing.CosyVoiceSession.close) == {
        "abort": bool,
        "return": type(None),
    }
    assert typing.get_type_hints(dubbing.CosyVoiceSession._receive) == {
        "expected": str,
        "request": Path | None,
        "return": type(None),
    }


@pytest.mark.parametrize(
    ("function", "expected"),
    [
        (dubbing.SpeechTimingError.__init__,
         dict(message=str, timing=dict[int, dict[str, typing.Any]] | None, return_=type(None))),
        (dubbing.atomic_json, dict(path=Path, value=object, return_=type(None))),
        (dubbing.run_command, dict(command=list[str], timeout=int, return_=str)),
        (dubbing.CosyVoiceSession.__exit__,
         dict(exc_type=type[BaseException] | None, exc=BaseException | None,
              traceback=types.TracebackType | None, return_=type(None))),
        (dubbing.probe_video, dict(path=Path, settings=dubbing_common.Settings, return_=float)),
        (dubbing.wav_info, dict(path=Path, return_=int)),
        (dubbing.write_srt,
         dict(path=Path, segments=list[dubbing_common.Segment], ends=list[float],
              translated=bool, return_=type(None))),
        (dubbing.transcribe_worker, dict(args=argparse.Namespace, return_=type(None))),
        (dubbing.main, dict(return_=int)),
    ],
    ids=lambda value: getattr(value, "__qualname__", ""),
)
def test_remaining_dubbing_signatures_match_their_callers(function, expected):
    hints = typing.get_type_hints(function)
    hints["return_"] = hints.pop("return")
    assert hints == expected


def test_dubbing_runtime_values_match_the_annotated_return_types(monkeypatch, tmp_path, capsys):
    # An annotation that lies would pass the presence checks, so compare real return values.
    settings = dubbing_common.Settings(
        ffmpeg="missing-ffmpeg",
        ffprobe="missing-ffprobe",
        whisper_model=str(tmp_path),
        cosyvoice_python="missing-python",
        cosyvoice_root=tmp_path,
        cosyvoice_model=tmp_path,
    )
    checks = dubbing.check_environment(settings, online=False)
    assert checks
    assert all([type(item) for item in check] == [str, bool, str] for check in checks)

    monkeypatch.setattr(dubbing.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(sys, "argv", ["dubbing.py", "check", "--offline"])
    assert dubbing.main() == 1
    assert "MISSING FFmpeg" in capsys.readouterr().out

    # ffprobe may report whole seconds; the result must still be a float.
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    reply = '{"streams":[{"codec_type":"video"},{"codec_type":"audio"}],"format":{"duration":"4"}}'
    monkeypatch.setattr(dubbing, "run_command", lambda *args, **kwargs: reply)
    assert type(dubbing.probe_video(video, settings)) is float

    tone = tmp_path / "tone.wav"
    with wave.open(str(tone), "wb") as target:
        target.setparams((1, 2, dubbing.SAMPLE_RATE, 0, "NONE", "not compressed"))
        target.writeframes((1000).to_bytes(2, "little", signed=True) * 10)
    assert type(dubbing.wav_info(tone)) is int
