import asyncio
import errno
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import gradio as gr
import httpx
import pytest
from gradio import http_server, processing_utils
from gradio.context import LocalContext
from gradio.exceptions import InvalidPathError
from gradio.state_holder import SessionState

import app
import dubbing
from dubbing import Job, SpeechTimingError
from dubbing_common import DubbingError, Segment, Settings
from fake_ollama import FakeOllama


@pytest.fixture
def demo():
    return app.build_app(Settings())


def handler(demo, name):
    return next(fn.fn for fn in demo.fns.values() if fn.fn.__name__ == name)


def test_interface_builds_without_models_and_serializes_work(demo):
    assert demo.title == "地端影片配音"
    assert demo.enable_queue
    model_handlers = [fn for fn in demo.fns.values() if fn.fn.__name__ in {"prepare", "retranslate", "render"}]
    assert len(model_handlers) == 3
    assert all(fn.concurrency_id == "models" and fn.concurrency_limit == 1 for fn in model_handlers)
    editor = next(block for block in demo.blocks.values() if isinstance(block, gr.Dataframe))
    assert editor.static_columns == [0, 1]
    assert editor.type == "array"


def test_prepare_clears_previous_job_before_starting(monkeypatch, demo, tmp_path):
    job = Job(tmp_path, tmp_path / "original.mp4", tmp_path / "original.wav", 4, "zh", "en",
              [Segment(1, 0, 3, "原文", "translation")])
    monkeypatch.setattr(app, "prepare_video", lambda *a: job)
    generator = handler(demo, "prepare")("video.mp4", "中文 → 英文")
    first = next(generator)
    assert first[0] is None and first[1] == [] and first[3:] == (None,) * 4
    final = next(generator)
    assert final[0] is job
    assert final[1] == [["1", "0.00–3.00 秒", "原文", "translation"]]


def test_failed_prepare_leaves_no_stale_job(monkeypatch, demo):
    def fail(*args):
        raise DubbingError("Ollama unavailable")

    monkeypatch.setattr(app, "prepare_video", fail)
    generator = handler(demo, "prepare")("video.mp4", "中文 → 英文")
    assert next(generator)[0] is None
    failed = next(generator)
    assert failed[0] is None and "處理失敗" in failed[2]
    with pytest.raises(gr.Error, match="Ollama unavailable"):
        next(generator)


@pytest.mark.parametrize("name,args", [("render", (None, [], None)), ("retranslate", (None, []))])
def test_actions_require_prepared_video(demo, name, args):
    with pytest.raises(gr.Error, match="先上傳"):
        handler(demo, name)(*args)


def test_render_provides_preview_and_separate_downloads(monkeypatch, demo, tmp_path):
    job = Job(tmp_path, Path("input.mp4"), Path("input.wav"), 4, "en", "zh", [Segment(1, 0, 3, "Hi", "你好")])
    rows = app.table_rows(job)
    results = (tmp_path / "dubbed.mp4", tmp_path / "translated.srt", tmp_path / "source.srt")
    monkeypatch.setattr(app, "render_job", lambda *a: results)
    output = handler(demo, "render")(job, rows, None)
    assert output[:2] == (job, rows)
    assert output[2:6] == (str(results[0]), str(results[0]), str(results[1]), str(results[2]))


def test_render_delivers_files_from_a_job_folder_outside_the_project(monkeypatch, tmp_path):
    # Gradio always allows the system temp folder, so move it away from tmp_path.
    system_temp = tmp_path / "system-temp"
    system_temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_temp))
    folder = tmp_path / "jobs/job-x/render-y"
    folder.mkdir(parents=True)
    results = (folder / "dubbed.mp4", folder / "translated.srt", folder / "source.srt")
    for path, content in zip(results, (b"mp4", b"translated", b"source")):
        path.write_bytes(content)
    (folder / "original-segments.json").write_text("[]")
    job = Job(folder.parent, Path("input.mp4"), Path("input.wav"), 4, "en", "zh", [Segment(1, 0, 3, "Hi", "你好")])
    monkeypatch.setattr(app, "render_job", lambda *a: results)
    demo = app.build_app(Settings(output_root=tmp_path / "jobs"))
    monkeypatch.setattr(demo, "has_launched", True)  # Gradio skips the path check before launch.
    fn = next(f for f in demo.fns.values() if f.fn.__name__ == "render")
    output = fn.fn(job, app.table_rows(job), None)

    async def deliver():
        LocalContext.blocks.set(demo)
        return await demo.postprocess_data(fn, list(output), SessionState(demo))

    delivered = asyncio.run(deliver())
    assert [Path(item["path"]).read_bytes() for item in delivered[2:6]] == [b"mp4", b"mp4", b"translated", b"source"]
    assert sorted(demo.allowed_paths) == sorted(map(str, results))


def test_render_keeps_existing_allowed_paths(monkeypatch, demo, tmp_path):
    job = Job(tmp_path, Path("input.mp4"), Path("input.wav"), 4, "en", "zh", [Segment(1, 0, 3, "Hi", "你好")])
    results = (tmp_path / "dubbed.mp4", tmp_path / "translated.srt", tmp_path / "source.srt")
    monkeypatch.setattr(app, "render_job", lambda *a: results)
    demo.allowed_paths = ["/some/existing/path"]
    handler(demo, "render")(job, app.table_rows(job), None)
    assert "/some/existing/path" in demo.allowed_paths


def deliver_output(demo, fn, output):
    """Run Gradio's postprocessing inside an isolated context."""
    async def run():
        LocalContext.blocks.set(demo)
        return await demo.postprocess_data(fn, list(output), SessionState(demo))

    return asyncio.run(run())


def check_allowed_with_demo(demo, path):
    """Run Gradio's path gate for a launched app inside an isolated context."""
    async def run():
        LocalContext.blocks.set(demo)
        processing_utils._check_allowed(path, False)

    asyncio.run(run())


def test_render_replaces_allowed_paths_without_mutating_existing_list(monkeypatch, demo, tmp_path):
    job = Job(tmp_path, Path("input.mp4"), Path("input.wav"), 4, "en", "zh", [Segment(1, 0, 3, "Hi", "你好")])
    results = (tmp_path / "dubbed.mp4", tmp_path / "translated.srt", tmp_path / "source.srt")
    monkeypatch.setattr(app, "render_job", lambda *a: results)
    existing = ["/some/existing/path"]
    demo.allowed_paths = existing
    handler(demo, "render")(job, app.table_rows(job), None)
    assert existing == ["/some/existing/path"]
    assert demo.allowed_paths is not existing
    assert demo.allowed_paths == ["/some/existing/path", *map(str, results)]


@pytest.mark.parametrize("exc,raises_error", [
    (SpeechTimingError("已自動縮句並重新配音兩輪，仍需調整"), False),
    (DubbingError("render failed"), True),
    (OSError(errno.ENOSPC, "No space left on device", "/secret/dubbed.mp4"), True),
])
def test_failed_render_does_not_expand_allowed_paths(monkeypatch, demo, tmp_path, exc, raises_error):
    job = Job(tmp_path, Path("input.mp4"), Path("input.wav"), 4, "zh", "en",
              [Segment(1, 0, 3, "原文", "Translation")])

    def fail(*args):
        raise exc

    monkeypatch.setattr(app, "render_job", fail)
    existing = ["/some/existing/path"]
    demo.allowed_paths = existing
    if raises_error:
        with pytest.raises(gr.Error):
            handler(demo, "render")(job, app.table_rows(job), None)
    else:
        output = handler(demo, "render")(job, app.table_rows(job), None)
        assert output[2:6] == (None,) * 4
    assert demo.allowed_paths is existing
    assert demo.allowed_paths == ["/some/existing/path"]


def test_apply_edits_failure_in_render_does_not_expand_allowed_paths(monkeypatch, demo, tmp_path):
    job = Job(tmp_path, Path("input.mp4"), Path("input.wav"), 4, "zh", "en",
              [Segment(1, 0, 3, "原文", "Translation")])
    called = []
    monkeypatch.setattr(app, "render_job", lambda *a: called.append(a))
    existing = ["/some/existing/path"]
    demo.allowed_paths = existing
    with pytest.raises(gr.Error, match="原文不可空白"):
        handler(demo, "render")(job, [["1", "0.00–3.00 秒", "", "Translation"]], None)
    assert called == []
    assert demo.allowed_paths is existing
    assert demo.allowed_paths == ["/some/existing/path"]


def test_render_outside_project_keeps_neighbor_files_blocked_by_gradio(monkeypatch, tmp_path):
    system_temp = tmp_path / "system-temp"
    system_temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_temp))
    output_root = tmp_path / "jobs"
    folder = output_root / "job-x" / "render-y"
    folder.mkdir(parents=True)
    results = (folder / "dubbed.mp4", folder / "translated.srt", folder / "source.srt")
    for path, content in zip(results, (b"mp4", b"translated", b"source")):
        path.write_bytes(content)
    neighbors = (
        folder / "original-segments.json",
        folder.parent / "job.json",
        output_root / "other.txt",
    )
    for path in neighbors:
        path.write_text("private", encoding="utf-8")

    job = Job(folder.parent, Path("input.mp4"), Path("input.wav"), 4, "en", "zh", [Segment(1, 0, 3, "Hi", "你好")])
    monkeypatch.setattr(app, "render_job", lambda *a: results)
    demo = app.build_app(Settings(output_root=output_root))
    monkeypatch.setattr(demo, "has_launched", True)
    handler(demo, "render")(job, app.table_rows(job), None)

    for allowed in results:
        check_allowed_with_demo(demo, allowed)
    for blocked in neighbors:
        with pytest.raises(InvalidPathError):
            check_allowed_with_demo(demo, blocked)


def test_multiple_renders_outside_project_keep_all_results_deliverable(monkeypatch, tmp_path):
    system_temp = tmp_path / "system-temp"
    system_temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_temp))
    output_root = tmp_path / "jobs"
    job_folder = output_root / "job-x"
    render1 = job_folder / "render-1"
    render2 = job_folder / "render-2"
    render1.mkdir(parents=True)
    render2.mkdir(parents=True)
    results1 = (render1 / "dubbed.mp4", render1 / "translated.srt", render1 / "source.srt")
    results2 = (render2 / "dubbed.mp4", render2 / "translated.srt", render2 / "source.srt")
    for path, content in zip(results1, (b"mp4-1", b"translated-1", b"source-1")):
        path.write_bytes(content)
    for path, content in zip(results2, (b"mp4-2", b"translated-2", b"source-2")):
        path.write_bytes(content)
    private_files = (render1 / "original-segments.json", render2 / "original-segments.json")
    for path in private_files:
        path.write_text("[]", encoding="utf-8")

    job = Job(job_folder, Path("input.mp4"), Path("input.wav"), 4, "en", "zh", [Segment(1, 0, 3, "Hi", "你好")])
    demo = app.build_app(Settings(output_root=output_root))
    monkeypatch.setattr(demo, "has_launched", True)
    fn = next(f for f in demo.fns.values() if f.fn.__name__ == "render")

    for results, expected in (
        (results1, [b"mp4-1", b"mp4-1", b"translated-1", b"source-1"]),
        (results2, [b"mp4-2", b"mp4-2", b"translated-2", b"source-2"]),
    ):
        monkeypatch.setattr(app, "render_job", lambda *a, r=results: r)
        output = fn.fn(job, app.table_rows(job), None)
        delivered = deliver_output(demo, fn, output)
        assert [Path(item["path"]).read_bytes() for item in delivered[2:6]] == expected

    for allowed in (*results1, *results2):
        check_allowed_with_demo(demo, allowed)
    for blocked in private_files:
        with pytest.raises(InvalidPathError):
            check_allowed_with_demo(demo, blocked)


def test_render_outside_project_delivers_unicode_and_spaced_folder_names(monkeypatch, tmp_path):
    system_temp = tmp_path / "system-temp"
    system_temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_temp))
    output_root = tmp_path / "配音 輸出"
    folder = output_root / "job-1" / "render-1"
    folder.mkdir(parents=True)
    results = (folder / "dubbed.mp4", folder / "translated.srt", folder / "source.srt")
    for path, content in zip(results, (b"mp4-u", b"translated-u", b"source-u")):
        path.write_bytes(content)
    sibling = folder / "original-segments.json"
    sibling.write_text("[]", encoding="utf-8")

    job = Job(folder.parent, Path("input.mp4"), Path("input.wav"), 4, "en", "zh", [Segment(1, 0, 3, "Hi", "你好")])
    monkeypatch.setattr(app, "render_job", lambda *a: results)
    demo = app.build_app(Settings(output_root=output_root))
    monkeypatch.setattr(demo, "has_launched", True)
    fn = next(f for f in demo.fns.values() if f.fn.__name__ == "render")
    output = fn.fn(job, app.table_rows(job), None)
    delivered = deliver_output(demo, fn, output)
    assert [Path(item["path"]).read_bytes() for item in delivered[2:6]] == [b"mp4-u", b"mp4-u", b"translated-u", b"source-u"]
    with pytest.raises(InvalidPathError):
        check_allowed_with_demo(demo, sibling)


def test_startup_does_not_pass_allowed_paths_to_launch(monkeypatch, demo, tmp_path):
    calls = []
    monkeypatch.setenv("DUBBING_OUTPUT_DIR", str(tmp_path / "external-jobs"))
    monkeypatch.setattr(app, "build_app", lambda: demo)
    monkeypatch.setattr(demo, "launch", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["app.py"])
    monkeypatch.delenv("DUBBING_USERNAME", raising=False)
    monkeypatch.delenv("DUBBING_PASSWORD", raising=False)
    app.main()
    assert "allowed_paths" not in calls[0]


def test_render_refreshes_edited_translations_and_explains_shortening(monkeypatch, demo, tmp_path):
    job = Job(tmp_path, Path("input.mp4"), Path("input.wav"), 4, "zh", "en",
              [Segment(1, 0, 3, "售價一百元", "The price is 100 dollars.")])

    def render(*args):
        args[0].segments[0].target = "Price: $100."
        return (tmp_path / "dubbed.mp4", tmp_path / "translated.srt", tmp_path / "source.srt")

    monkeypatch.setattr(app, "render_job", render)
    output = handler(demo, "render")(job, app.table_rows(job), None)
    assert output[1][0][3] == "Price: $100."
    assert "自動縮短第 1 段" in output[-1]


def test_remaining_timing_error_keeps_editor_and_clears_outputs(monkeypatch, demo, tmp_path):
    job = Job(tmp_path, Path("input.mp4"), Path("input.wav"), 4, "zh", "en",
              [Segment(1, 0, 3, "原文", "Original translation")])

    def fail(*args):
        raise SpeechTimingError("已自動縮句並重新配音兩輪，仍需調整")

    monkeypatch.setattr(app, "render_job", fail)
    rows = app.table_rows(job)
    output = handler(demo, "render")(job, rows, None)
    assert output[:2] == (job, rows)
    assert output[2:6] == (None,) * 4
    assert "仍需調整" in output[-1]


def test_startup_keeps_service_local_and_sharing_disabled(monkeypatch, demo):
    calls = []
    monkeypatch.setattr(app, "build_app", lambda: demo)
    monkeypatch.setattr(demo, "launch", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["app.py"])
    monkeypatch.delenv("DUBBING_USERNAME", raising=False)
    monkeypatch.delenv("DUBBING_PASSWORD", raising=False)
    app.main()
    assert calls[0]["server_name"] == "127.0.0.1"
    assert calls[0]["share"] is False
    assert calls[0]["auth"] is None


def test_https_startup_skips_certificate_check_for_gradio_self_request(monkeypatch, demo, tmp_path):
    calls = []
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    monkeypatch.setattr(app, "build_app", lambda: demo)
    monkeypatch.setattr(demo, "launch", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["app.py", "--ssl-certfile", str(cert), "--ssl-keyfile", str(key)])
    monkeypatch.delenv("DUBBING_USERNAME", raising=False)
    monkeypatch.delenv("DUBBING_PASSWORD", raising=False)
    app.main()
    assert calls[0]["ssl_certfile"] == str(cert)
    assert calls[0]["ssl_keyfile"] == str(key)
    assert calls[0].get("ssl_verify") is False
    assert calls[0]["share"] is False


@pytest.mark.parametrize("flag", ["--ssl-certfile", "--ssl-keyfile"])
def test_https_startup_requires_certificate_and_key_together(monkeypatch, demo, tmp_path, flag):
    calls = []
    monkeypatch.setattr(app, "build_app", lambda: demo)
    monkeypatch.setattr(demo, "launch", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["app.py", flag, str(tmp_path / "only.pem")])
    monkeypatch.delenv("DUBBING_USERNAME", raising=False)
    monkeypatch.delenv("DUBBING_PASSWORD", raising=False)
    with pytest.raises(SystemExit) as exc:
        app.main()
    assert exc.value.code == 2
    assert calls == []


def test_https_launch_survives_an_untrusted_certificate(monkeypatch, demo, tmp_path):
    """Real Gradio launch(); only the TLS server and its requests to itself are faked."""
    url = "https://localhost:7860/"
    started = []

    def self_request(target, verify=True, **kwargs):
        if verify:
            raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] self-signed certificate")
        return httpx.Response(200, request=httpx.Request("GET", target))

    def start_server(**kwargs):
        started.append(kwargs)
        return "0.0.0.0", 7860, url, mock.Mock()

    monkeypatch.setattr(http_server, "start_server", start_server)
    monkeypatch.setattr(httpx, "get", self_request)
    monkeypatch.setattr(httpx, "head", self_request)
    monkeypatch.setattr(demo, "block_thread", lambda: None)
    monkeypatch.setattr(demo, "analytics_enabled", False)
    monkeypatch.setattr(app, "build_app", lambda: demo)
    monkeypatch.setattr(sys, "argv", ["app.py", "--host", "0.0.0.0", "--ssl-certfile", str(tmp_path / "cert.pem"),
                                      "--ssl-keyfile", str(tmp_path / "key.pem")])
    monkeypatch.delenv("DUBBING_USERNAME", raising=False)
    monkeypatch.delenv("DUBBING_PASSWORD", raising=False)
    try:
        app.main()
        assert started[0]["ssl_certfile"] == str(tmp_path / "cert.pem")
        assert demo.local_url == url
        assert demo.share is False
    finally:
        demo.close()


def retranslate_with(tmp_path, fake):
    job = Job(tmp_path, tmp_path / "original.mp4", tmp_path / "original.wav", 4, "zh", "en",
              [Segment(1, 0, 3, "原文", "Old translation")])
    demo = app.build_app(Settings(ollama_opener=fake))
    rows = [["1", "0.00–3.00 秒", "修正後的原文", "Old translation"]]
    return job, lambda progress: handler(demo, "retranslate")(job, rows, progress)


def test_retranslate_sends_edited_source_and_saves_the_new_translation(tmp_path):
    content = json.dumps({"segments": [{"id": 1, "text": "New translation"}]})
    fake = FakeOllama({"message": {"content": content}})
    _, retranslate = retranslate_with(tmp_path, fake)
    progress = []
    output = retranslate(lambda *args: progress.append(args))
    assert json.loads(fake.chat_payloads[0]["messages"][1]["content"])[0]["text"] == "修正後的原文"
    assert output[1][0][2:] == ["修正後的原文", "New translation"]
    saved = json.loads((tmp_path / "job.json").read_text(encoding="utf-8"))
    assert saved["segments"][0]["target"] == "New translation"
    assert progress == [(1.0, "翻譯中")]


def test_retranslate_shows_ollama_failure_and_keeps_the_old_translation(tmp_path):
    job, retranslate = retranslate_with(tmp_path, FakeOllama((500, "model runner stopped")))
    with pytest.raises(gr.Error, match="model runner stopped"):
        retranslate(lambda *_: None)
    assert job.segments[0].target == "Old translation"


def rendered_page(monkeypatch, tmp_path, fake):
    job = Job(tmp_path, tmp_path / "original.mp4", tmp_path / "original.wav", 4, "zh", "en",
              [Segment(1, 0, 3, "原文", "Old translation")])
    results = (tmp_path / "dubbed.mp4", tmp_path / "translated.srt", tmp_path / "source.srt")
    monkeypatch.setattr(app, "render_job", lambda *a: results)
    demo = app.build_app(Settings(ollama_opener=fake))
    render_fn = next(fn for fn in demo.fns.values() if fn.fn.__name__ == "render")
    retranslate_fn = next(fn for fn in demo.fns.values() if fn.fn.__name__ == "retranslate")
    rows = app.table_rows(job)
    render_result = render_fn.fn(job, rows, None, lambda *_: None)
    assert len(render_result) == len(render_fn.outputs)
    return job, rows, render_fn, retranslate_fn, dict(zip(render_fn.outputs, render_result))


def test_retranslate_clears_results_of_the_previous_render(monkeypatch, tmp_path):
    content = json.dumps({"segments": [{"id": 1, "text": "New translation"}]})
    job, rows, render_fn, retranslate_fn, page = rendered_page(
        monkeypatch, tmp_path, FakeOllama({"message": {"content": content}}),
    )
    result_components = render_fn.outputs[2:6]
    assert all(page[component] is not None for component in result_components)

    retranslate_result = retranslate_fn.fn(job, rows, lambda *_: None)
    assert len(retranslate_result) == len(retranslate_fn.outputs)
    page.update(zip(retranslate_fn.outputs, retranslate_result))
    assert all(page[component] is None for component in result_components)
    assert page[render_fn.outputs[1]][0][3] == "New translation"
    assert "重新產生配音" in page[render_fn.outputs[-1]]


def test_failed_retranslate_keeps_results_of_the_previous_render(monkeypatch, tmp_path):
    job, rows, render_fn, retranslate_fn, page = rendered_page(
        monkeypatch, tmp_path, FakeOllama((500, "model runner stopped")),
    )
    with pytest.raises(gr.Error, match="model runner stopped"):
        retranslate_fn.fn(job, rows, lambda *_: None)
    assert all(page[component] is not None for component in render_fn.outputs[2:6])
    assert page[render_fn.outputs[1]][0][3] == "Old translation"


def test_retranslate_keeps_earlier_files_and_a_new_render_shows_results_again(monkeypatch, tmp_path):
    content = json.dumps({"segments": [{"id": 1, "text": "New translation"}]})
    files = [tmp_path / name for name in ("dubbed.mp4", "translated.srt", "source.srt")]
    for path in files:
        path.write_bytes(path.name.encode())
    job, rows, render_fn, retranslate_fn, _ = rendered_page(
        monkeypatch, tmp_path, FakeOllama({"message": {"content": content}}),
    )

    new_rows = retranslate_fn.fn(job, rows, lambda *_: None)[1]
    assert [path.read_bytes() for path in files] == [path.name.encode() for path in files]

    rerendered = render_fn.fn(job, new_rows, None, lambda *_: None)
    assert all(value is not None for value in rerendered[2:6])


def test_retranslate_that_cannot_save_the_job_reports_an_error_and_updates_nothing(monkeypatch, tmp_path):
    job, rows, _, retranslate_fn, _ = rendered_page(
        monkeypatch, tmp_path, FakeOllama({"message": {"content": "unused"}}),
    )

    def full_disk(self):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Job, "save", full_disk)
    with pytest.raises(gr.Error, match="磁碟空間不足"):
        retranslate_fn.fn(job, rows, lambda *_: None)


def app_with_fake_media(monkeypatch, tmp_path, fake):
    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if "transcribe" in command:
            dubbing.atomic_json(Path(command[4]), [
                {"id": 1, "start": 0.5, "end": 1.5, "source": "第一句"},
                {"id": 2, "start": 2.0, "end": 3.0, "source": "第二句"},
            ])
        else:
            Path(command[-1]).write_bytes(b"audio")

    monkeypatch.setattr(dubbing, "probe_video", lambda *args: 4)
    monkeypatch.setattr(dubbing, "run_command", run)
    demo = app.build_app(Settings(output_root=tmp_path / "jobs", ollama_opener=fake))
    prepare = handler(demo, "prepare")
    return demo, lambda: list(prepare(str(original), "中文 → 英文", lambda *_: None))[-1], commands


def test_prepare_translation_failure_shows_the_source_text_and_next_step(monkeypatch, tmp_path):
    _, prepare, _ = app_with_fake_media(monkeypatch, tmp_path, FakeOllama((500, "model runner stopped")))
    job, rows, status, *outputs = prepare()
    assert job is not None
    assert [row[2:] for row in rows] == [["第一句", ""], ["第二句", ""]]
    assert outputs == [None] * 4
    assert "model runner stopped" in status and "依修正原文重新翻譯" in status


def test_prepare_keeps_recognized_text_when_ollama_drops_mid_answer(monkeypatch, tmp_path):
    def drop(*args, **kwargs):
        raise http.client.IncompleteRead(b"x", 9)

    _, prepare, _ = app_with_fake_media(monkeypatch, tmp_path, drop)
    job, rows, status, *outputs = prepare()
    assert job is not None
    assert [row[2:] for row in rows] == [["第一句", ""], ["第二句", ""]]
    assert outputs == [None] * 4
    assert "IncompleteRead" in status and "依修正原文重新翻譯" in status


def test_environment_check_reports_a_malformed_ollama_url(monkeypatch, tmp_path):
    monkeypatch.setattr(dubbing, "run_command", lambda *args, **kwargs: "ok")
    settings = Settings(ollama_url="http://localhost：11434", whisper_model=str(tmp_path),
                        cosyvoice_root=tmp_path, cosyvoice_model=tmp_path)
    name, ready, detail = dubbing.check_environment(settings)[-1]
    assert (name, ready) == ("Ollama", False)
    assert "OLLAMA_URL" in detail


def test_environment_status_button_formats_malformed_ollama_url(monkeypatch, tmp_path):
    monkeypatch.setattr(dubbing, "run_command", lambda *args, **kwargs: "ok")
    settings = Settings(ollama_url="http://localhost：11434", whisper_model=str(tmp_path),
                        cosyvoice_root=tmp_path, cosyvoice_model=tmp_path)
    demo = app.build_app(settings)
    result = handler(demo, "environment_status")()
    assert "[待設定] Ollama：" in result and "OLLAMA_URL" in result


def test_environment_check_reports_broken_http_reply_as_ollama_not_ready(monkeypatch, tmp_path):
    class FailingBody(io.BytesIO):
        def read(self, *args):
            raise http.client.IncompleteRead(b"x", 9)

    monkeypatch.setattr(dubbing, "run_command", lambda *args, **kwargs: "ok")
    settings = Settings(ollama_opener=lambda *args, **kwargs: FailingBody(),
                        whisper_model=str(tmp_path), cosyvoice_root=tmp_path, cosyvoice_model=tmp_path)
    name, ready, detail = dubbing.check_environment(settings)[-1]
    assert (name, ready) == ("Ollama", False)
    assert "Ollama 請求失敗" in detail and "IncompleteRead" in detail


def test_prepare_keeps_first_batch_when_second_batch_drops_mid_answer(monkeypatch, tmp_path):
    class FailingBody(io.BytesIO):
        def read(self, *args):
            raise http.client.IncompleteRead(b"x", 9)

    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video")
    transcript = [{"id": n, "start": float(n), "end": n + 0.5, "source": f"第 {n} 句"} for n in range(1, 14)]
    first_batch = json.dumps({"segments": [{"id": n, "text": f"Line {n}"} for n in range(1, 13)]})
    calls = 0

    def opener(request, timeout=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            return io.BytesIO(json.dumps({"message": {"content": first_batch}}).encode("utf-8"))
        return FailingBody()

    def run(command, **kwargs):
        if "transcribe" in command:
            dubbing.atomic_json(Path(command[4]), transcript)
        else:
            Path(command[-1]).write_bytes(b"audio")

    monkeypatch.setattr(dubbing, "probe_video", lambda *args: 20)
    monkeypatch.setattr(dubbing, "run_command", run)
    demo = app.build_app(Settings(output_root=tmp_path / "jobs", ollama_opener=opener))
    job, rows, status, *outputs = list(handler(demo, "prepare")(str(original), "中文 → 英文", lambda *_: None))[-1]
    assert job is not None
    assert calls == 2
    assert [row[2:] for row in rows] == [[f"第 {n} 句", f"Line {n}"] for n in range(1, 13)] + [["第 13 句", ""]]
    assert outputs == [None] * 4
    assert "IncompleteRead" in status and "依修正原文重新翻譯" in status
    saved = json.loads((job.folder / "job.json").read_text(encoding="utf-8"))
    assert [s["target"] for s in saved["segments"]] == [f"Line {n}" for n in range(1, 13)] + [""]


def test_retranslate_reports_dropped_reply_and_keeps_existing_translation(tmp_path):
    class FailingBody(io.BytesIO):
        def read(self, *args):
            raise http.client.IncompleteRead(b"x", 9)

    job, retranslate = retranslate_with(tmp_path, lambda *args, **kwargs: FailingBody())
    with pytest.raises(gr.Error, match="Ollama 請求失敗"):
        retranslate(lambda *_: None)
    assert job.segments[0].target == "Old translation"


def test_retranslate_after_failed_prepare_does_not_recognize_again(monkeypatch, tmp_path):
    content = json.dumps({"segments": [{"id": 1, "text": "First"}, {"id": 2, "text": "Second"}]})
    fake = FakeOllama((500, "model runner stopped"), {"message": {"content": content}})
    demo, prepare, commands = app_with_fake_media(monkeypatch, tmp_path, fake)
    job, rows, *_ = prepare()
    recorded = len(commands)
    output = handler(demo, "retranslate")(job, rows, lambda *_: None)
    assert [row[3] for row in output[1]] == ["First", "Second"]
    saved = json.loads((job.folder / "job.json").read_text(encoding="utf-8"))
    assert [segment["target"] for segment in saved["segments"]] == ["First", "Second"]
    assert len(commands) == recorded


def test_render_after_failed_prepare_still_requires_translations(monkeypatch, tmp_path):
    demo, prepare, _ = app_with_fake_media(monkeypatch, tmp_path, FakeOllama((500, "model runner stopped")))
    job, rows, *_ = prepare()
    with pytest.raises(gr.Error, match="請先完成所有段落的譯文"):
        handler(demo, "render")(job, rows, None, lambda *_: None)


def test_prepare_partial_translation_failure_keeps_finished_batches_and_blocks_render(monkeypatch, tmp_path):
    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video")
    transcript = [{"id": n, "start": float(n), "end": n + 0.5, "source": f"第 {n} 句"} for n in range(1, 14)]
    first_batch = json.dumps({"segments": [{"id": n, "text": f"Line {n}"} for n in range(1, 13)]})
    fake = FakeOllama(
        {"message": {"content": first_batch}},
        {"message": {"content": "invalid"}},
        {"message": {"content": "still invalid"}},
    )

    def run(command, **kwargs):
        if "transcribe" in command:
            dubbing.atomic_json(Path(command[4]), transcript)
        else:
            Path(command[-1]).write_bytes(b"audio")

    monkeypatch.setattr(dubbing, "probe_video", lambda *args: 20)
    monkeypatch.setattr(dubbing, "run_command", run)
    demo = app.build_app(Settings(output_root=tmp_path / "jobs", ollama_opener=fake))
    yields = list(handler(demo, "prepare")(str(original), "中文 → 英文", lambda *_: None))
    assert len(yields) == 2
    assert yields[0][0] is None and yields[0][1] == []
    job, rows, status, *outputs = yields[-1]
    assert job is not None
    assert [row[3] for row in rows] == [f"Line {n}" for n in range(1, 13)] + [""]
    assert outputs == [None] * 4
    assert "依修正原文重新翻譯" in status
    with pytest.raises(gr.Error, match="請先完成所有段落的譯文"):
        handler(demo, "render")(job, rows, None, lambda *_: None)


def test_retranslate_after_failed_prepare_allows_source_edits_and_retries_after_outage(monkeypatch, tmp_path):
    content = json.dumps({"segments": [{"id": 1, "text": "Fixed first"}, {"id": 2, "text": "Second"}]})
    fake = FakeOllama(
        (500, "model runner stopped"),
        (500, "still down"),
        {"message": {"content": content}},
    )
    demo, prepare, commands = app_with_fake_media(monkeypatch, tmp_path, fake)
    job, rows, *_ = prepare()
    recorded = len(commands)
    edited_rows = [list(row) for row in rows]
    edited_rows[0][2] = "修正後的第一句"

    retranslate = handler(demo, "retranslate")
    with pytest.raises(gr.Error, match="still down"):
        retranslate(job, edited_rows, lambda *_: None)
    assert job.segments[0].source == "修正後的第一句"
    assert [segment.target for segment in job.segments] == ["", ""]

    output = retranslate(job, edited_rows, lambda *_: None)
    assert json.loads(fake.chat_payloads[-1]["messages"][1]["content"])[0]["text"] == "修正後的第一句"
    assert [row[2:] for row in output[1]] == [["修正後的第一句", "Fixed first"], ["第二句", "Second"]]
    saved = json.loads((job.folder / "job.json").read_text(encoding="utf-8"))
    assert [(s["source"], s["target"]) for s in saved["segments"]] == [
        ("修正後的第一句", "Fixed first"),
        ("第二句", "Second"),
    ]
    assert len(commands) == recorded


def test_prepare_recognition_failure_through_pipeline_clears_job_and_raises_error(monkeypatch, tmp_path):
    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video")

    def run(command, **kwargs):
        if "transcribe" in command:
            raise DubbingError("asr broke")
        Path(command[-1]).write_bytes(b"audio")

    monkeypatch.setattr(dubbing, "probe_video", lambda *args: 4)
    monkeypatch.setattr(dubbing, "run_command", run)
    demo = app.build_app(Settings(output_root=tmp_path / "jobs"))
    generator = handler(demo, "prepare")(str(original), "中文 → 英文", lambda *_: None)
    assert next(generator)[0] is None
    failed = next(generator)
    assert failed[0] is None and failed[1] == [] and "asr broke" in failed[2]
    with pytest.raises(gr.Error, match="asr broke"):
        next(generator)


def test_prepare_disk_full_replaces_the_progress_status(monkeypatch, demo):
    def fail(*args):
        raise OSError(errno.ENOSPC, "No space left on device", "/secret/job.json")

    monkeypatch.setattr(app, "prepare_video", fail)
    generator = handler(demo, "prepare")("video.mp4", "中文 → 英文")
    assert next(generator)[0] is None
    failed = next(generator)
    assert failed[0] is None
    assert failed[1] == []
    assert failed[3:] == (None,) * 4
    assert "處理失敗" in failed[2] and "磁碟空間不足" in failed[2]
    assert "/secret" not in failed[2]
    with pytest.raises(gr.Error) as caught:
        next(generator)
    assert caught.value.message == failed[2].removeprefix("處理失敗：")


def test_retranslate_disk_full_keeps_the_job_and_edits(monkeypatch, tmp_path):
    job, retranslate = retranslate_with(tmp_path, FakeOllama())

    def fail(*args):
        raise OSError(errno.ENOSPC, "No space left on device", "/secret/job.json")

    monkeypatch.setattr(dubbing, "atomic_json", fail)
    with pytest.raises(gr.Error, match="磁碟空間不足"):
        retranslate(lambda *_: None)
    assert len(job.segments) == 1
    assert job.segments[0].source == "修正後的原文"
    assert job.segments[0].target == "Old translation"


def test_render_disk_full_keeps_the_job(monkeypatch, demo, tmp_path):
    job = Job(tmp_path, tmp_path / "original.mp4", tmp_path / "original.wav", 4, "zh", "en",
              [Segment(1, 0, 3, "原文", "Old translation")])
    rows = app.table_rows(job)

    def fail(*args):
        raise OSError(errno.ENOSPC, "No space left on device", "/secret/job.json")

    monkeypatch.setattr(app, "render_job", fail)
    with pytest.raises(gr.Error, match="磁碟空間不足"):
        handler(demo, "render")(job, rows, None)
    assert job.segments == [Segment(1, 0, 3, "原文", "Old translation")]


@pytest.mark.parametrize("exc,expected_detail", [
    (PermissionError(errno.EACCES, "Permission denied", "/secret/job.json"), "Permission denied"),
    (shutil.SameFileError("'/secret/a' and '/secret/a' are the same file"), "SameFileError"),
])
def test_file_errors_show_the_reason_without_the_path(monkeypatch, demo, tmp_path, exc, expected_detail):
    def fail(*args):
        raise exc

    monkeypatch.setattr(app, "prepare_video", fail)
    generator = handler(demo, "prepare")("video.mp4", "中文 → 英文")
    assert next(generator)[0] is None
    failed = next(generator)
    assert "無法讀寫檔案" in failed[2] and expected_detail in failed[2]
    assert "/secret" not in failed[2]
    with pytest.raises(gr.Error) as caught:
        next(generator)
    assert "無法讀寫檔案" in caught.value.message and expected_detail in caught.value.message
    assert "/secret" not in caught.value.message

    job, retranslate = retranslate_with(tmp_path, FakeOllama())
    monkeypatch.setattr(dubbing, "atomic_json", fail)
    with pytest.raises(gr.Error) as caught:
        retranslate(lambda *_: None)
    assert "無法讀寫檔案" in caught.value.message and expected_detail in caught.value.message
    assert "/secret" not in caught.value.message

    render_job_obj = Job(tmp_path, tmp_path / "original.mp4", tmp_path / "original.wav", 4, "zh", "en",
                         [Segment(1, 0, 3, "原文", "Old translation")])
    rows = app.table_rows(render_job_obj)
    monkeypatch.setattr(app, "render_job", fail)
    with pytest.raises(gr.Error) as caught:
        handler(demo, "render")(render_job_obj, rows, None)
    assert "無法讀寫檔案" in caught.value.message and expected_detail in caught.value.message
    assert "/secret" not in caught.value.message


def failed_prepare(tmp_path, generator):
    """Consume a failing prepare; return the page status and the raised error."""
    assert next(generator)[0] is None
    failed = next(generator)
    assert failed[0] is None and failed[1] == [] and failed[3:] == (None,) * 4
    with pytest.raises(gr.Error) as caught:
        next(generator)
    assert failed[2] == f"處理失敗：{caught.value.message}"
    assert str(tmp_path) not in failed[2]
    return failed[2], caught.value


def test_prepare_disk_full_while_copying_the_video_through_pipeline(monkeypatch, tmp_path):
    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video")

    def full(source, target):
        raise OSError(errno.ENOSPC, "No space left on device", str(target))

    monkeypatch.setattr(dubbing, "probe_video", lambda *args: 4)
    monkeypatch.setattr(shutil, "copyfile", full)
    demo = app.build_app(Settings(output_root=tmp_path / "jobs"))
    generator = handler(demo, "prepare")(str(original), "中文 → 英文", lambda *_: None)
    status, error = failed_prepare(tmp_path, generator)
    assert "磁碟空間不足" in status and "DUBBING_OUTPUT_DIR" in status
    assert error.__cause__.errno == errno.ENOSPC


def test_prepare_unusable_job_folder_shows_the_reason_without_the_path(monkeypatch, tmp_path):
    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video")
    blocked = tmp_path / "jobs"
    blocked.write_text("not a folder")
    monkeypatch.setattr(dubbing, "probe_video", lambda *args: 4)
    demo = app.build_app(Settings(output_root=blocked))
    generator = handler(demo, "prepare")(str(original), "中文 → 英文", lambda *_: None)
    status, error = failed_prepare(tmp_path, generator)
    assert "無法讀寫檔案：File exists" in status
    assert isinstance(error.__cause__, FileExistsError)


def test_render_missing_job_folder_shows_the_reason_without_the_path(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "cosyvoice3.yaml").write_text("")
    folder = tmp_path / "removed"
    folder.mkdir()
    job = Job(folder, folder / "original.mp4", folder / "original.wav", 4, "zh", "en",
              [Segment(1, 0, 3, "原文", "Old translation")])
    rows = app.table_rows(job)
    demo = app.build_app(Settings(cosyvoice_model=model))
    # The folder disappears right after the edits are saved, so the real render_job fails.
    save = job.save

    def save_then_remove():
        save()
        shutil.rmtree(folder)

    job.save = save_then_remove
    with pytest.raises(gr.Error) as caught:
        handler(demo, "render")(job, rows, None, lambda *_: None)
    assert caught.value.message == "無法讀寫檔案：No such file or directory"
    assert isinstance(caught.value.__cause__, FileNotFoundError)


def test_retranslate_succeeds_after_space_is_freed(monkeypatch, tmp_path):
    content = json.dumps({"segments": [{"id": 1, "text": "New translation"}]})
    job, retranslate = retranslate_with(tmp_path, FakeOllama({"message": {"content": content}}))
    job.save()
    before = (tmp_path / "job.json").read_bytes()

    def full(path, *args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device", str(path))

    with monkeypatch.context() as disk:
        disk.setattr(Path, "write_text", full)
        with pytest.raises(gr.Error, match="磁碟空間不足"):
            retranslate(lambda *_: None)
    assert (tmp_path / "job.json").read_bytes() == before

    output = retranslate(lambda *_: None)
    assert output[1][0][2:] == ["修正後的原文", "New translation"]
    saved = json.loads((tmp_path / "job.json").read_text(encoding="utf-8"))
    assert saved["segments"][0]["target"] == "New translation"


def run_main(monkeypatch, fake_launch):
    """Run app.main() with the real build_app(); only launch() is replaced."""
    monkeypatch.setattr(gr.Blocks, "launch", fake_launch)
    monkeypatch.setattr(sys, "argv", ["app.py"])
    monkeypatch.delenv("DUBBING_USERNAME", raising=False)
    monkeypatch.delenv("DUBBING_PASSWORD", raising=False)
    app.main()


def test_page_copies_are_removed_when_the_program_stops(monkeypatch, tmp_path):
    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    folders = []

    def fake_launch(self, **kwargs):
        folder = Path(os.environ["GRADIO_TEMP_DIR"])
        assert folder.is_dir()
        assert {block.GRADIO_CACHE for block in self.blocks.values()} == {str(folder)}
        (folder / "upload").mkdir()
        (folder / "upload" / "me.mp4").write_bytes(b"private")
        folders.append(folder)

    run_main(monkeypatch, fake_launch)

    assert len(folders) == 1
    assert not folders[0].exists()
    assert "GRADIO_TEMP_DIR" not in os.environ


@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError])
def test_page_copies_are_removed_when_startup_or_shutdown_raises(monkeypatch, tmp_path, error):
    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    folders = []

    def fake_launch(self, **kwargs):
        folder = Path(os.environ["GRADIO_TEMP_DIR"])
        (folder / "me.mp4").write_bytes(b"private")
        folders.append(folder)
        raise error

    with pytest.raises(error):
        run_main(monkeypatch, fake_launch)

    assert not folders[0].exists()
    assert "GRADIO_TEMP_DIR" not in os.environ


@pytest.mark.parametrize("exists", [True, False])
def test_custom_gradio_temp_dir_is_respected_and_only_our_folder_is_removed(monkeypatch, tmp_path, exists):
    custom = tmp_path / "custom"
    if exists:
        custom.mkdir()
        (custom / "other.txt").write_text("keep")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(custom))
    folders = []

    def fake_launch(self, **kwargs):
        folder = Path(os.environ["GRADIO_TEMP_DIR"])
        assert folder.parent == custom and folder.is_dir()
        folders.append(folder)

    run_main(monkeypatch, fake_launch)

    assert not folders[0].exists()
    assert os.environ["GRADIO_TEMP_DIR"] == str(custom)
    if exists:
        assert (custom / "other.txt").read_text() == "keep"


def test_rendered_page_copies_live_in_private_folder_and_are_removed_on_exit(monkeypatch, tmp_path):
    system_temp = tmp_path / "system-temp"
    system_temp.mkdir()
    job_dir = tmp_path / "jobs" / "job-1" / "render-1"
    job_dir.mkdir(parents=True)
    results = (job_dir / "dubbed.mp4", job_dir / "translated.srt", job_dir / "source.srt")
    expected = (b"mp4-copy", b"translated-copy", b"source-copy")
    for path, content in zip(results, expected):
        path.write_bytes(content)
    job = Job(job_dir.parent, Path("input.mp4"), Path("input.wav"), 4, "zh", "en",
              [Segment(1, 0, 3, "原文", "Translation")])

    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(system_temp))
    monkeypatch.setattr(app, "render_job", lambda *a: results)
    recorded = {}

    def fake_launch(self, **kwargs):
        try:
            folder = Path(os.environ["GRADIO_TEMP_DIR"])
            assert self.GRADIO_CACHE == str(folder)
            assert self.delete_cache is None
            assert gr.utils.get_upload_folder() == str(folder)
            assert gr.routes.App.create_app(self).uploaded_file_dir == str(folder)

            monkeypatch.setattr(self, "has_launched", True)
            render_fn = next(fn for fn in self.fns.values() if fn.fn.__name__ == "render")
            output = render_fn.fn(job, app.table_rows(job), None)
            delivered = deliver_output(self, render_fn, output)
            copies = [Path(item["path"]) for item in delivered[2:6]]
            assert [copy.read_bytes() for copy in copies] == [expected[0], *expected]
            assert all(copy.resolve().is_relative_to(folder.resolve()) for copy in copies)
            assert list(system_temp.iterdir()) == [folder]
            recorded["folder"] = folder
            recorded["copies"] = copies
        finally:
            self.close()

    run_main(monkeypatch, fake_launch)

    assert not recorded["folder"].exists()
    assert all(not copy.exists() for copy in recorded["copies"])
    assert list(system_temp.iterdir()) == []


@pytest.mark.parametrize("argv,username,password", [
    (["app.py", "--ssl-certfile", "only.pem"], None, None),
    (["app.py", "--ssl-keyfile", "only.pem"], None, None),
    (["app.py"], "alice", None),
    (["app.py"], None, "secret"),
])
@pytest.mark.parametrize("use_custom_dir", [False, True])
def test_usage_errors_create_no_gradio_folder(monkeypatch, tmp_path, argv, username, password, use_custom_dir):
    system_temp = tmp_path / "system-temp"
    system_temp.mkdir()
    missing_custom = tmp_path / "should-not-exist"
    monkeypatch.setattr(tempfile, "tempdir", str(system_temp))
    if use_custom_dir:
        monkeypatch.setenv("GRADIO_TEMP_DIR", str(missing_custom))
    else:
        monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    if username is None:
        monkeypatch.delenv("DUBBING_USERNAME", raising=False)
    else:
        monkeypatch.setenv("DUBBING_USERNAME", username)
    if password is None:
        monkeypatch.delenv("DUBBING_PASSWORD", raising=False)
    else:
        monkeypatch.setenv("DUBBING_PASSWORD", password)

    launched = []
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **kwargs: launched.append(kwargs))
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as caught:
        app.main()

    assert caught.value.code == 2
    assert launched == []
    assert list(system_temp.iterdir()) == []
    assert not missing_custom.exists()
    if use_custom_dir:
        assert os.environ["GRADIO_TEMP_DIR"] == str(missing_custom)
    else:
        assert "GRADIO_TEMP_DIR" not in os.environ


def test_existing_gradio_and_old_app_folders_are_left_alone(monkeypatch, tmp_path):
    legacy = tmp_path / "gradio"
    stale = tmp_path / "video-dubbing-old"
    legacy.mkdir()
    stale.mkdir()
    (legacy / "other.mp4").write_bytes(b"legacy")
    (stale / "other.mp4").write_bytes(b"stale")
    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    folders = []

    def fake_launch(self, **kwargs):
        folder = Path(os.environ["GRADIO_TEMP_DIR"])
        assert folder not in {legacy, stale}
        folders.append(folder)

    run_main(monkeypatch, fake_launch)

    assert len(folders) == 1
    assert not folders[0].exists()
    assert (legacy / "other.mp4").read_bytes() == b"legacy"
    assert (stale / "other.mp4").read_bytes() == b"stale"


def test_two_concurrent_runs_do_not_delete_each_others_files(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "import app\n"
        "with app.private_gradio_folder():\n"
        "    folder = Path(os.environ['GRADIO_TEMP_DIR'])\n"
        "    (folder / 'marker.txt').write_text(sys.argv[1], encoding='utf-8')\n"
        "    print(folder, flush=True)\n"
        "    sys.stdin.readline()\n"
    )
    env = {**os.environ, "GRADIO_TEMP_DIR": str(tmp_path), "PYTHONPATH": str(repo_root)}
    first = subprocess.Popen(
        [sys.executable, "-c", script, "one"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    second = subprocess.Popen(
        [sys.executable, "-c", script, "two"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    try:
        folder_one = Path(first.stdout.readline().strip())
        folder_two = Path(second.stdout.readline().strip())
        assert folder_one != folder_two
        assert folder_one.parent == tmp_path and folder_two.parent == tmp_path
        assert (folder_one / "marker.txt").read_text(encoding="utf-8") == "one"
        assert (folder_two / "marker.txt").read_text(encoding="utf-8") == "two"

        first.stdin.write("\n")
        first.stdin.flush()
        assert first.wait(timeout=15) == 0, first.stderr.read()
        assert not folder_one.exists()
        assert (folder_two / "marker.txt").read_text(encoding="utf-8") == "two"

        second.stdin.write("\n")
        second.stdin.flush()
        assert second.wait(timeout=15) == 0, second.stderr.read()
        assert not folder_two.exists()
        assert list(tmp_path.iterdir()) == []
    finally:
        for proc in (first, second):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


def test_custom_gradio_temp_dir_restores_and_cleans_up_on_error(monkeypatch, tmp_path):
    custom = tmp_path / "custom"
    custom.mkdir()
    (custom / "other.txt").write_text("keep")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(custom))
    folders = []

    def fake_launch(self, **kwargs):
        folder = Path(os.environ["GRADIO_TEMP_DIR"])
        (folder / "me.mp4").write_bytes(b"private")
        folders.append(folder)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_main(monkeypatch, fake_launch)

    assert len(folders) == 1
    assert not folders[0].exists()
    assert os.environ["GRADIO_TEMP_DIR"] == str(custom)
    assert (custom / "other.txt").read_text() == "keep"


def test_build_app_failure_still_removes_folder_and_restores_env(monkeypatch, tmp_path):
    custom = tmp_path / "custom"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(custom))
    monkeypatch.setattr(sys, "argv", ["app.py"])
    monkeypatch.delenv("DUBBING_USERNAME", raising=False)
    monkeypatch.delenv("DUBBING_PASSWORD", raising=False)
    folders = []

    def fail_build():
        folder = Path(os.environ["GRADIO_TEMP_DIR"])
        (folder / "partial").write_text("temp")
        folders.append(folder)
        raise RuntimeError("boom")

    monkeypatch.setattr(app, "build_app", fail_build)

    with pytest.raises(RuntimeError, match="boom"):
        app.main()

    assert len(folders) == 1
    assert not folders[0].exists()
    assert os.environ["GRADIO_TEMP_DIR"] == str(custom)


def test_empty_gradio_temp_dir_falls_back_to_system_temp_and_restores_empty_string(monkeypatch, tmp_path):
    monkeypatch.setenv("GRADIO_TEMP_DIR", "")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    folders = []

    def fake_launch(self, **kwargs):
        folder = Path(os.environ["GRADIO_TEMP_DIR"])
        assert folder.parent == tmp_path and folder.is_dir()
        folders.append(folder)

    run_main(monkeypatch, fake_launch)

    assert len(folders) == 1
    assert not folders[0].exists()
    assert os.environ["GRADIO_TEMP_DIR"] == ""


def test_relative_custom_gradio_temp_dir_works_and_restores_original_value(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GRADIO_TEMP_DIR", "rel-cache")
    folders = []

    def fake_launch(self, **kwargs):
        folder = Path(os.environ["GRADIO_TEMP_DIR"])
        assert folder.parent.resolve() == (tmp_path / "rel-cache").resolve()
        assert folder.is_dir()
        folders.append(folder)

    run_main(monkeypatch, fake_launch)

    assert len(folders) == 1
    assert not folders[0].exists()
    assert os.environ["GRADIO_TEMP_DIR"] == "rel-cache"


def test_cleanup_error_at_exit_does_not_raise_or_leak_env(monkeypatch, tmp_path):
    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def busy_rmtree(name, onexc=None, **kwargs):
        onexc(os.unlink, name, OSError(errno.EBUSY, "Device or resource busy"))

    monkeypatch.setattr(tempfile, "_rmtree", busy_rmtree)
    folders = []

    def fake_launch(self, **kwargs):
        folders.append(Path(os.environ["GRADIO_TEMP_DIR"]))

    run_main(monkeypatch, fake_launch)

    assert len(folders) == 1
    assert "GRADIO_TEMP_DIR" not in os.environ
