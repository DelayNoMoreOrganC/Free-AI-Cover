"""Local one-click covers, paired auditions, and read-only result history."""
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
import wave

import gradio as gr

APP = Path(__file__).resolve().parents[2]
ROOT = APP.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from voice_catalog import get_model
from voice_cards import singing_cards, pin_singing, import_pair, describe, alternatives, require_version
from voice_identity import snapshot_for_model

WORKER = TOOLS / "cover_workflow.py"
OUTPUTS = ROOT / "outputs" / "covers"
# Keep these names for existing local callers; selected voices use the catalog.
MODEL = APP / "logs" / "example" / "example.pth"
INDEX = MODEL.parent / "example.index"
MANUAL = [(f"人声和伴奏降 {n} 个半音",f"down_{n}") for n in range(1,5)] + [
    ("男声唱女歌 · 人声低八度", "lower"), ("女声唱男歌 · 人声高八度", "higher")]
PRESETS = [("智能匹配", "smart"), *MANUAL,
    ("旧版自动匹配", "natural"),
    ("男声唱女歌 · 自动选原调或低八度", "female_to_male"),
    ("女声唱男歌 · 自动选原调或高八度", "male_to_female"),
    ("人声和伴奏一起降调 · 自动降 0–4 半音", "linked"),
    ("保持原曲音区", "original"),
]
PRESET_LABELS = {value: label for label, value in PRESETS}
_RUNNING = {}
_ACTIVE = set()
_CANCELLED = set()
_LOCK = threading.Lock()


def _status(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _ready(identifier=None):
    try:
        get_model(identifier)
        return True
    except (OSError, ValueError):
        return False


def _voice_options(selected=None):
    return singing_cards(selected)


def _set_default(key):
    try:
        name = pin_singing(key)
        choices, selected = singing_cards(key)
        gr.Info(f"已将 {name} 设为默认翻唱声线。")
        return gr.update(choices=choices, value=selected)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error


def _voice_hint(identifier, preset="smart", boost=False, harmonies=False):
    if not identifier:
        return "请选一张歌声卡。没有卡片时，先到「我的声线」创建或恢复。"
    try:
        name = describe(get_model(identifier))
    except (OSError, ValueError):
        return "当前声音不可用，请刷新卡片并重新选择。"
    parts = [f"当前声线　**{name}**", PRESET_LABELS.get(preset, "请选择音高")]
    if boost:
        parts.append("突出人声")
    if harmonies:
        parts.append("保留和声")
    return "　·　".join(parts)


def _source_snapshot(source):
    """Fingerprint a stable source without loading the song into memory."""
    try:
        source = Path(source)
        before = source.stat()
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        after = source.stat()
    except OSError as error:
        raise gr.Error("原曲文件已无法读取，请重新上传并生成对比试听。") from error
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise gr.Error("原曲文件在读取时发生变化，请重新上传并生成对比试听。")
    return {"source_size": after.st_size, "source_mtime_ns": after.st_mtime_ns,
            "source_sha256": digest.hexdigest()}


def _check_source(request, snapshot=None):
    current = snapshot if snapshot is not None else _source_snapshot(request["audio_path"])
    if any(request.get(key) != current[key] for key in ("source_size", "source_mtime_ns", "source_sha256")):
        raise gr.Error("原曲文件已发生变化，不能继续使用这次试听设置。请重新上传并生成对比试听。")


def _request(audio_path, mode, boost, target_model=None, preserve_harmonies=False, preview_start=None):
    if not audio_path or not Path(audio_path).is_file():
        raise gr.Error("请先上传要生成的原曲。")
    if mode not in PRESET_LABELS:
        raise gr.Error("请选择有效的演唱预设。")
    if isinstance(preview_start, str):
        value = preview_start.strip().replace("：", ":")
        if not value:
            preview_start = None
        elif re.fullmatch(r"\d{1,5}:[0-5]?\d(?:\.\d+)?", value):
            minutes, seconds = value.split(":")
            preview_start = int(minutes) * 60 + float(seconds)
        elif re.fullmatch(r"\d+(?:\.\d+)?", value):
            preview_start = float(value)
        else:
            raise gr.Error("试听起点可以填 66 或 1:06，留空自动找高音段。")
    if preview_start is not None and (isinstance(preview_start, bool) or not isinstance(preview_start, (int, float)) or not math.isfinite(preview_start) or preview_start < 0):
        raise gr.Error("试听起点应为不小于零的秒数。")
    try:
        voice = get_model(target_model)
        require_version(voice["id"])
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    source = Path(audio_path).resolve()
    source_snapshot = _source_snapshot(source)
    stat = Path(voice["model"]).stat()
    try:
        assets = snapshot_for_model(voice["model"], voice["index"])
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return {
        "audio_path": str(source), "mode": mode, "boost": bool(boost),
        "target_model": voice["id"], "model": voice["model"],
        "index": voice["index"], "model_label": voice["label"],
        "model_size": stat.st_size, "model_mtime_ns": stat.st_mtime_ns,
        "preserve_harmonies": bool(preserve_harmonies),
        "preview_start": preview_start, "asset_snapshot": assets,
        "inference_settings": assets["settings"],
        **source_snapshot,
    }


def _saved_request(value):
    if not isinstance(value, dict) or not value.get("audio_path"):
        raise gr.Error("请先生成对比试听，再选择一个版本。")
    request = _request(value["audio_path"], value.get("mode", "natural"), value.get("boost", False),
                       value.get("model") or value.get("target_model"), value.get("preserve_harmonies", False), value.get("preview_start"))
    _check_source(value, request)
    if any(value.get(key) not in (None, request[key]) for key in ("model_size", "model_mtime_ns")):
        raise gr.Error("试听后声线文件发生了变化，请重新生成对比试听。")
    expected = value.get("asset_snapshot")
    if expected is not None and any(expected.get(key) != request["asset_snapshot"].get(key)
                                    for key in ("model_sha256", "index_sha256", "f0_stats_sha256", "manifest_sha256", "release_id")):
        raise gr.Error("试听后声线或索引发生了变化，请重新生成对比试听。")
    for key in ("inference_settings", "resolved_pitch_shift", "asset_snapshot"):
        if key in value:
            request[key] = value[key]
    return request


def _completed_request(request, result):
    """Keep the audition's exact decision and durable input for a full render."""
    source = result["input_audio"]
    return {**request, "audio_path": source, **_source_snapshot(source),
            "inference_settings": result["inference_settings"],
            "asset_snapshot": result["asset_snapshot"],
            "resolved_pitch_shift": int(result["pitch_shift"])}


def _new_group():
    value = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    with _LOCK:
        _ACTIVE.add(value)
    return value


def _cancelled(group):
    with _LOCK:
        return group in _CANCELLED


def _stop_process(process):
    """Reap this worker before its queue slot is released."""
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _finish_group(group):
    with _LOCK:
        process = _RUNNING.get(group)
    try:
        _stop_process(process)
    finally:
        with _LOCK:
            if _RUNNING.get(group) is process:
                _RUNNING.pop(group, None)
            _ACTIVE.discard(group)
            _CANCELLED.discard(group)


def _write_request(job_dir, request, preview):
    path = job_dir / "ui-request.json"
    data = {**request, "preview": bool(preview)}
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def _valid_final(result_file, result):
    root = OUTPUTS.resolve()
    metadata = Path(result_file).resolve(strict=True)
    if metadata.name != "result.json" or not metadata.is_relative_to(root):
        raise ValueError("请选择成品历史中的有效记录。")
    audio = Path(result["final_audio"]).resolve(strict=True)
    if not audio.is_relative_to(root) or not audio.is_relative_to(metadata.parent) or audio.suffix.lower() != ".wav":
        raise ValueError("历史成品路径无效。")
    with wave.open(str(audio), "rb") as stream:
        frames, channels, width = stream.getnframes(), stream.getnchannels(), stream.getsampwidth()
        if frames <= 0 or channels not in (1, 2) or audio.stat().st_size < frames * channels * width:
            raise ValueError("成品文件不完整。")
    return audio


def _worker_events(request, preview, group, prefix=""):
    if _cancelled(group):
        yield {"status": "已取消本次生成。", "running": False, "job_id": group, "cancelled": True}
        return
    try:
        _check_source(request)
    except gr.Error as error:
        yield {"status": str(error.message), "running": False, "job_id": group, "error": True}
        return
    if not WORKER.is_file():
        raise gr.Error("一键翻唱组件尚未准备好。")
    title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(request["audio_path"]).stem).strip(" .")[:70] or "歌曲"
    job_dir = OUTPUTS / (title + "-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    job_dir.mkdir(parents=True, exist_ok=False)
    _write_request(job_dir, request, preview)
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    environment["APPLIO_CONFIG_FILE"] = str(APP / "assets" / "config.json")
    environment.setdefault("OMP_NUM_THREADS", "8")
    command = [str(APP / "env" / "python.exe"), "-u", str(WORKER),
               "--input", request["audio_path"], "--output-dir", str(job_dir),
               "--mode", request["mode"], "--model", request["model"],
               "--index", request["index"], "--vocal-boost-db", "2" if request["boost"] else "0",
               "--request-json", str(job_dir / "ui-request.json")]
    if preview:
        command.append("--preview")
    if request.get("preserve_harmonies"):
        command.append("--preserve-harmonies")
    process = None
    try:
        with (job_dir / "processing.log").open("wb", buffering=0) as log:
            if _cancelled(group):
                yield {"status": "已取消本次生成。", "running": False, "job_id": group, "cancelled": True}
                return
            process = subprocess.Popen(command, cwd=APP, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            with _LOCK:
                _RUNNING[group] = process
                cancelled = group in _CANCELLED
            if cancelled:
                _stop_process(process)
            while process.poll() is None:
                if _cancelled(group):
                    _stop_process(process)
                    break
                state = _status(job_dir / "status.json")
                progress = max(0, min(100, int(float(state.get("progress", 0)) * 100)))
                message = state.get("message", "正在准备歌曲…")
                yield {"status": f"**{prefix}{message}**\n\n进度 {progress}%", "running": True, "job_id": group}
                time.sleep(0.7)
        if _cancelled(group):
            yield {"status": "已取消本次生成。", "running": False, "job_id": group, "cancelled": True}
            return
        result = _status(job_dir / "result.json")
        if process.returncode != 0 or not result.get("final_audio"):
            state = _status(job_dir / "status.json")
            message = state.get("message", "本次未能完成，请重试或更换音频文件。")
            yield {"status": "生成未完成：" + str(message), "running": False, "job_id": group, "error": True}
            return
        audio = _valid_final(job_dir / "result.json", result)
        result["final_audio"] = str(audio)
        result["result_file"] = str(job_dir / "result.json")
        yield {"status": _result_message(result), "running": False, "job_id": group,
               "result": result, "request": _completed_request(request, result)}
    except Exception as error:
        with (job_dir / "ui-error.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        yield {"status": "生成未完成：" + str(error), "running": False, "job_id": group, "error": True}
    finally:
        try:
            _stop_process(process)
        finally:
            with _LOCK:
                if _RUNNING.get(group) is process:
                    _RUNNING.pop(group, None)


def _decision(result):
    value = {-12: "人声低八度（−12 半音）", 12: "人声高八度（+12 半音）", 0: "原音区"}.get(result.get("pitch_shift"), "已匹配")
    if result.get("backing_shift"):
        value = f'人声和伴奏降 {abs(result["backing_shift"])} 个半音'
    if result.get("lead_focus_seconds"):
        value += " · 高声部优先"
    if result.get("preview"):
        start = round(result.get("excerpt_start_seconds", 0))
        value += f" · 从 {start // 60}:{start % 60:02d} 开始"
    song = result.get("song_register")
    if song and (not result.get("preview") or result.get("excerpt_start_seconds", 0) <= song["peak_seconds"] < result.get("excerpt_start_seconds", 0) + 30):
        at = round(song["peak_seconds"])
        value += f" · 高音参考位置 {at // 60}:{at % 60:02d}"
    return value


def _result_message(result):
    seconds = max(0, round(float(result.get("duration_seconds", 0))))
    label = "试听片段" if result.get("preview") else "完整翻唱"
    mode = result.get("preset", result.get("mode", "natural"))
    name = (result.get("model_label") or Path(result.get("model", "目标声线")).stem).split(" · ")[0]
    message = f"**{label}已生成 · {seconds // 60}:{seconds % 60:02d}**　{name} · {PRESET_LABELS.get(mode, mode)}"
    message += "\n\n" + _decision(result) + "　已合回伴奏。"
    warnings = result.get("warnings", [])
    if isinstance(warnings, list):
        for warning in warnings:
            if isinstance(warning, str) and warning.strip():
                message += "\n\n" + warning.strip()
    return message


def _single_events(request, preview):
    group = _new_group()
    try:
        yield {"status": "正在准备歌曲…", "running": True, "job_id": group, "clear_result": True}
        yield from _worker_events(request, preview, group)
    finally:
        _finish_group(group)


def _comparison_events(audio_path, mode, boost, target_model=None, preserve_harmonies=False,
                       preview_start=None, *, other=None, smart=False):
    first = _request(audio_path, mode if other else "original", boost, target_model, preserve_harmonies, preview_start)
    if other:
        second = _request(audio_path, mode, boost, other, preserve_harmonies, preview_start)
        _check_source(first, second)
        if first["asset_snapshot"]["model_sha256"] == second["asset_snapshot"]["model_sha256"]:
            raise gr.Error("请选择两种不同的声音版本。")
        labels = [describe(get_model(item["target_model"])) for item in (first, second)]
    else:
        second = {**first, "mode": "smart" if mode == "original" else mode}
        labels = ["原版音区试听", "预设试听" if mode != "original" else "自动匹配"]
    group = _new_group()
    details = []
    try:
        yield {"status": "正在准备同一段原曲的两版试听…", "running": True, "job_id": group, "clear_comparison": True}
        for n, (request, side) in enumerate(((first, "left"), (second, "right"))):
            request["smart_window"] = smart
            tag = "AB"[n] + " · " + labels[n]
            for event in _worker_events(request, True, group, f"{tag}（{n+1}/2）· "):
                if not event.get("result"):
                    yield event
                    if event.get("cancelled") or event.get("error"):
                        return
                    continue
                result = event["result"]
                if not n:
                    # Both renders can use the durable copy, even after upload cache expiry.
                    second.update(audio_path=result["input_audio"], **_source_snapshot(result["input_audio"]))
                    if smart:
                        second["preview_start"] = result["excerpt_start_seconds"]
                detail = tag + "　" + _decision(result)
                details.append(detail + "".join("　" + w for w in result.get("warnings", []) if "和声" not in w))
                if n and not other and result["pitch_shift"] == 0 and not result.get("lead_focus_seconds"):
                    details.append("两版均为原音区，听感可能相同。")
                yield {"status": "\n\n".join(details), "running": not n, "job_id": group,
                       side + "_audio": result["final_audio"], side + "_label": detail,
                       side + "_request": event["request"], "comparison_done": bool(n), "refresh_history": bool(n)}
    finally:
        _finish_group(group)


def _buttons(status, audio=None, download=None, running=False, job_id=""):
    """Original seven outputs retained for older local API clients."""
    return (status, audio, download if download is not None else gr.update(value=None, visible=False),
            gr.update(interactive=not running), gr.update(interactive=not running),
            gr.update(visible=running), job_id if running else "")


def run_cover(audio_path, mode, boost, target_model=None, preserve_harmonies=False, *, preview=False):
    request = _request(audio_path, mode, boost, target_model, preserve_harmonies)
    for event in _single_events(request, preview):
        if event.get("result"):
            result = event["result"]
            yield _buttons(event["status"], gr.update(value=result["final_audio"], label="30秒试听" if preview else "完整翻唱"),
                           gr.update(value=result["final_audio"], label="下载试听片段" if preview else "下载完整歌曲", visible=True))
        else:
            yield _buttons(event["status"], running=event.get("running", False), job_id=event.get("job_id", ""))


def run_full(audio_path, mode, boost, target_model=None, preserve_harmonies=False):
    yield from run_cover(audio_path, mode, boost, target_model, preserve_harmonies, preview=False)


def run_preview(audio_path, mode, boost, target_model=None, preserve_harmonies=False):
    yield from run_cover(audio_path, mode, boost, target_model, preserve_harmonies, preview=True)


def cancel_cover(job_id):
    with _LOCK:
        if job_id not in _ACTIVE:
            return "当前没有正在生成的歌曲。"
        _CANCELLED.add(job_id)
        process = _RUNNING.get(job_id)
    if process is not None and process.poll() is None:
        process.terminate()
    return "正在取消本次生成…"


def _history_entry(identifier):
    metadata = Path(identifier).resolve(strict=True)
    if metadata.name != "result.json" or not metadata.is_relative_to(OUTPUTS.resolve()):
        raise ValueError("请选择有效的成品历史。")
    result = _status(metadata)
    result["final_audio"] = str(_valid_final(metadata, result))
    result["result_file"] = str(metadata)
    return result


def list_history(limit=60):
    if not OUTPUTS.is_dir():
        return []
    choices = []
    paths = sorted(OUTPUTS.rglob("result.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in paths:
        try:
            result = _history_entry(path)
            title = result.get("source_name") or re.sub(r'-\d{8}-\d{6}-[a-f0-9]{6}$', '', path.parent.name)
            kind = "试听" if result.get("preview") else "整曲"
            mode = result.get("preset", result.get("mode", "natural"))
            created = datetime.fromtimestamp(path.stat().st_mtime).strftime("%m-%d %H:%M")
            singer = (result.get("model_label") or "未记录声线").split(" · ")[0]
            label = f"{created} · {title} · {singer} · {kind} · {PRESET_LABELS.get(mode, mode)}"
            choices.append((label, str(path.resolve())))
            if len(choices) >= limit:
                break
        except (OSError, ValueError, KeyError, wave.Error, EOFError):
            continue
    return choices


def refresh_history(current=None):
    choices = list_history()
    values = [value for _, value in choices]
    return gr.update(choices=choices, value=current if current in values else (values[0] if values else None))


def cover_tab():
    choices, selected = _voice_options()
    with gr.Accordion("创建或导入歌声卡", open=not choices, elem_id="card-welcome"):
        gr.Markdown("第一次使用？有清唱录音就选择训练，已有自己获授权的模型和索引就直接导入。")
        new_card = gr.Button("训练自己的声音")
        with gr.Accordion("导入已有声音", open=False):
            import_name = gr.Textbox(label="新卡片名称")
            import_files = gr.File(label="请同时选择同一版本的 .pth 和 .index，仅使用可信来源的文件",
                                   file_count="multiple", file_types=[".pth", ".index"], type="filepath")
            load_pair = gr.Button("导入并选中这张卡")
    with gr.Column(scale=0, min_width=0, elem_id="cover-box", elem_classes="applio-card"):
        source = gr.File(label="上传原曲（MP3、WAV 等音频文件）", type="filepath",
                         file_types=["audio"], elem_id="cover-file")
        voice = gr.Radio(choices=choices, value=selected, label="选谁来唱", interactive=True,
                         elem_classes="voice-cards", elem_id="cover-voice-cards")
        with gr.Row(elem_classes="card-actions"):
            voice_hint = gr.Markdown(_voice_hint(selected), elem_id="cover-summary")
            voice_refresh = gr.Button("刷新卡片", size="sm", scale=0, min_width=84)
            pin = gr.Button("设为默认", size="sm", scale=0, min_width=84)
        pin.click(_set_default, inputs=voice, outputs=voice, queue=False, api_name=False)
        def import_voice(name, files):
            try:
                key = import_pair(name, files)
                gr.Info("已导入。请上传歌曲试听，满意后可以设为默认。")
                return sync_cards(key), None, ""
            except (ValueError, OSError) as error:
                raise gr.Error(str(error)) from error
        load_pair.click(import_voice, [import_name, import_files], [voice, import_files, import_name], api_name=False)
        # Keep the established API values and recorded presets available for history replay.
        mode = gr.Dropdown(choices=PRESETS, value="smart", label="内部预设", visible=False)
        register = gr.Radio([("智能匹配","smart"),("保留原调","original"),("手动调整","manual")],
                            label="演唱音区", value="smart", interactive=True, elem_id="cover-register",
                            info="智能匹配会先考虑小幅降调，必要时调整八度。想保持歌曲原来的音高，请选保留原调。")
        manual = gr.Dropdown(choices=MANUAL, value="down_3", label="调整幅度", interactive=True, visible=False,
                             info="降 1–4 个半音时伴奏同步变化。升降八度只改变人声。")
        def select_mode(option, step):
            chosen = step if option == "manual" else option
            return gr.update(value=chosen), gr.update(visible=option=="manual")
        gr.on(triggers=[register.input,manual.input], fn=select_mode, inputs=[register,manual],
              outputs=[mode, manual], queue=False, show_progress="hidden", api_name=False)
        gr.Markdown("智能匹配会优先提取重叠高音中的较高声部。合唱时若选错主唱，请试保留原调或手动调整。", elem_id="cover-lead-tip")
        with gr.Row():
            generate = gr.Button("开始翻唱", variant="primary", interactive=False, elem_id="cover-generate", scale=2)
            preview = gr.Button("试听 30 秒", interactive=False, elem_id="cover-preview")
        with gr.Accordion("对比试听与更多设置", open=False):
            gr.Markdown("默认先找高音段，首次需要分析整首歌。两版试听使用同一段伴奏，选好后可以直接生成整首。")
            def other_choices(current):
                options = alternatives(current)
                return gr.update(choices=options, value=options[0][1] if options else None)
            other_init = other_choices(selected)
            with gr.Row():
                other = gr.Dropdown(choices=other_init["choices"], value=other_init["value"], interactive=True,
                                    label="对比声线或历史版本", info="可选同一声线的旧版，或另一张歌声卡。")
                preview_start = gr.Textbox(label="试听起点", value="", lines=1, max_lines=1,
                                           placeholder="自动找高音段", info="留空自动选择，也可填 66 或 1:06。")
            with gr.Row():
                compare_cards = gr.Button("对比两个版本", interactive=False)
                compare = gr.Button("对比原音区和所选预设", interactive=False)
            with gr.Row():
                boost = gr.Checkbox(label="让人声更突出", value=False, info="伴奏盖住歌声时再打开。")
                harmonies = gr.Checkbox(label="保留原曲和声（试验）", value=False,
                                        info="开启后改用另一种分离方式，关闭高声部优先。副歌串音时建议先关掉。")
        status = gr.Markdown("", elem_id="cover-status")
        cancel = gr.Button("取消本次生成", visible=False)
        with gr.Row():
            left_audio = gr.Audio(label="原音高试听", type="filepath", interactive=False, visible=False)
            right_audio = gr.Audio(label="调整版试听", type="filepath", interactive=False, visible=False)
        with gr.Row():
            original_full = gr.Button("用 A 生成整首", visible=False)
            recommended_full = gr.Button("用 B 生成整首", visible=False, variant="primary")
        result_audio = gr.Audio(label="我的翻唱", type="filepath", interactive=False, visible=False)
        download = gr.DownloadButton("下载完整歌曲", visible=False)
    with gr.Accordion("我的作品 · 回听和下载", open=False, elem_id="cover-history"):
        gr.Markdown("选择以前的作品，点击「载入作品和设置」即可回听。想用同样的设置翻唱另一首歌，请先上传新歌。")
        history = gr.Dropdown(choices=list_history(), value=None, label="最近的作品", interactive=True)
        with gr.Row():
            history_load = gr.Button("载入作品和设置")
            history_refresh = gr.Button("刷新列表")
            history_generate = gr.Button("用这版设置翻唱新歌", interactive=False)
    job = gr.State("")
    original_request = gr.State({})
    recommended_request = gr.State({})
    controlled = [generate, preview, compare, original_full, recommended_full, source, voice,
                  mode, boost, harmonies, preview_start, voice_refresh, history, history_load, history_refresh, history_generate, compare_cards, other, pin, load_pair, new_card, register, manual]
    ui_outputs = [status, result_audio, download, cancel, job, left_audio, right_audio,
                  original_request, recommended_request, voice_hint, *controlled]
    queue_options = dict(concurrency_id="training-workflow", concurrency_limit=1)

    def render(event):
        running = event.get("running", False)
        update = {component: gr.update(interactive=not running) for component in controlled}
        update.update({status: event["status"], cancel: gr.update(visible=running), job: event.get("job_id", "") if running else ""})
        if event.get("clear_result") or event.get("clear_comparison"):
            update.update({result_audio: gr.update(value=None, visible=False), download: gr.update(value=None, visible=False)})
        if event.get("clear_comparison"):
            update.update({left_audio: gr.update(value=None, visible=False), right_audio: gr.update(value=None, visible=False), original_request: {}, recommended_request: {},
                           original_full: gr.update(visible=False), recommended_full: gr.update(visible=False)})
        if "left_audio" in event:
            update[left_audio] = gr.update(value=event["left_audio"], label=event["left_label"], visible=True)
            update[original_request] = event["left_request"]
        if "right_audio" in event:
            update[right_audio] = gr.update(value=event["right_audio"], label=event["right_label"], visible=True)
            update[recommended_request] = event["right_request"]
        if event.get("comparison_done"):
            update.update({original_full: gr.update(visible=True, interactive=True), recommended_full: gr.update(visible=True, interactive=True)})
        if event.get("result"):
            result = event["result"]
            label = "试听片段" if result.get("preview") else "完整翻唱"
            update.update({result_audio: gr.update(value=result["final_audio"], label=label, visible=True),
                           download: gr.update(value=result["final_audio"], label="下载" + label, visible=True),
                           history: refresh_history(result.get("result_file"))})
        elif event.get("refresh_history"):
            update[history] = refresh_history()
        return update

    def generate_selected(audio_path, preset, stronger, target, keep_harmonies, start=None):
        if not target:
            raise gr.Error("请先选一张可用的声线卡。")
        for event in _single_events(_request(audio_path, preset, stronger, target, keep_harmonies), False):
            yield render(event)

    def preview_selected(audio_path, preset, stronger, target, keep_harmonies, start=None, smart=True):
        if not target:
            raise gr.Error("请先选一张可用的声线卡。")
        request = _request(audio_path, preset, stronger, target, keep_harmonies, start)
        request["smart_window"] = smart
        for event in _single_events(request, True):
            yield render(event)

    def compare_selected(audio_path, preset, stronger, target, keep_harmonies, start=None, smart=True):
        if not target:
            raise gr.Error("请先选一张可用的声线卡。")
        for event in _comparison_events(audio_path, preset, stronger, target, keep_harmonies, start, smart=smart):
            yield render(event)

    def multi_selected(audio_path, preset, stronger, target, keep_harmonies, start, card_b):
        if not target or not card_b:
            raise gr.Error("请先选择不同的声线或历史版本。")
        for event in _comparison_events(audio_path, preset, stronger, target, keep_harmonies, start, other=card_b, smart=True):
            yield render(event)

    def legacy_v2_generate(audio_path, preset, stronger, target, keep_harmonies):
        for update in generate_selected(audio_path, preset, stronger, target, keep_harmonies):
            yield {key: value for key, value in update.items() if key not in legacy_extras}

    def legacy_v2_preview_run(audio_path, preset, stronger, target, keep_harmonies):
        for update in preview_selected(audio_path, preset, stronger, target, keep_harmonies, smart=False):
            yield {key: value for key, value in update.items() if key not in legacy_extras}

    def legacy_v2_compare_run(audio_path, preset, stronger, target, keep_harmonies):
        for update in compare_selected(audio_path, preset, stronger, target, keep_harmonies, smart=False):
            yield {key: value for key, value in update.items() if key not in legacy_extras}

    def generate_from_version(request):
        for event in _single_events(_saved_request(request), False):
            yield render(event)

    def load_history(identifier):
        try:
            record = _history_entry(identifier)
        except (OSError, ValueError, TypeError, KeyError, wave.Error, EOFError) as error:
            raise gr.Error("历史成品不可用，请刷新历史后重试。") from error
        saved = record.get("preset", record.get("mode", "natural"))
        simple = saved if saved in ("smart","original") else "manual"
        manual_options = MANUAL if saved in dict((v,k) for k,v in MANUAL) or simple != "manual" else [*MANUAL,(PRESET_LABELS.get(saved,saved),saved)]
        updates = {register:gr.update(value=simple), manual:gr.update(choices=manual_options, value=saved if simple=="manual" else "down_3", visible=simple=="manual"),
                   status: _result_message(record), result_audio: gr.update(value=record["final_audio"], visible=True, label="历史作品"),
                   download: gr.update(value=record["final_audio"], label="下载历史成品", visible=True),
                   mode: gr.update(value=record.get("preset", record.get("mode", "natural"))),
                   boost: bool(float(record.get("vocal_boost_db", 0)) > 0),
                   harmonies: bool(record.get("preserve_harmonies", False))}
        try:
            identifier = record.get("model_id") or record.get("model")
            if not identifier:
                raise ValueError("历史记录未保存目标模型。")
            target = get_model(identifier)
            model_choices, model_value = _voice_options(target["id"])
            if model_value != target["id"]:
                updates[status] += "\n\n原版本不在首页，请在「我的声线」查看版本记录。"
                model_value = None
            updates[voice] = gr.update(choices=model_choices, value=model_value)
            updates[voice_hint] = _voice_hint(model_value, updates[mode]["value"], updates[boost], updates[harmonies])
        except (OSError, ValueError):
            updates[status] += "\n\n这版的原声线模型当前不可用；播放和下载不受影响，重新生成前请重新选择声线。"
            updates[voice] = gr.update(value=None)
            updates[voice_hint] = "历史声线模型当前不可用，请重新选择目标声线。"
        return updates

    def regenerate_history(identifier, audio_path):
        try:
            record = _history_entry(identifier)
        except (OSError, ValueError, TypeError, KeyError, wave.Error, EOFError) as error:
            raise gr.Error("请先选择有效的历史成品。") from error
        identifier = record.get("model_id") or record.get("model")
        if not identifier:
            raise gr.Error("这版历史记录没有保存目标模型，请选择声线后生成。")
        request = _request(audio_path, record.get("preset", record.get("mode", "natural")),
                           float(record.get("vocal_boost_db", 0)) > 0, identifier, record.get("preserve_harmonies", False))
        # Reuse this version's engine parameters; a different song still needs
        # its own octave decision. Old records used the legacy fixed defaults.
        request["inference_settings"] = record.get("inference_settings", {
            "f0_method": "rmvpe", "index_rate": 0.6, "volume_envelope": 0.25,
            "protect": 0.33, "seed": 0})
        if record.get("asset_snapshot"):
            expected = record["asset_snapshot"]
            if any(expected.get(key) != request["asset_snapshot"].get(key)
                   for key in ("model_sha256", "index_sha256", "f0_stats_sha256", "manifest_sha256", "release_id")):
                raise gr.Error("历史声线资产已发生变化，请重新选择声线并试听。")
            request["asset_snapshot"] = expected
        if request["source_sha256"] == record.get("source_sha256"):
            request["resolved_pitch_shift"] = int(record["pitch_shift"])
        for event in _single_events(request, False):
            yield render(event)

    def reset_comparison():
        return {left_audio: gr.update(value=None, visible=False), right_audio: gr.update(value=None, visible=False), original_request: {}, recommended_request: {},
                original_full: gr.update(visible=False), recommended_full: gr.update(visible=False)}

    def source_changed(path):
        ready = bool(path)
        return {status: "", result_audio: gr.update(value=None, visible=False),
                download: gr.update(value=None, visible=False),
                **{button: gr.update(interactive=ready) for button in (generate, preview, compare, compare_cards, history_generate)}}

    def refresh_voices(current):
        model_choices, model_value = _voice_options(current)
        return gr.update(choices=model_choices, value=model_value), gr.skip() if model_value == current else _voice_hint(model_value)

    def sync_cards(current):
        choices, selected = singing_cards(current)
        return gr.update(choices=choices, value=selected)

    inputs = [source, mode, boost, voice, harmonies]
    generate.click(generate_selected, inputs=[*inputs, preview_start], outputs=ui_outputs, api_name="one_click_cover_v3", **queue_options)
    preview.click(preview_selected, inputs=[*inputs, preview_start], outputs=ui_outputs, api_name="one_click_cover_preview_v3", **queue_options)
    compare.click(compare_selected, inputs=[*inputs, preview_start], outputs=ui_outputs, api_name="one_click_cover_compare_v3", **queue_options)
    compare_cards.click(multi_selected, [*inputs, preview_start, other], ui_outputs, api_name="compare_singing_cards", **queue_options)
    voice.change(other_choices, voice, other, queue=False, show_progress="hidden", api_name=False)
    # Five-input callers retain their endpoint and previous default 30s window.
    legacy_v2_full = gr.Button(visible=False)
    legacy_v2_preview = gr.Button(visible=False)
    legacy_v2_compare = gr.Button(visible=False)
    legacy_extras = (preview_start, compare_cards, other, pin, load_pair, new_card, register, manual)
    v2_outputs = [component for component in ui_outputs if component not in legacy_extras]
    legacy_v2_full.click(legacy_v2_generate, inputs=inputs, outputs=v2_outputs, api_name="one_click_cover_v2", **queue_options)
    legacy_v2_preview.click(legacy_v2_preview_run, inputs=inputs, outputs=v2_outputs, api_name="one_click_cover_preview_v2", **queue_options)
    legacy_v2_compare.click(legacy_v2_compare_run, inputs=inputs, outputs=v2_outputs, api_name="one_click_cover_compare", **queue_options)
    original_full.click(generate_from_version, inputs=[original_request], outputs=ui_outputs, api_name="cover_original_full", **queue_options)
    recommended_full.click(generate_from_version, inputs=[recommended_request], outputs=ui_outputs, api_name="cover_recommended_full", **queue_options)
    cancel.click(cancel_cover, inputs=[job], outputs=[status], queue=False, api_name="cancel_cover")
    history_load.click(load_history, inputs=[history], outputs=ui_outputs, queue=False, api_name="load_cover_history")
    history_refresh.click(refresh_history, inputs=[history], outputs=[history], queue=False, api_name="refresh_cover_history")
    history_generate.click(regenerate_history, inputs=[history, source], outputs=ui_outputs, api_name="regenerate_cover_history", **queue_options)
    voice_refresh.click(refresh_voices, inputs=[voice], outputs=[voice, voice_hint], queue=False, api_name="refresh_cover_voices")
    source.change(source_changed, inputs=[source], outputs=[status, result_audio, download, generate, preview, compare, compare_cards, history_generate],
                  queue=False, show_progress="hidden", api_name=False)
    gr.on(triggers=[item.change for item in (voice, mode, boost, harmonies)],
          fn=_voice_hint, inputs=[voice, mode, boost, harmonies], outputs=[voice_hint],
          queue=False, show_progress="hidden", api_name=False)
    for component in (source, mode, boost, voice, harmonies, preview_start, other):
        component.change(reset_comparison, outputs=[left_audio, right_audio, original_request, recommended_request, original_full, recommended_full], queue=False, api_name=False)
    # Preserve original endpoint names, input order, and seven-output contract.
    legacy_full = gr.Button(visible=False)
    legacy_preview = gr.Button(visible=False)
    legacy_outputs = [status, result_audio, download, generate, preview, cancel, job]
    legacy_full.click(run_full, inputs=[source, mode, boost], outputs=legacy_outputs, api_name="one_click_cover", **queue_options)
    legacy_preview.click(run_preview, inputs=[source, mode, boost], outputs=legacy_outputs, api_name="one_click_cover_preview", **queue_options)
    return sync_cards, voice, new_card, other_choices, other
