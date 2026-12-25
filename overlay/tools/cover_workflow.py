"""Offline song -> separated vocals -> personal voice -> complete cover worker.

Importing this module only uses the standard library. The Applio UI starts this
worker with its bundled Python and follows status.json rather than console logs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback
import uuid

try:
    from .voice_catalog import default_model, get_model
    from .voice_identity import singing_release, snapshot_for_model, verify_runtime_dependencies
    from .workflow_runtime import gpu_job, GpuBusyError
except ImportError:  # CLI execution puts tools/ on sys.path.
    from voice_catalog import default_model, get_model
    from voice_identity import singing_release, snapshot_for_model, verify_runtime_dependencies
    from workflow_runtime import gpu_job, GpuBusyError

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "Applio"
OUTPUTS = ROOT / "outputs"
CACHE = ROOT / "cache" / "covers"
MODEL = APP / "logs" / "example" / "example.pth"
INDEX = APP / "logs" / "example" / "example.index"
UVR_DIR = APP / "rvc" / "models" / "uvr"
UVR_NAME = "UVR-MDX-NET-Inst_HQ_3.onnx"
KARAOKE_NAME = "UVR_MDXNET_KARA_2.onnx"
KEY_SHIFTS = {f"down_{n}": -n for n in range(1,5)}
MODES = ("smart", *KEY_SHIFTS, "natural", "linked", "original", "lower", "higher", "female_to_male", "male_to_female")
PRESET_LABELS = {
    "smart": "智能匹配", **{k:f"同步降 {-v} 个半音" for k,v in KEY_SHIFTS.items()},
    "linked": "人声和伴奏一起降调",
    "natural": "自动适配目标声线", "original": "保持原曲音区",
    "lower": "低八度", "higher": "高八度",
    "female_to_male": "女原唱 → 较低音区", "male_to_female": "男原唱 → 较高音区",
}


class WorkflowError(RuntimeError):
    """An actionable message which is safe to show in the local UI."""


def prepare_environment() -> None:
    os.chdir(APP)
    for directory in (str(APP), str(ROOT / "tools")):
        if directory not in sys.path:
            sys.path.insert(0, directory)
    os.environ["APPLIO_CONFIG_FILE"] = str(APP / "assets" / "config.json")
    os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")
    os.environ["TORCH_HOME"] = str(ROOT / "cache" / "torch")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ["PATH"] = os.pathsep.join(
        (str(APP), str(APP / "env" / "Scripts"), os.environ.get("PATH", ""))
    )


def default_model_status() -> dict:
    """A quick readiness check for UI construction, without importing torch."""
    try:
        voice = default_model()
        ready, message = True, "我的声线已就绪"
    except (OSError, ValueError) as error:
        voice = {"model": str(MODEL), "index": str(INDEX)}
        ready, message = False, str(error)
    return {
        "ready": ready, "model": voice["model"], "index": voice["index"],
        "model_path": voice["model"], "index_path": voice["index"], "message": message,
    }


def _atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    # A Windows UI poll can briefly hold the previous JSON file open.
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05)


def _status(job: Path, phase: str, progress: float, message: str) -> None:
    data = {"phase": phase, "progress": progress, "message": message, "updated_at": time.time()}
    _atomic_json(job / "status.json", data)
    print(json.dumps(data, ensure_ascii=False), flush=True)


def _check_job(directory: str | Path) -> Path:
    job = Path(directory).expanduser().resolve(strict=True)
    outputs = OUTPUTS.resolve()
    if (not outputs.is_relative_to(ROOT.resolve()) or not job.is_dir()
            or job == outputs or not job.is_relative_to(outputs)):
        raise WorkflowError("请使用 outputs 下新建的任务文件夹保存成品。")
    if (job / "result.json").exists() or (job / "generated").exists():
        raise WorkflowError("这个任务已经运行过，请新建一个任务后重试。")
    return job


def _local_assets(separation_model: str = UVR_NAME) -> None:
    if separation_model not in (UVR_NAME, KARAOKE_NAME):
        raise WorkflowError("分离模型设置无效，请恢复默认设置后重试。")
    if separation_model == KARAOKE_NAME and not (UVR_DIR / separation_model).is_file():
        raise WorkflowError("尚未准备好保留原曲和声所需的本地 Karaoke 模型，请先安装模型，或关闭保留和声后重试。")
    paths = [
        APP / "ffmpeg.exe", APP / "ffprobe.exe", UVR_DIR / separation_model,
        APP / "rvc" / "models" / "predictors" / "rmvpe.pt",
        APP / "rvc" / "models" / "embedders" / "contentvec" / "pytorch_model.bin",
        APP / "rvc" / "models" / "embedders" / "contentvec" / "config.json",
    ]
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise WorkflowError("本地处理资源不完整，请先修复资源：" + path.name)
    for name in ("download_checks.json", "vr_model_data.json", "mdx_model_data.json"):
        try:
            json.loads((UVR_DIR / name).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            raise WorkflowError("本地分离参数不完整，请先修复：" + name) from error
    if separation_model == KARAOKE_NAME:
        # Match UVR's model hash against the already cached official metadata.
        # No network fallback is permitted while processing a user's song.
        with (UVR_DIR / separation_model).open("rb") as stream:
            stream.seek(max(0, (UVR_DIR / separation_model).stat().st_size - 10000 * 1024))
            model_hash = hashlib.md5(stream.read()).hexdigest()
        metadata = json.loads((UVR_DIR / "mdx_model_data.json").read_text(encoding="utf-8-sig"))
        if not metadata.get(model_hash, {}).get("is_karaoke"):
            raise WorkflowError("保留和声模型未通过本地参数校验，请修复 Karaoke 模型后重试。")


def _validate_voice(voice: dict) -> dict:
    """Deep-check local inference weights/index inside the isolated worker."""
    import torch
    import faiss

    try:
        payload = torch.load(voice["model"], map_location="cpu", weights_only=True)
        weights = payload.get("weight") if isinstance(payload, dict) else None
        config = payload.get("config") if isinstance(payload, dict) else None
        version = payload.get("version", "v1") if isinstance(payload, dict) else None
        if (not isinstance(weights, dict) or len(weights) < 10
                or not isinstance(config, (list, tuple)) or len(config) < 10
                or version not in ("v1", "v2")
                or not all(torch.is_tensor(item) for item in weights.values())
                or not all(bool(torch.isfinite(item).all()) for item in weights.values())):
            raise ValueError("Invalid inference state")
        sample_rate = int(config[-1])
        if sample_rate not in (32000, 40000, 48000):
            raise ValueError("Unsupported sample rate")
    except Exception as error:
        raise WorkflowError("目标声线模型无法读取或权重不完整，请刷新后选择有效的推理模型。") from error
    finally:
        if "payload" in locals():
            del payload
        if "weights" in locals():
            del weights
        gc.collect()
    try:
        search = faiss.read_index(voice["index"])
        dimension = 768 if version == "v2" else 256
        if not search.is_trained or search.ntotal <= 0 or search.d != dimension:
            raise ValueError("Incompatible model/index")
        count = int(search.ntotal)
    except Exception as error:
        raise WorkflowError("目标声线的索引损坏或与模型版本不匹配，请重新生成对应索引。") from error
    finally:
        if "search" in locals():
            del search
        gc.collect()
    return {**voice, "version": version, "sample_rate": sample_rate,
            "index_dimension": dimension, "index_vectors": count}


def _command(arguments: list[str]) -> subprocess.CompletedProcess:
    completed = subprocess.run(
        arguments, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode:
        print(completed.stderr, file=sys.stderr, flush=True)
        raise WorkflowError("无法读取这段音频，请检查文件是否完整，或换用 WAV、MP3、FLAC。")
    return completed


def _probe_duration(source: Path) -> float:
    result = _command([
        str(APP / "ffprobe.exe"), "-v", "error", "-show_entries", "format=duration",
        "-of", "json", str(source),
    ])
    try:
        duration = float(json.loads(result.stdout)["format"]["duration"])
    except (KeyError, ValueError, TypeError) as error:
        raise WorkflowError("无法确定歌曲时长，请换用完整的音频文件。") from error
    if not math.isfinite(duration) or duration <= 0:
        raise WorkflowError("这段音频没有可处理的内容。")
    return duration


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sync_file(path: Path) -> None:
    with path.open("r+b") as stream:
        stream.flush()
        os.fsync(stream.fileno())


def _wave_info(path: Path) -> dict:
    import soundfile as sf
    info = sf.info(path)
    if info.frames <= 0 or info.samplerate <= 0 or info.channels not in (1, 2):
        raise WorkflowError("处理得到的音轨不完整，请重新生成。")
    return {"duration_seconds": info.duration, "sample_rate": info.samplerate, "channels": info.channels}


def _get_stems(source: Path, source_hash: str, start: float, length: float,
               preview: bool, job: Path, separation_model: str = UVR_NAME) -> tuple[dict, bool, Path]:
    import torch
    from audio_separator.separator import Separator

    model_stat = (UVR_DIR / separation_model).stat()
    key_data = f"v2:{separation_model}:{source_hash}:{preview}:{start:.6f}:{length:.6f}:{model_stat.st_size}:{model_stat.st_mtime_ns}"
    key = hashlib.sha256(key_data.encode("utf-8")).hexdigest()[:32]
    entry = (CACHE / key).resolve()
    if not entry.is_relative_to(ROOT.resolve()):
        raise WorkflowError("缓存目录无效，请修复本地缓存路径。")
    entry.mkdir(parents=True, exist_ok=True)
    manifest = entry / "manifest.json"
    try:
        cached = json.loads(manifest.read_text(encoding="utf-8"))
        for name in ("source", "vocals", "instrumental"):
            path = Path(cached[name]).resolve(strict=True)
            if not path.is_relative_to(entry.resolve()):
                raise ValueError("Invalid cache path")
            _wave_info(path)
        if cached.get("key") != key or cached.get("separation_model") != separation_model:
            raise ValueError("Invalid cache key")
        _status(job, "separating", 0.46, "已找到这首歌的分离结果，正在复用…")
        return cached, True, entry
    except (OSError, ValueError, KeyError, RuntimeError):
        pass

    _status(job, "separating", 0.16, "正在分离主唱，尽量把原曲和声留在伴奏中…"
            if separation_model == KARAOKE_NAME else "正在分离人声与伴奏…")
    build = entry / ("build-" + uuid.uuid4().hex[:12])
    build.mkdir()
    decoded = build / "source.wav"
    command = [str(APP / "ffmpeg.exe"), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(source)]
    if preview:
        command += ["-ss", f"{start:.6f}", "-t", f"{length:.6f}"]
    command += ["-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(decoded)]
    _command(command)
    _wave_info(decoded)

    class OfflineSeparator(Separator):
        def download_file_if_not_exists(self, url, output_path, verify_checksum=False):
            path = Path(output_path)
            if not path.is_file() or path.stat().st_size == 0:
                raise WorkflowError("缺少本地分离资源：" + path.name)
            if verify_checksum and not self.verify_model_file_checksum(output_path):
                raise WorkflowError("本地分离模型校验失败，请修复模型后重试。")

    separator = OfflineSeparator(
        log_level=30, model_file_dir=str(UVR_DIR), output_dir=str(build), output_format="WAV",
    )
    try:
        separator.load_model(model_filename=separation_model)
        separator.separate(str(decoded), custom_output_names={"Vocals": "vocals", "Instrumental": "instrumental"})
    finally:
        del separator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cached = {"key": key, "input_sha256": source_hash, "source": str(decoded),
              "separation_model": separation_model,
              "vocals": str(build / "vocals.wav"), "instrumental": str(build / "instrumental.wav")}
    for name in ("source", "vocals", "instrumental"):
        _wave_info(Path(cached[name]))
        _sync_file(Path(cached[name]))
    _atomic_json(manifest, cached)
    return cached, False, entry


def _choose_shift(mode: str, source: float, target: float) -> int:
    """Match measured registers; sex labels are directional hints, not timbres."""
    choices = {"natural": (0, -12, 12), "female_to_male": (0, -12),
               "male_to_female": (0, 12)}[mode]
    return min(choices, key=lambda step: abs(12 * math.log2(source / target) + step))


def _song_register(vocals: Path, entry: Path) -> dict:
    import numpy as np
    if __package__:
        from .cover_analysis import pitch_summary
    else:
        from cover_analysis import pitch_summary
    pitch_file = entry / "pitch.json"
    try:
        saved = json.loads(pitch_file.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            if saved.get("version") == 2:
                keys = ("p5_hz", "median_hz", "p95_hz", "sustained_hz", "peak_seconds", "voiced_seconds")
                if all(math.isfinite(saved[k]) and saved[k] >= 0 for k in keys) and saved["p5_hz"] > 0:
                    return saved
                if saved == {"version": 2, "silent": True}:
                    return {}
            elif not vocals.exists() and float(saved["median_hz"]) > 0:
                return saved
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if vocals.is_file():
        import soundfile as sf
        from scipy.signal import resample_poly
        import torch
        from rvc.lib.predictors.RMVPE import RMVPE0Predictor

        audio, sr = sf.read(vocals, dtype="float32", always_2d=True)
        factor = math.gcd(sr, 16000)
        mono = resample_poly(audio.mean(axis=1), 16000 // factor, sr // factor)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        predictor = RMVPE0Predictor(str(APP / "rvc" / "models" / "predictors" / "rmvpe.pt"), device=device)
        try:
            parts = []
            for offset in range(0, len(mono), 16000 * 45):
                begin = max(0, offset - 16000)
                end = min(len(mono), offset + 16000 * 45)
                segment = predictor.infer_from_audio(mono[begin:end+16000])
                parts.append(np.ravel(segment)[(offset-begin)//160:(end-begin)//160])
            f0 = np.concatenate(parts) if parts else []
        finally:
            del predictor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        summary = pitch_summary(f0)
        _atomic_json(pitch_file, summary or {"version": 2, "silent": True})
        return summary
    return {}


def _pitch_shift(vocals: Path, entry: Path, mode: str,
                 model: Path = MODEL, f0_stats: dict | None = None) -> tuple[int, float | None, float | None, list[str]]:
    if mode in KEY_SHIFTS:
        return KEY_SHIFTS[mode], None, None, []
    if mode in ("original", "lower", "higher"):
        return {"original": 0, "lower": -12, "higher": 12}[mode], None, None, []
    import numpy as np

    # Released voices use frozen statistics. Training folders may be overwritten
    # by a new dataset and must never influence an already selected release.
    if f0_stats is not None:
        try:
            target = float(f0_stats["median_hz"])
            low, high = float(f0_stats["p5_hz"]), float(f0_stats["p95_hz"])
            reference_seconds = float(f0_stats["reference_seconds"])
            if not all(math.isfinite(v) for v in (target, low, high, reference_seconds)) or not 0 < low <= target <= high or reference_seconds < 0:
                raise ValueError("Invalid released F0 statistics")
        except (ValueError, KeyError, TypeError) as error:
            raise WorkflowError("声线发布版的音区统计无效，请恢复发布资产后重试。") from error
    else:
        samples = []
        for path in (model.parent / "f0_voiced").glob("*.npy"):
            try:
                data = np.load(path, allow_pickle=False)
                samples.append(data[np.isfinite(data) & (data > 0)])
            except (OSError, ValueError, TypeError, EOFError):
                continue
        valid = np.concatenate(samples) if samples else np.array([])
        target = float(np.median(valid)) if valid.size else None
        low, high = np.percentile(valid, (5, 95)) if valid.size else (0.0, 0.0)
        # A few low notes cannot describe a singer's range. Pitch extraction
        # uses 100 frames/second; use voiced frames conservatively.
        reference_seconds = valid.size / 100.0
        try:
            metadata = json.loads((model.parent / "model_info.json").read_text(encoding="utf-8-sig"))
            duration = metadata["total_seconds"]
            if (isinstance(duration, bool) or not isinstance(duration, (int, float))
                    or not math.isfinite(duration) or duration < 0):
                raise ValueError("Invalid training duration")
            reference_seconds = min(reference_seconds, float(duration))
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if target is None:
        fallback = {"smart": 0, "linked": 0, "natural": 0, "female_to_male": -12, "male_to_female": 12}[mode]
        detail = {0: "已保持原曲音区", -12: "暂按低八度处理", 12: "暂按高八度处理"}[fallback]
        return fallback, None, None, ["所选声线没有可用的训练音区参考，" + detail + "；可先试听，或手动选择演唱音区。"]
    if reference_seconds < 60:
        return 0, None, target, [
            f"所选声线的训练参考过短（可用音区参考约 {reference_seconds:.1f} 秒），不足以可靠判断演唱音区；"
            "已保留原曲音区，请补充覆盖不同音区的清唱素材后重新训练，或手动选择音区。"
        ]
    song = _song_register(vocals, entry)
    if not song:
        return 0, None, target, ["未检测到稳定的主唱音高，已保留原曲音区。"]
    source = float(song["median_hz"])
    if song.get("version") == 2:
        if __package__:
            from .cover_analysis import select_register
        else:
            from cover_analysis import select_register
        shift, alerts = select_register(song, mode, low, target, high)
        return shift, source, target, alerts
    if mode in ("smart","linked"):
        return 0, source, target, ["旧版音高记录不足，已保留原调。"]
    # Only whole octaves: the original accompaniment stays in the same key.
    shift = _choose_shift(mode, source, target)
    if mode == "natural":
        # Preserve a source register already represented by training data;
        # a low training median alone should not force a whole-octave shift.
        semitone = 2 ** (1 / 12)
        if low / semitone <= source <= high * semitone:
            shift = 0
    return shift, source, target, []


def _inference_settings(voice: dict, overrides: dict | None = None) -> tuple[dict, dict | None]:
    release = singing_release(voice["model"], verify=True)
    if release:
        verify_runtime_dependencies(release)
    settings = {"f0_method": "rmvpe", "index_rate": 0.6, "volume_envelope": 0.25,
                "protect": 0.33, "seed": 0}
    if release:
        settings.update(release["settings"])
    if overrides is not None:
        if not isinstance(overrides, dict) or set(overrides) - set(settings):
            raise WorkflowError("保存的演唱参数无法识别，请重新生成试听。")
        settings.update(overrides)
    if settings["f0_method"] not in ("rmvpe", "crepe"):
        raise WorkflowError("只支持本地 RMVPE 或 CREPE 音高分析。")
    for key, upper in (("index_rate", 1), ("volume_envelope", 1), ("protect", 0.5)):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= upper:
            raise WorkflowError("演唱参数无效：" + key)
    if isinstance(settings["seed"], bool) or not isinstance(settings["seed"], int) or not 0 <= settings["seed"] < 2 ** 32:
        raise WorkflowError("生成种子无效。")
    return settings, release


def _check_asset_snapshot(current: dict, expected: dict | None) -> None:
    if expected is None:
        return
    keys = ("model_sha256", "index_sha256", "f0_stats_sha256", "manifest_sha256", "release_id")
    if not isinstance(expected, dict) or any(current.get(key) != expected.get(key) for key in keys):
        raise WorkflowError("声线或索引在试听后发生变化，请重新生成试听后再继续。")


def _transpose_backing(path: Path, generated: Path, step: int) -> Path:
    """Retune both channels together, compensate tempo and keep the exact frame count."""
    import soundfile as sf
    before = sf.info(path)
    rate = before.samplerate
    tuned = round(rate * 2 ** (step / 12))
    output = generated / "backing-transposed.wav"
    filters = (f"asetrate={tuned},aresample={rate},atempo={rate/tuned:.10f},"
               f"apad,atrim=end_sample={before.frames}")
    _command([str(APP / "ffmpeg.exe"), "-nostdin", "-v", "error", "-i", str(path),
              "-af", filters, "-c:a", "pcm_f32le", str(output)])
    after = sf.info(output)
    if (after.frames, after.channels, after.samplerate) != (before.frames, before.channels, rate):
        raise WorkflowError("伴奏降调后时长不一致，已停止合成，请改用自动匹配。")
    return output


def _preview_window(duration: float, preview: bool, requested: float | None) -> tuple[float, float]:
    if requested is not None and (isinstance(requested, bool) or not isinstance(requested, (int, float)) or not math.isfinite(requested) or requested < 0):
        raise WorkflowError("试听起点应为不小于零的秒数。")
    if not preview:
        return 0.0, duration
    start = (min(30.0, max(0.0, duration - 30.0)) if requested is None
             else min(float(requested), max(0.0, duration - 1.0)))
    return start, min(30.0, duration - start)


def run_workflow(input_path: str, output_dir: str, mode: str = "natural",
                 preview: bool = False, vocal_boost_db: float = 0.0,
                 model: str | None = None, index: str | None = None,
                 preserve_harmonies: bool = False, *, inference_settings: dict | None = None,
                 preview_start: float | None = None, resolved_pitch_shift: int | None = None,
                 expected_assets: dict | None = None, smart_window: bool = False) -> dict:
    job = _check_job(output_dir)
    try:
        with gpu_job("翻唱", job):
            return _run_workflow_unlocked(input_path, output_dir, mode, preview, vocal_boost_db,
                                          model, index, preserve_harmonies, inference_settings=inference_settings,
                                          preview_start=preview_start, resolved_pitch_shift=resolved_pitch_shift,
                                          expected_assets=expected_assets, smart_window=smart_window)
    except GpuBusyError as error:
        raise WorkflowError(str(error)) from error


def _run_workflow_unlocked(input_path: str, output_dir: str, mode: str = "natural",
                 preview: bool = False, vocal_boost_db: float = 0.0,
                 model: str | None = None, index: str | None = None,
                 preserve_harmonies: bool = False, *, inference_settings: dict | None = None,
                 preview_start: float | None = None, resolved_pitch_shift: int | None = None,
                 expected_assets: dict | None = None, smart_window: bool = False) -> dict:
    job = _check_job(output_dir)
    prepare_environment()
    _status(job, "preparing", 0.02, "正在读取歌曲…")
    if mode not in MODES or not math.isfinite(vocal_boost_db) or not -12 <= vocal_boost_db <= 12:
        raise WorkflowError("音区或人声音量设置无效，请使用默认设置重试。")
    try:
        voice = get_model(model, index)
    except (OSError, ValueError) as error:
        raise WorkflowError(str(error)) from error
    try:
        settings, release = _inference_settings(voice, inference_settings)
        asset_snapshot = snapshot_for_model(voice["model"], voice["index"])
    except (OSError, ValueError) as error:
        raise WorkflowError(str(error)) from error
    _check_asset_snapshot(asset_snapshot, expected_assets)
    allowed_shifts = {"smart": (-12,-4,-3,-2,-1,0,12), "linked": (0,-1,-2,-3,-4),
                      **{k:(v,) for k,v in KEY_SHIFTS.items()}}
    if resolved_pitch_shift is not None and (type(resolved_pitch_shift) is not int or resolved_pitch_shift not in allowed_shifts.get(mode,(-12,0,12))):
        raise WorkflowError("保存的试听音区无效，请重新生成试听。")
    separation_model = KARAOKE_NAME if preserve_harmonies else UVR_NAME
    _local_assets(separation_model)
    _status(job, "preparing", 0.04, "正在检查目标声线与对应索引…")
    voice = _validate_voice(voice)
    source = Path(input_path).expanduser().resolve()
    if not source.is_file():
        raise WorkflowError("上传的原曲已失效，请重新上传歌曲。")
    source_stat = source.stat()
    source_hash = _sha256(source)
    original_name = source.name
    archive_dir = job / "input"
    archive_dir.mkdir()
    archived_source = archive_dir / original_name
    shutil.copy2(source, archived_source)
    if (source.stat().st_size, source.stat().st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns) or _sha256(archived_source) != source_hash:
        raise WorkflowError("歌曲在归档时发生变化，请重新上传。")
    source = archived_source
    source_stat = source.stat()
    duration = _probe_duration(source)
    start, length = _preview_window(duration, preview, preview_start)
    generated = job / "generated"
    generated.mkdir()
    _status(job, "preparing", 0.09, "歌曲读取完成，正在准备处理…")
    whole = preview and smart_window
    if whole:
        _status(job, "preparing", 0.1, "首次试听会分析整首歌，后续换卡可复用分轨。")
    cached, cache_hit, entry = _get_stems(source, source_hash, 0.0 if whole else start,
                                         duration if whole else length, preview and not whole, job, separation_model)
    if (source.stat().st_size, source.stat().st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
        raise WorkflowError("歌曲文件在处理期间发生变化，请完成上传后重新生成。")
    _status(job, "analysing", 0.49, "正在匹配所选声线的演唱音区…")
    vocals = Path(cached["vocals"])
    instrumental = Path(cached["instrumental"])
    if resolved_pitch_shift is None:
        shift, source_pitch, target_pitch, warnings = _pitch_shift(
            vocals, entry, mode, Path(voice["model"]), release["f0_stats"] if release else asset_snapshot.get("f0_stats"))
    else:
        shift, source_pitch, target_pitch, warnings = resolved_pitch_shift, None, None, []
    register = {}
    if whole or (source_pitch and resolved_pitch_shift is None):
        register = _song_register(vocals, entry)
    if whole:
        import soundfile as sf
        if preview_start is None and register:
            start = min(max(0., duration - 30.), max(0., register["peak_seconds"] - 8))
            length = min(30., duration - start)
        elif preview_start is None:
            warnings.append("未找到稳定高音段，已改用常规试听片段。")
        def crop(path, filename):
            rate = sf.info(path).samplerate
            frames, _ = sf.read(path, start=round(start * rate), frames=round(length * rate), dtype="float32")
            if not len(frames):
                raise WorkflowError("试听起点超过音轨时长，请选择更早的位置。")
            output = generated / filename
            sf.write(output, frames, rate, subtype="FLOAT")
            return output
        vocals = crop(vocals, "lead.wav")
        instrumental = crop(instrumental, "backing.wav")
    focused_seconds = 0.
    if mode == "smart" and not preserve_harmonies:
        if __package__:
            from .lead_focus import focus_lead
        else:
            from lead_focus import focus_lead
        _status(job, "analysing", 0.53, "正在检查副歌重叠人声，减少和声干扰…")
        vocals, focused_seconds = focus_lead(vocals, generated/"focused.wav")
        if focused_seconds:
            warnings.append(f"已在约 {focused_seconds:.1f} 秒的重叠人声中优先提取高声部。若主唱在低声部，可改用原调或手动调整。")
    if mode == "smart" and preserve_harmonies:
        warnings.append("保留和声使用单独的分离模型。若副歌出现串音，请关闭保留和声后再试听。")
    backing_shift = shift if -4 <= shift <= -1 else 0
    if backing_shift:
        instrumental = _transpose_backing(instrumental, generated, shift)
        warnings.append("伴奏已同步降调，请试听鼓点和和声是否自然。")
    if preserve_harmonies:
        warnings.append("已启用保留原曲和声：只替换分离出的主唱；部分歌曲仍可能有原唱残留或和声损失，请先试听。")
    _status(job, "converting", 0.63, "正在用你的声线演唱…")
    import numpy as np
    import soundfile as sf
    from rvc.infer.infer import VoiceConverter
    from mix_audio import mix
    import torch

    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings["seed"])

    converted = generated / "converted-vocals.wav"
    pending_vocal = generated / "converted-vocals.partial.wav"
    converter = VoiceConverter()
    conversion_contract = {
        "hop_length": 128, "f0_autotune": False, "f0_autotune_strength": 1,
        "embedder_model": "contentvec", "embedder_model_custom": None,
        "export_format": "WAV", "resample_sr": 0, "sid": 0,
        "proposed_pitch": False, "proposed_pitch_threshold": 155.0,
        "inference_engine": "torch", "onnx_precision": "auto",
    }
    converter.convert_audio(
        audio_input_path=str(vocals), audio_output_path=str(pending_vocal),
        model_path=voice["model"], index_path=voice["index"], pitch=shift,
        f0_method=settings["f0_method"], index_rate=settings["index_rate"],
        volume_envelope=settings["volume_envelope"], protect=settings["protect"],
        **conversion_contract,
    )
    reference, _ = sf.read(vocals, dtype="float32", always_2d=True)
    output, _ = sf.read(pending_vocal, dtype="float32", always_2d=True)
    if not reference.size or not output.size or not np.isfinite(output).all():
        raise WorkflowError("人声转换未产生完整音频，请重试。")
    _sync_file(pending_vocal)
    pending_vocal.replace(converted)
    original_rms = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
    output_rms = float(np.sqrt(np.mean(output.astype(np.float64) ** 2)))
    if original_rms > 1e-5 and output_rms < 1e-8:
        raise WorkflowError("转换后的人声没有声音，请检查个人声线模型。")
    gain = float(np.clip(original_rms / max(output_rms, 1e-9), 0.25, 4.0))
    _status(job, "mixing", 0.91, "正在合回原伴奏并平衡音量…")
    pending_final = generated / "cover.partial.wav"
    final_audio = generated / "cover.wav"
    mix_report = mix(converted, instrumental, pending_final,
                     vocal_db=20 * math.log10(gain) + vocal_boost_db)
    audio_info = _wave_info(pending_final)
    _sync_file(pending_final)
    pending_final.replace(final_audio)
    mix_report["output"] = str(final_audio)
    result = {
        "final_audio": str(final_audio), "vocals": str(vocals),
        "instrumental": str(instrumental), "converted_vocals": str(converted),
        "model": voice["model"], "index": voice["index"], "mode": mode,
        "preset": mode, "preset_label": PRESET_LABELS[mode],
        "model_id": voice["id"], "model_label": voice["label"], "target_voice": voice,
        "input_audio": str(source), "input_audio_relative": str(source.relative_to(job)),
        "source_name": original_name, "source_sha256": source_hash,
        "voice_id": asset_snapshot.get("voice_id"), "release_id": asset_snapshot.get("release_id"),
        "asset_snapshot": asset_snapshot, "inference_settings": settings,
        "conversion_contract": conversion_contract,
        "engine_code_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in (
            APP / "rvc" / "infer" / "infer.py", APP / "rvc" / "infer" / "pipeline.py",
            ROOT / "tools" / "mix_audio.py", ROOT / "tools" / "cover_analysis.py", ROOT / "tools" / "lead_focus.py", Path(__file__))},
        "pitch_resolution": "reused_audition" if resolved_pitch_shift is not None else "analysed",
        "preserve_harmonies": bool(preserve_harmonies), "separation_model": separation_model,
        "song_register": register, "automatic_excerpt": bool(whole and preview_start is None and register),
        "backing_shift": backing_shift, "lead_focus_seconds": focused_seconds,
        "pitch_shift": shift, "source_pitch_hz": source_pitch, "target_pitch_hz": target_pitch,
        "preview": bool(preview), "excerpt_start_seconds": start,
        "original_duration_seconds": duration, **audio_info,
        "vocal_boost_db": vocal_boost_db, "cache_hit": cache_hit,
        "warnings": warnings, "mix": mix_report,
    }
    _atomic_json(job / "result.json", result)
    _status(job, "done", 1.0, "试听片段已生成，可以播放或下载。" if preview else "完整歌曲已生成，可以播放或下载。")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="本地一键翻唱：上传歌曲，自动分离、换声并合回伴奏。")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=MODES, default="natural")
    parser.add_argument("--model", help="目标声线目录 id，或 Applio/logs 内的推理模型完整路径")
    parser.add_argument("--index", help="对应索引完整路径；不填时自动匹配")
    parser.add_argument("--preserve-harmonies", action="store_true",
                        help="用本地 Karaoke 模型只替换主唱，尽量保留原曲和声")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--preview-start", type=float, help="试听开始秒数，可指定副歌或高音处")
    parser.add_argument("--request-json", help="任务目录内的已保存UI请求，固定资产和推理参数")
    parser.add_argument("--vocal-boost-db", type=float, default=0.0)
    args = parser.parse_args()
    try:
        request = {}
        if args.request_json:
            request_path = Path(args.request_json).resolve(strict=True)
            if request_path.parent != Path(args.output_dir).resolve(strict=True) or request_path.name != "ui-request.json":
                raise WorkflowError("保存的任务参数路径无效。")
            request = json.loads(request_path.read_text(encoding="utf-8"))
        run_workflow(args.input, args.output_dir, args.mode, args.preview,
                     args.vocal_boost_db, args.model, args.index, args.preserve_harmonies,
                     inference_settings=request.get("inference_settings"),
                     preview_start=request.get("preview_start", args.preview_start),
                     resolved_pitch_shift=request.get("resolved_pitch_shift"),
                     expected_assets=request.get("asset_snapshot"), smart_window=request.get("smart_window") is True)
        return 0
    except Exception as error:
        traceback.print_exc()
        message = str(error) if isinstance(error, WorkflowError) else "本次生成未完成，请重试；详细原因已记录在任务日志中。"
        try:
            job = Path(args.output_dir).resolve(strict=True)
            if (job != OUTPUTS.resolve() and job.is_relative_to(OUTPUTS.resolve())
                    and job.is_dir() and not (job / "result.json").exists()):
                _status(job, "error", 0.0, message)
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
