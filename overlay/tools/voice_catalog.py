"""Lightweight local RVC model discovery; importing this file needs no ML packages.

Normal selectors offer the fixed 本地 release. Training experiments remain
available to explicit historical requests and diagnostic discovery only.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import struct
import zipfile

try:
    from .voice_identity import RELEASES, active_profile, singing_release, first_run
except ImportError:
    from voice_identity import RELEASES, active_profile, singing_release, first_run

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "Applio" / "logs"
# Compatibility constant for older callers; default_model() resolves the active
# pointer afresh and should be used by new code.
DEFAULT_MODEL = None if first_run() else Path(active_profile()["singing"]["model"])
_KNOWN_BAD = set()
_EPOCH = re.compile(r"_(\d+)e(?:_\d+s)?$", re.IGNORECASE)
PERSONAL_VOICE_LABEL = "本地（我的声音）"


def _inside_logs(path: str | Path, suffix: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = LOGS / candidate
    try:
        candidate = candidate.resolve(strict=True)
    except OSError as error:
        raise ValueError("声线文件不存在，请刷新声线列表后重试。") from error
    if not candidate.is_file() or candidate.suffix.lower() != suffix:
        raise ValueError("请使用已发布声线或 Applio/logs 内的实验模型和对应索引。")
    if not candidate.is_relative_to(LOGS.resolve()):
        if not candidate.is_relative_to(RELEASES.resolve()):
            raise ValueError("声线文件不在已发布资产或本地实验目录内。")
        relative = candidate.relative_to(RELEASES.resolve())
        if len(relative.parts) < 2:
            raise ValueError("声线发布目录无效。")
        # Only a manifest-bound model or index may pass this allowlist.
        model_path = candidate if suffix == ".pth" else None
        if model_path is None:
            import json
            release_root = RELEASES / relative.parts[0]
            try:
                data = json.loads((release_root / "release.json").read_text(encoding="utf-8-sig"))
                model_path = release_root / data["singing"]["model"]
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError("声线发布清单无法读取。") from error
        release = singing_release(model_path, verify=False)
        expected = release and release["model" if suffix == ".pth" else "index"]
        if str(candidate) != expected:
            raise ValueError("声线文件没有绑定到发布清单。")
    return candidate


def _model_stat(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=128)
def _check_archive(filename: str, size: int, mtime_ns: int, full: bool) -> None:
    del mtime_ns
    if size < 1024:
        raise ValueError("声线模型文件不完整，请重新导出模型。")
    try:
        with zipfile.ZipFile(filename) as archive:
            members = archive.infolist()
            if (not any(item.filename.endswith("/data.pkl") and item.file_size > 0 for item in members)
                    or not any("/data/" in item.filename and item.file_size > 0 for item in members)):
                raise ValueError("这不是可用的 RVC 推理模型，请选择导出的声线权重。")
            if any(item.flag_bits & 1 for item in members):
                raise ValueError("声线模型无法读取，请使用未加密的推理模型。")
            if full and archive.testzip() is not None:
                raise ValueError("声线模型校验失败，请重新导出或恢复有效的模型。")
    except (OSError, zipfile.BadZipFile, RuntimeError, EOFError) as error:
        raise ValueError("声线模型损坏或保存不完整，请重新导出或选择有效模型。") from error


def _valid_model(path: Path, full: bool = False) -> Path:
    path = _inside_logs(path, ".pth")
    if (path.name.lower() in _KNOWN_BAD or re.match(r"^[gd]_", path.name, re.IGNORECASE)):
        raise ValueError("该文件是训练检查点或未完成保存的模型，请选择有效的推理权重。")
    _check_archive(*_model_stat(path), full)
    return path


@lru_cache(maxsize=128)
def _check_index(filename: str, size: int, mtime_ns: int) -> dict:
    del mtime_ns
    if size < 64:
        raise ValueError("声线索引文件不完整，请为此模型重新生成索引。")
    with Path(filename).open("rb") as stream:
        header = stream.read(64)
    # RVC writes FAISS IVF/Flat indexes. Actual parsing takes place in the worker.
    if header[:4] not in (b"IwFl", b"IxF2", b"IxFI", b"IwPQ", b"IwSQ"):
        raise ValueError("声线索引无法识别，请为此模型重新生成 FAISS 索引。")
    dimension = struct.unpack("<i", header[4:8])[0]
    count = struct.unpack("<q", header[8:16])[0]
    if dimension not in (256, 768) or count <= 0:
        raise ValueError("声线索引为空或维度不兼容，请为此模型重新生成索引。")
    return {"dimension": dimension, "vectors": count}


def _index_candidates(model: Path) -> list[Path]:
    base = _EPOCH.sub("", model.stem)
    names = {model.stem.lower(), base.lower()}
    if model.parent.resolve() != LOGS.resolve():
        names.add(model.parent.name.lower())
    candidates = []
    for path in model.parent.glob("*.index"):
        stem = path.stem.lower()
        # Do not pair an unrelated model with a nearby index just because it is
        # the only file. Exported IVF indexes include the experiment name.
        if stem in names or any(re.search(r"(?:^|_)" + re.escape(name) + r"(?:_|$)", stem) for name in names):
            try:
                resolved = _inside_logs(path, ".index")
                _check_index(*_model_stat(resolved))
                candidates.append(resolved)
            except (ValueError, OSError):
                continue
    return sorted(candidates, key=lambda item: (
        item.stem.lower() != base.lower(), not item.name.lower().startswith("added_"),
        -item.stat().st_mtime_ns, item.name.lower(),
    ))


def _record(model: Path, index: Path) -> dict:
    release = singing_release(model, verify=False)
    if release:
        return {"id": f"{release['voice_id']}@{release['release_id']}",
                "label": PERSONAL_VOICE_LABEL,
                "model": str(model), "index": str(index), "epoch": release.get("epoch"),
                "gender": None, "voice_id": release["voice_id"], "release_id": release["release_id"],
                "status": release["status"]}
    match = _EPOCH.search(model.stem)
    epoch = int(match.group(1)) if match else None
    base = _EPOCH.sub("", model.stem)
    name = "我的声音" if model.parent.name == "example" and base == "example" else base
    label = name + (f" · {epoch}轮" if epoch is not None else "") + " · 实验模型"
    return {"id": model.relative_to(LOGS.resolve()).as_posix(), "label": label,
            "model": str(model), "index": str(index), "epoch": epoch, "gender": None,
            "voice_id": None, "release_id": None, "status": "experimental"}


def get_model(identifier: str | Path | None = None, index: str | Path | None = None) -> dict:
    """Validate a catalog id/absolute model path, optionally a matching index.

    This remains a standard-library-only check. Tensor and FAISS semantic checks
    are performed once in the isolated conversion worker.
    """
    release = None
    if not identifier or str(identifier) == "studio":
        release = singing_release()
    elif str(identifier).startswith("studio@"):
        release_id = str(identifier).removeprefix("studio@")
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", release_id) is None:
            raise ValueError("声线版本标识无效。")
        import json
        release_root = RELEASES / release_id
        try:
            manifest = json.loads((release_root / "release.json").read_text(encoding="utf-8-sig"))
            release = singing_release(release_root / manifest["singing"]["model"])
        except (OSError, KeyError, TypeError) as error:
            raise ValueError("所选声线版本不存在或清单无效。") from error
        if release is None or release["release_id"] != release_id:
            raise ValueError("所选声线版本与发布清单不一致。")
    model = _valid_model(release["model"] if release else identifier, full=True)
    release = release or singing_release(model)
    if release:
        selected = _inside_logs(index or release["index"], ".index")
        if str(selected) != release["index"]:
            raise ValueError("已发布声线必须使用清单绑定的索引。")
        _check_index(*_model_stat(selected))
        return _record(model, selected)
    candidates = _index_candidates(model)
    if not candidates:
        raise ValueError("这条声线缺少可用的对应索引，请先在训练页面生成索引。")
    if index:
        selected = _inside_logs(index, ".index")
        if selected not in candidates:
            raise ValueError("所选索引与目标声线不匹配，请使用该声线自动匹配的索引。")
    else:
        selected = candidates[0]
    return _record(model, selected)


def default_model() -> dict:
    """Return the explicitly activated 本地 release, including its test status."""
    return get_model()


def list_voice_models(include_all: bool = False) -> list[dict]:
    """Show the active personal voice; include_all explicitly opts into experiments.

    Discovery reads archive/index headers, never imports torch/FAISS, and omits
    training checkpoints, corrupt files, and models without a matching index.
    """
    active = None if first_run() else active_profile()
    active_model = active["singing"]["model"] if active else None
    records = [_record(_valid_model(active_model), _inside_logs(active["singing"]["index"], ".index"))] if active else []
    if not include_all:
        return records
    for path in LOGS.rglob("*.pth"):
        try:
            model = _valid_model(path)
            indexes = _index_candidates(model)
            if indexes:
                records.append(_record(model, indexes[0]))
        except (OSError, ValueError):
            continue
    records.sort(key=lambda item: (
        item["model"] != active_model, item["label"].casefold(),
    ))
    return records


def ui_model_files(kind: str = "model") -> list[str]:
    """Shared by conversion, basic TTS and realtime so lists cannot diverge."""
    if kind not in ("model", "index"):
        raise ValueError("Unknown voice asset type")
    return [item[kind] for item in list_voice_models()]


def ui_display_name(path: str | Path) -> str:
    if first_run():
        return Path(path).stem
    profile = active_profile()
    selected = Path(path).resolve()
    if selected == Path(profile["singing"]["model"]):
        return PERSONAL_VOICE_LABEL
    if selected == Path(profile["singing"]["index"]):
        return "本地（自动匹配索引）"
    return Path(path).stem
