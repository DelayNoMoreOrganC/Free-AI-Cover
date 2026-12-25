"""Local-only voice cards. Pin choices without mutating the released identity."""
from pathlib import Path
from functools import lru_cache
import json
import re
import uuid
import os
import threading
import shutil

if __package__:
    from .voice_catalog import get_model, list_voice_models, LOGS, _check_archive, _check_index
    from .voice_identity import ROOT, first_run, speech_reference, sha256_file
else:
    from voice_catalog import get_model, list_voice_models, LOGS, _check_archive, _check_index
    from voice_identity import ROOT, first_run, speech_reference, sha256_file

STORE = ROOT / "voice_profiles" / "cards"
LOCK = threading.RLock()


def read_settings():
    file = STORE / "preferences.json"
    if not file.exists():
        return {}
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("声线卡片配置损坏，请恢复备份。")
    return data


def update_settings(**values):
    with LOCK:
        STORE.mkdir(parents=True, exist_ok=True)
        temp = STORE / (uuid.uuid4().hex + ".tmp")
        temp.write_text(json.dumps({**read_settings(), **values}, ensure_ascii=False, indent=2), encoding="utf8")
        os.replace(temp, STORE / "preferences.json")


@lru_cache(maxsize=128)
def _hash(path, size, modified):
    return sha256_file(path)


def pair(row):
    hashes = []
    for part in ("model", "index"):
        path = Path(row[part])
        stat = path.stat()
        hashes.append(_hash(str(path), stat.st_size, stat.st_mtime_ns))
    return hashes


def title(row):
    if row.get("release_id"):
        return row["label"].split("（")[0]
    base = row["label"].split(" · ")[0]
    return base


def import_pair(name, files):
    """Import into a new folder. Never replace an existing voice or index."""
    name = (name or "").strip()
    if (not re.fullmatch(r"[\w-]{1,40}", name) or name.startswith(("-", "_"))
            or re.fullmatch(r"(?i:con|prn|aux|nul|com\d|lpt\d|mute|reference|[gd]_.*)", name)):
        raise ValueError("请为声线取一个新的名称，只使用中英文、数字、短横线和下划线。")
    pair_files = {Path(p).suffix.lower(): Path(p) for p in files or []}
    if len(files or []) != 2 or set(pair_files) != {".pth", ".index"}:
        raise ValueError("请同时选中同一声线的一个 .pth 模型和一个 .index 索引。")
    dest = LOGS / name
    if dest.exists():
        raise ValueError("已有同名项目。请换一个名字，原文件不会被覆盖。")
    staging = STORE / ("import-" + uuid.uuid4().hex)
    staging.mkdir(parents=True)
    for ext, src in pair_files.items():
        out = staging / (name + ext)
        shutil.copyfile(src, out)
        info = out.stat()
        if ext == ".pth":
            _check_archive(str(out), info.st_size, info.st_mtime_ns, True)
        else:
            _check_index(str(out), info.st_size, info.st_mtime_ns)
    LOGS.mkdir(parents=True, exist_ok=True)
    staging.rename(dest)
    return get_model(dest / (name + ".pth"))["id"]


def _raw_cards(current=None):
    """Coalesce epochs, prefer the frozen version of byte-identical pairs."""
    prefs = read_settings()
    latest = {}
    for row in list_voice_models(True):
        key = row.get("release_id") or (Path(row["model"]).parent, row["index"])
        if key not in latest or (row["epoch"] or 0) > (latest[key]["epoch"] or 0):
            latest[key] = row
    rows = list(latest.values())
    pinned = prefs.get("singing")
    for key in (pinned, current):
        if key and not any(row["id"] == key for row in rows):
            try:
                rows.append(get_model(key))
            except (OSError, ValueError):
                pass
    if not pinned and rows and rows[0].get("release_id"):
        pinned = rows[0]["id"]
    seen, choices = set(), []
    for row in rows:
        key = row["id"]
        hashes = tuple(pair(row))
        if hashes in seen and key not in (pinned, current):
            continue
        seen.add(hashes)
        if key == pinned and prefs.get("singing") and list(hashes) != prefs.get("fingerprint"):
            pinned = None
        status = "默认" if key == pinned else "已保存" if row.get("release_id") else "可试听"
        epoch = f'{row["epoch"]} 轮' if row.get("epoch") else "已导入"
        version = row["release_id"].split("-")[-1] + " · " if row.get("release_id") else ""
        choices.append((f'{title(row)}\n{version}{epoch} · {status}', key))
    valid = {i for _, i in choices}
    return choices, current if current in valid else pinned if pinned in valid else None



def group_for(groups, key):
    return next((g for g in groups if key and key in g["versions"]), None)


def version_label(group, key):
    return f'{group["name"]} v{group["versions"][key]["number"]}'


def describe(row):
    group = group_for(read_settings().get("groups", []), row["id"])
    return version_label(group, row["id"]) if group else title(row)


def library():
    """Resolve persistent version records and discover standalone, unmanaged voices."""
    prefs = read_settings()
    groups = prefs.get("groups", [])
    known = {k for g in groups for k in g["versions"]}
    assets = {tuple(v["hashes"]) for g in groups for v in g["versions"].values()}
    available = {}
    choices, default = _raw_cards()
    for _, key in choices:
        try:
            row = get_model(key)
            hashes = pair(row)
        except (OSError, ValueError):
            continue
        if key in known or tuple(hashes) in assets:
            continue
        name = title(row)
        groups.append({"name": name, "current": key, "versions": {key: {
            "number": 1, "hashes": hashes, "epoch": row.get("epoch")}}})
        assets.add(tuple(hashes))
    for group in groups:
        for key, item in group["versions"].items():
            if group.get("trash") or item.get("trash"):
                continue
            try:
                if pair(get_model(key)) == item["hashes"]:
                    available[key] = group
            except (ValueError, OSError):
                continue
    pinned = prefs.get("singing") or default
    if pinned not in available or (prefs.get("singing") and
            prefs.get("fingerprint") != available[pinned]["versions"][pinned]["hashes"]):
        pinned = None
    return groups, available, pinned


def singing_cards(current=None):
    if not read_settings().get("groups"):
        return _raw_cards(current)
    groups, available, pinned = library()
    choices = []
    for group in groups:
        key = group["current"]
        if key not in available:
            continue
        v = group["versions"][key]
        count = sum(k in available for k in group["versions"])
        status = "默认" if key == pinned else "当前使用"
        choices.append((f'{group["name"]}\nv{v["number"]} · {count} 个版本 · {status}', key))
    chosen = available[current]["current"] if current in available else pinned
    return choices, chosen if chosen in dict((k, n) for n, k in choices) else None


def alternatives(current):
    groups, available, _ = library()
    return [(version_label(group, key), key) for group in sorted(groups, key=lambda g: current not in g["versions"])
            for key, item in sorted(group["versions"].items(), key=lambda p: -p[1]["number"])
            if key in available and key != current]


def require_version(key):
    groups, available, _ = library()
    if key not in available:
        raise ValueError("声线已移除或文件发生变化，请刷新卡片。")
    return available[key]


def save_group(group, **updates):
    old = read_settings().get("groups", [])
    keys = set(group["versions"])
    others = [g for g in old if not keys.intersection(g["versions"])]
    update_settings(groups=[group, *others], **updates)


def change_version(active, selected, action):
    with LOCK:
        groups, available, pinned = library()
        group = group_for(groups, active)
        if not group or active != group["current"] or selected not in group["versions"]:
            raise ValueError("当前版本已更改，请刷新后重试。")
        item = group["versions"][selected]
        updates = {}
        if action == "restore_card":
            if not group.get("trash"):
                raise ValueError("这张卡不在回收站。")
            if pair(get_model(active)) != group["versions"][active]["hashes"]:
                raise ValueError("当前版本的文件发生变化，无法恢复。")
            group["trash"] = False
        elif group.get("trash"):
            raise ValueError("请先恢复整张卡。")
        elif action == "restore":
            if not item.get("trash") or pair(get_model(selected)) != item["hashes"]:
                raise ValueError("该版本无法恢复，请检查原模型和索引。")
            item["trash"] = False
        elif action == "switch":
            if selected not in available:
                raise ValueError("请选择可用版本。")
            group["current"] = selected
            item["review"] = False
            if pinned == active or read_settings().get("singing") == active:
                updates.update(singing=selected, fingerprint=item["hashes"])
        elif action == "remove":
            if selected == active:
                raise ValueError("请先切换到另一个版本，再删除当前版本。")
            item["trash"] = True
        elif action == "remove_card":
            group["trash"] = True
        else:
            raise ValueError("操作无效。")
        save_group(group, **updates)
        return group["current"]


def dataset_files(item):
    name = item.get("dataset")
    if not name or not re.fullmatch(r"[\w-]+", name):
        raise ValueError("这个版本没有绑定原始清唱，请选其他版本升级，或创建新声线。")
    root = (ROOT / "Applio" / "assets" / "datasets").resolve()
    folder = (root / name).resolve(strict=True)
    if folder.parent != root:
        raise ValueError("训练录音目录不正确。")
    files = sorted((f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in
                    {".wav",".mp3",".m4a",".flac",".aac",".ogg",".mp4",".opus",".alac",".aiff",".wma",".webm",".ac3"}), key=lambda f: f.name)
    if not files or any(f.resolve().parent != folder for f in files):
        raise ValueError("未找到可用的原始清唱录音。")
    if item.get("sources") and fingerprints(files) != item["sources"]:
        raise ValueError("原录音已发生变化，请检查备份后再升级。")
    return files


def fingerprints(files):
    return sorted(_hash(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in map(Path, files))


def upgrade_plan(active):
    group = require_version(active)
    if active != group["current"]:
        raise ValueError("当前版本已变更，请刷新后重试。")
    number = max(v["number"] for v in group["versions"].values()) + 1
    project = "voice_" + uuid.uuid4().hex[:12] + "_v" + str(number)
    return project, number, dataset_files(group["versions"][active])


def register_training(key, project, files, parent=None):
    with LOCK:
        row = get_model(key)
        if parent:
            group = require_version(parent)
            if group["current"] != parent:
                raise ValueError("训练期间当前版本已变更，原版本未覆盖。")
            number = max(v["number"] for v in group["versions"].values()) + 1
        else:
            group = {"name": project, "current": key, "versions": {}}
            number = 1
        item = {"hashes": pair(row), "number": number, "epoch": row.get("epoch"),
                "sources": fingerprints(files), "dataset": project, "review": bool(parent)}
        if parent:
            item["parent"] = group["versions"][parent]["number"]
            meta = {"hashes": item["hashes"], "version": number, "settings": _snapshot(get_model(parent))["settings"],
                    "f0_stats": training_range(row)}
            (Path(row["model"]).parent / "singing.json").write_text(json.dumps(meta), encoding="utf8")
        group["versions"][key] = item
        save_group(group)
        return group


def training_range(row):
    if row.get("release_id"):
        if __package__:
            from .voice_identity import singing_release
        else:
            from voice_identity import singing_release
        return singing_release(row["model"], verify=False)["f0_stats"]
    folder = Path(row["model"]).parent
    portable = folder / "singing.json"
    if portable.exists():
        return json.loads(portable.read_text(encoding="utf8")).get("f0_stats")
    directory = folder / "f0_voiced"
    return _range(str(directory), directory.stat().st_mtime_ns) if directory.is_dir() else None


@lru_cache(maxsize=64)
def _range(directory, stamp):
    import numpy as np
    chunks = []
    for f in Path(directory).glob("*.npy"):
        try:
            data = np.load(f, allow_pickle=False)
            chunks.append(data[np.isfinite(data) & (data > 0)])
        except (ValueError, OSError, TypeError, EOFError):
            continue
    notes = np.concatenate(chunks) if chunks else []
    if not len(notes):
        return None
    low, mid, high = np.percentile(notes, (5, 50, 95))
    return dict(p5_hz=float(low), median_hz=float(mid), p95_hz=float(high), reference_seconds=len(notes)/100)


def pin_singing(key):
    if not key or key not in dict((value, label) for label, value in singing_cards(key)[0]):
        raise ValueError("请先选择一张有效的声线卡。")
    row = get_model(key)
    update_settings(singing=row["id"], fingerprint=pair(row))
    return describe(row)


def speech_cards(current=None):
    prefs = read_settings()
    rows = [] if first_run() else [("本地", "pinned")]
    for key, item in prefs.get("references", {}).items():
        rows.append((item["name"], key))
    default = prefs.get("speech", None if first_run() else "pinned")
    choices = [(name + ("\n默认 · 朗读" if key == default else "\n朗读参考"), key) for name, key in rows]
    valid = {k for _, k in choices}
    return choices, current if current in valid else default if default in valid else None


def reference_path(key, language):
    if not key:
        return None
    if key == "pinned":
        return speech_reference(language, verify=True)["path"]
    row = read_settings().get("references", {}).get(key)
    if not row or not re.fullmatch(r"[a-f0-9]{32}\.wav", row["file"]):
        raise ValueError("找不到这张卡片的说话录音。")
    path = STORE / "audio" / row["file"]
    if not path.is_file() or sha256_file(path) != row["sha256"]:
        raise ValueError("这张卡片的参考音频不完整，请重新保存。")
    return str(path)


def save_speech(name, source, linked=None):
    import soundfile as sf
    if not source:
        raise ValueError("请先上传或录制一段独白。")
    name = title(get_model(linked)) if linked else (name or "").strip()
    if not name or len(name) > 30 or re.search(r"[\x00-\x1f<>]", name):
        raise ValueError("请填写 1 到 30 个字的卡片名称。")
    with LOCK:
        records = read_settings().get("references", {})
        if name.casefold() in {label.splitlines()[0].casefold() for label, _ in speech_cards()[0]}:
            raise ValueError("这个名字已经有朗读卡片，请换一个名称，原录音已保留。")
        key = uuid.uuid4().hex
        path = STORE / "audio" / (key + ".wav")
        path.parent.mkdir(exist_ok=True, parents=True)
        with sf.SoundFile(str(source)) as sound:
            if not 3 <= sound.frames / sound.samplerate <= 30:
                raise ValueError("请选一段 3 到 30 秒的清晰独白，建议 5 到 20 秒。")
            samples = sound.read(dtype="float32", always_2d=True).mean(axis=1)
            sf.write(path, samples, sound.samplerate, subtype="PCM_16")
        records[key] = {"name": name, "file": path.name, "sha256": sha256_file(path), "linked": linked}
        update_settings(references=records)
        return key


def pin_speech(key, language):
    if not key or not reference_path(key, language):
        raise ValueError("请先选中一张朗读卡片。")
    update_settings(speech=key)


def _snapshot(row):
    if __package__:
        from .voice_identity import snapshot_for_model
    else:
        from voice_identity import snapshot_for_model
    return snapshot_for_model(row["model"], row["index"])


def export_voice(key):
    import zipfile
    group = require_version(key)
    row = get_model(key)
    stats = training_range(row)
    item = group["versions"][key]
    meta = {"format": 1, "version": item["number"], "epoch": row.get("epoch"),
            "hashes": item["hashes"], "settings": _snapshot(row)["settings"],
            "f0_stats": {k:stats[k] for k in ("median_hz","p5_hz","p95_hz","reference_seconds")} if stats else None}
    folder = ROOT / "cache" / "gradio" / "exports" / uuid.uuid4().hex
    folder.mkdir(exist_ok=False, parents=True)
    bundle = folder / f'voice-v{item["number"]}.zip'
    with zipfile.ZipFile(bundle, "x") as archive:
        archive.write(row["model"], "voice.pth")
        archive.write(row["index"], "voice.index")
        archive.writestr("singing.json", json.dumps(meta))
    return str(bundle)


def import_voice(name, source):
    import zipfile
    from tempfile import TemporaryDirectory
    if not source or not re.fullmatch(r"[\w][\w-]{0,39}", (name or "").strip()):
        raise ValueError("请上传声线备份包，并为导入的声线取一个新名字。")
    STORE.mkdir(exist_ok=True, parents=True)
    try:
        with TemporaryDirectory(dir=STORE) as tmp, zipfile.ZipFile(source) as archive:
            if sorted(archive.namelist()) != ["singing.json","voice.index","voice.pth"]:
                raise ValueError("备份内容不符合预期。")
            if archive.getinfo("singing.json").file_size > 8192 or sum(f.file_size for f in archive.infolist()) > 2**31:
                raise ValueError("备份文件过大。")
            meta = json.loads(archive.read("singing.json"))
            files = []
            for filename in ("voice.pth", "voice.index"):
                path = Path(tmp) / filename
                with archive.open(filename) as src, path.open("xb") as target:
                    shutil.copyfileobj(src, target)
                files.append(path)
            if meta.get("format") != 1 or [sha256_file(p) for p in files] != meta["hashes"]:
                raise ValueError("备份校验失败。")
            if __package__:
                from .voice_identity import portable_config
            else:
                from voice_identity import portable_config
            portable_config(meta)
            with LOCK:
                groups, available, _ = library()
                for g in groups:
                    for k, item in g["versions"].items():
                        if item["hashes"] == meta["hashes"]:
                            if k in available:
                                raise ValueError("本机已有相同版本，请直接选择原卡片。")
                            if g.get("trash") or item.get("trash"):
                                raise ValueError("该版本已在回收站，请直接恢复。")
                key = import_pair(name, files)
                row = get_model(key)
                (Path(row["model"]).parent / "singing.json").write_text(json.dumps(meta), encoding="utf8")
                item = dict(hashes=pair(row), number=meta["version"], epoch=meta.get("epoch"))
                save_group(dict(current=key, name=name.strip(), versions={key:item}))
                return key
    except (TypeError, KeyError, AttributeError, RuntimeError, zipfile.BadZipFile, EOFError) as exc:
        raise ValueError("声线备份包格式不正确。") from exc

