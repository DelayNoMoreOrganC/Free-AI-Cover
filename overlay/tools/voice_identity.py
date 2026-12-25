"""Versioned local 本地 voice assets, with no ML imports or network access.

Release manifests use relative paths so a release can be checked after copying
to a backup disk. Changing a training folder never changes a released voice.
An active candidate is usable; activation does not certify listening quality.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROFILE_ROOT = ROOT / "voice_profiles" / "studio"
RELEASES = PROFILE_ROOT / "releases"
ACTIVE = PROFILE_ROOT / "active.json"
LEGACY_SETTINGS = {"f0_method": "rmvpe", "index_rate": 0.6,
                   "volume_envelope": 0.25, "protect": 0.33, "seed": 0}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"声线发布清单无法读取：{path.name}") from error
    if not isinstance(value, dict):
        raise ValueError("声线发布清单格式不正确。")
    return value


def _relative_file(directory: Path, relative: str) -> Path:
    """Reject absolute paths, traversal and symlink/junction escapes."""
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("声线发布包必须使用规范的相对路径。")
    value = Path(relative)
    if value.is_absolute() or value.drive or ".." in value.parts or ":" in relative:
        raise ValueError("声线发布包包含越界路径。")
    base = directory.resolve(strict=True)
    try:
        result = (base / value).resolve(strict=True)
    except OSError as error:
        raise ValueError(f"声线发布文件缺失：{relative}") from error
    if not result.is_relative_to(base) or not result.is_file():
        raise ValueError("声线发布文件超出发布目录。")
    return result


def _manifest(directory: Path, expected_hash: str | None = None) -> tuple[dict, Path]:
    manifest_path = _relative_file(directory, "release.json")
    if expected_hash and sha256_file(manifest_path) != expected_hash:
        raise ValueError("当前声线发布清单发生变化，请从已校验的备份恢复。")
    manifest = _read(manifest_path)
    if (manifest.get("schema") != "studio.voice.release.v1"
            or manifest.get("voice_id") != "studio"
            or not isinstance(manifest.get("release_id"), str)
            or manifest.get("status") not in ("candidate", "accepted", "retired")):
        raise ValueError("声线发布标识或状态不正确。")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("声线发布包没有资产清单。")
    for record in artifacts.values():
        if (not isinstance(record, dict) or not isinstance(record.get("sha256"), str)
                or len(record["sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in record["sha256"])
                or type(record.get("bytes")) is not int or record["bytes"] < 0):
            raise ValueError("声线资产指纹格式不正确。")
        _relative_file(directory, record.get("path"))
    singing = manifest.get("singing", {})
    references = manifest.get("speech_routes", {})
    if (not isinstance(singing, dict) or not isinstance(references, dict)
            or any(not isinstance(references.get(language), dict) for language in ("zh", "yue"))):
        raise ValueError("声线发布包缺少唱歌或配音配置。")
    registered = {item["path"] for item in artifacts.values()}
    required = [singing.get(name) for name in ("model", "index", "f0_stats")]
    required.extend(references.get(language, {}).get("reference") for language in ("zh", "yue"))
    if any(item not in registered for item in required):
        raise ValueError("声线模型、索引、音区或配音参考没有绑定到校验清单。")
    for name, field in (("singing_model", "model"), ("singing_index", "index"), ("f0_stats", "f0_stats")):
        if artifacts.get(name, {}).get("path") != singing[field]:
            raise ValueError("声线资产名称与推理配置的绑定不一致。")
    settings = singing.get("settings")
    if not isinstance(settings, dict) or settings.get("f0_method") not in ("crepe", "rmvpe"):
        raise ValueError("声线发布包缺少受支持的音高提取配置。")
    for name in ("index_rate", "volume_envelope", "protect"):
        value = settings.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("声线发布参数不在允许范围内。")
    if type(settings.get("seed")) is not int or not 0 <= settings["seed"] < 2 ** 32:
        raise ValueError("声线发布随机种子无效。")
    return manifest, manifest_path


def verify_release(directory: str | Path) -> dict:
    """Check an entire portable release. Raise ValueError on any mismatch.

    External engine weights are fingerprints, not bundled release assets;
    check those separately with verify_runtime_dependencies in the workspace.
    """
    try:
        directory = Path(directory).resolve(strict=True)
    except OSError as error:
        raise ValueError("声线发布目录不存在。") from error
    manifest, path = _manifest(directory)
    checked = []
    for name, record in manifest["artifacts"].items():
        file = _relative_file(directory, record["path"])
        if file.stat().st_size != record["bytes"] or sha256_file(file) != record["sha256"]:
            raise ValueError(f"声线资产校验失败：{name}；请恢复该版本原文件。")
        checked.append({"name": name, "path": record["path"], "sha256": record["sha256"]})
    stats = _read(_relative_file(directory, manifest["singing"]["f0_stats"]))
    for name in ("median_hz", "p5_hz", "p95_hz", "reference_seconds"):
        value = stats.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("已发布声线的音区统计无效。")
    if not stats["p5_hz"] <= stats["median_hz"] <= stats["p95_hz"]:
        raise ValueError("已发布声线的音区统计次序无效。")
    return {"ok": True, "voice_id": manifest["voice_id"], "release_id": manifest["release_id"],
            "status": manifest["status"], "directory": str(directory),
            "manifest_sha256": sha256_file(path), "verified_assets": checked,
            "identity_acceptance": manifest.get("validation", {}).get("identity_acceptance", "pending")}


def _resolved(directory: Path, expected_hash: str | None = None, verify: bool = False) -> dict:
    manifest, path = _manifest(directory, expected_hash)
    if verify:
        verify_release(directory)
    result = copy.deepcopy(manifest)
    result["release_dir"] = str(directory.resolve())
    result["manifest_path"] = str(path)
    result["manifest_sha256"] = sha256_file(path)
    singing = result["singing"]
    for key in ("model", "index"):
        singing[key] = str(_relative_file(directory, singing[key]))
    stats_path = _relative_file(directory, singing["f0_stats"])
    singing["f0_stats_path"] = str(stats_path)
    singing["f0_stats"] = _read(stats_path)
    for language, route in result["speech_routes"].items():
        relative = route["reference"]
        route["reference"] = str(_relative_file(directory, relative))
        route["path"] = route["reference"]
        record = next(item for item in result["artifacts"].values() if item["path"] == relative)
        route["sha256"] = record["sha256"]
    return result


def active_profile() -> dict:
    """Resolve the explicit active pointer; never promote a newer epoch."""
    pointer = _read(ACTIVE)
    if pointer.get("voice_id") != "studio" or not isinstance(pointer.get("release"), str):
        raise ValueError("本地 当前声线指针无效。")
    relative = pointer["release"]
    if relative != f"releases/{pointer.get('release_id')}/release.json":
        raise ValueError("本地 当前声线指针超出发布目录。")
    path = _relative_file(PROFILE_ROOT, relative)
    if not isinstance(pointer.get("manifest_sha256"), str) or len(pointer["manifest_sha256"]) != 64:
        raise ValueError("本地 当前声线指针缺少清单指纹。")
    result = _resolved(path.parent, pointer["manifest_sha256"])
    if result["release_id"] != pointer["release_id"]:
        raise ValueError("本地 当前声线指针与发布版本不一致。")
    return result


def first_run():
    """An existing release with a lost pointer must never look like a fresh install."""
    return not ACTIVE.exists() and not RELEASES.exists()


def singing_release(model_path: str | Path | None = None, verify: bool = True) -> dict | None:
    """Return a pinned singing release, or None for a legacy training model."""
    selected = Path(model_path).resolve() if model_path is not None else None
    if first_run():
        if selected is not None and selected.is_relative_to((ROOT / "Applio" / "logs").resolve()):
            return None
        raise ValueError("请先训练或导入声线，再选择一张声音卡片。")
    profile = active_profile()
    if selected is not None and selected != Path(profile["singing"]["model"]):
        if not selected.is_relative_to(RELEASES.resolve()):
            return None
        # Historical jobs may deliberately replay a previous release.
        relative = selected.relative_to(RELEASES.resolve())
        if len(relative.parts) < 2:
            return None
        profile = _resolved(RELEASES / relative.parts[0])
        if selected != Path(profile["singing"]["model"]):
            return None
    if verify:
        verify_release(profile["release_dir"])
        verify_runtime_dependencies(profile)
    result = copy.deepcopy(profile["singing"])
    for name in ("voice_id", "release_id", "status", "manifest_sha256", "release_dir", "runtime_dependencies"):
        result[name] = copy.deepcopy(profile.get(name))
    artifacts = profile["artifacts"]
    for key, record_name in (("model_sha256", "singing_model"), ("index_sha256", "singing_index"),
                             ("f0_stats_sha256", "f0_stats")):
        result[key] = artifacts[record_name]["sha256"]
    return result


def speech_reference(language: str, verify: bool = True) -> dict:
    """Get the original, frozen personal reference for a production route."""
    if language not in ("zh", "yue"):
        raise ValueError("声线只配置了普通话和粤语配音。")
    profile = active_profile()
    route = copy.deepcopy(profile["speech_routes"][language])
    if verify and sha256_file(route["path"]) != route["sha256"]:
        raise ValueError("本地 配音参考校验失败，请恢复已发布的原声文件。")
    for name in ("voice_id", "release_id", "status", "manifest_sha256"):
        route[name] = profile[name]
    route["language"] = language
    return route


def portable_config(data):
    settings, stats = data.get("settings"), data.get("f0_stats")
    if (type(data.get("version")) is not int or not 1 <= data["version"] < 1000000 or
            not isinstance(settings, dict) or set(settings) != set(LEGACY_SETTINGS) or
            settings["f0_method"] not in ("crepe", "rmvpe") or type(settings["seed"]) is not int or
            not 0 <= settings["seed"] < 2**32 or
            any(type(settings[k]) not in (float, int) or not 0 <= settings[k] <= limit
                for k, limit in (("index_rate",1),("volume_envelope",1),("protect",.5)))):
        raise ValueError("声线参数无效。")
    if stats is not None:
        if (not isinstance(stats, dict) or any(type(stats.get(k)) not in (float, int) or
                not math.isfinite(stats[k]) for k in ("median_hz","p5_hz","p95_hz","reference_seconds"))
                or not 0 < stats["p5_hz"] <= stats["median_hz"] <= stats["p95_hz"]
                or stats["reference_seconds"] < 0):
            raise ValueError("声线音区统计无效。")
    return settings, stats


def snapshot_for_model(model: str | Path, index: str | Path) -> dict:
    """Capture byte identities and all released inference defaults for replay."""
    model, index = Path(model).resolve(strict=True), Path(index).resolve(strict=True)
    release = singing_release(model)
    if release:
        if index != Path(release["index"]):
            raise ValueError("发布声线必须使用清单绑定的索引。")
        fields = ("voice_id", "release_id", "status", "model", "index", "model_sha256", "index_sha256",
                  "f0_stats_sha256", "manifest_sha256", "settings", "f0_stats", "runtime_dependencies")
        return {key: copy.deepcopy(release[key]) for key in fields}
    logs = (ROOT / "Applio" / "logs").resolve()
    if not model.is_relative_to(logs) or not index.is_relative_to(logs):
        raise ValueError("实验声线必须位于本地训练目录。")
    sidecar = model.parent / "singing.json"
    settings, stats, digest = copy.deepcopy(LEGACY_SETTINGS), None, None
    hashes = [sha256_file(model), sha256_file(index)]
    if sidecar.is_file():
        metadata = json.loads(sidecar.read_text(encoding="utf8"))
        if metadata.get("hashes") == hashes:
            settings, stats = portable_config(metadata)
            digest = sha256_file(sidecar)
    return {"voice_id": None, "release_id": None, "status": "experimental",
            "model": str(model), "index": str(index), "model_sha256": hashes[0],
            "index_sha256": hashes[1], "f0_stats_sha256": digest, "manifest_sha256": None,
            "settings": settings, "f0_stats": stats, "runtime_dependencies": []}


def verify_runtime_dependencies(profile: dict | None = None) -> dict:
    """Verify separately-installed shared engine assets without downloading."""
    profile = profile or active_profile()
    checked = []
    for record in profile.get("runtime_dependencies", []):
        path = _relative_file(ROOT, record["path"])
        if path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
            raise ValueError(f"声线运行依赖校验失败：{record['path']}")
        checked.append(record["path"])
    return {"ok": True, "verified_dependencies": checked}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="verify a portable release directory")
    parser.add_argument("--runtime", action="store_true", help="also verify local shared engine dependencies")
    args = parser.parse_args()
    result = verify_release(args.verify or active_profile()["release_dir"])
    if args.runtime:
        result["runtime"] = verify_runtime_dependencies()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
