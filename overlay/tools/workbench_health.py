"""Local instance identity; deliberately contains no private asset paths."""
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
BUILD = "lead-focus-20261225.1"


def instance_id():
    return str(uuid.uuid5(uuid.NAMESPACE_URL, str(ROOT.resolve()).casefold()))


def health():
    value = {"service": "studio-workbench", "build": BUILD,
             "instance_id": instance_id(), "voice_id": "studio", "release_id": None,
             "ready": False, "manifest_sha256": None}
    try:
        try:
            from .voice_identity import active_profile, first_run
        except ImportError:
            from voice_identity import active_profile, first_run
        if first_run():
            value.update(voice_id=None, ready=True, voice_status="no_pinned_release")
            return value
        active = active_profile()
        value.update(release_id=active["release_id"], manifest_sha256=active["manifest_sha256"],
                     voice_status=active["status"], ready=True)
    except (OSError, ValueError):
        value["error"] = "当前声线发布配置校验失败。"
    return value
