"""Local preflight for dry recordings and octave choice for isolated lead vocals."""
from pathlib import Path
import hashlib
import html
import math
import subprocess
from functools import lru_cache

import numpy as np

FFMPEG = Path(__file__).resolve().parents[1] / "Applio" / "ffmpeg.exe"


def pitch_summary(f0, fps=100):
    """Use half-second medians, ignoring isolated spikes and mostly silent windows."""
    data = np.asarray(f0, dtype=float).ravel()
    size = fps // 2
    data = np.where(np.isfinite(data) & (data >= 45) & (data <= 1300), data, 0.)
    frames = np.pad(data, (0, -len(data) % size)).reshape(-1, size)
    track = np.array([np.median(row[row > 0]) if np.count_nonzero(row) >= size * .55 else 0 for row in frames])
    notes = track[track > 0]
    if len(notes) < 3:
        return {}
    low, mid, high = np.percentile(notes, [5, 50, 95])
    # Find several adjacent high notes, so a single pitch tracking error cannot dominate.
    energy = np.maximum(0, np.log2(np.maximum(track, 1.) / (mid * .93)))
    weight = np.minimum(energy, max(.15, np.log2(high / mid) + .18))
    width = min(8, len(track))
    window = int(np.argmax(np.convolve(weight, np.ones(width), "valid")))
    section = track[window:window+width]
    peak_at = (window + int(np.argmax(section))) * .5
    peak = max(high, float(np.median(section[section > 0])))
    return dict(version=2, median_hz=float(mid), p5_hz=float(low), p95_hz=float(high),
                sustained_hz=float(peak), peak_seconds=peak_at, voiced_seconds=len(notes) / 2)


def select_register(song, mode, low, mid, high):
    """Choose a single register for the entire song, avoiding big leaps if a small shift fits."""
    if mode == "smart":
        octave, warnings = select_register(song, "natural", low, mid, high)
        excess = 12 * math.log2(max(song["p95_hz"],song["sustained_hz"]/1.06)/high)
        # A modest change of key can fit both ends, without taking an entire
        # octave away from the lead. Leave already comfortable tracks alone.
        if 1.5 < excess <= 5.75 and octave <= 0:
            step = min(4, round(excess))
            if song["p5_hz"] * 2**(-step/12) >= low * .94:
                return -step, []
        return octave, warnings
    choices = {"linked": (0, -1, -2, -3, -4), "natural": (0, -12, 12), "female_to_male": (0, -12), "male_to_female": (0, 12)}[mode]
    def diff(a, b):
        return 12 * math.log2(a / b)
    def costs(step):
        upper = max(0., diff(song["p95_hz"], high) + step - 1)
        peak = max(0., diff(song["sustained_hz"], high) + step - 2)
        bottom = max(0., diff(low, song["p5_hz"]) - step - 1)
        center = abs(diff(song["median_hz"], mid) + step)
        return upper, peak, bottom, center
    def score(step):
        upper, peak, bottom, center = costs(step)
        if mode == "linked":
            # Do not change accompaniment for a marginal outlier.
            return 1.4 * upper + peak + 1.6 * bottom + .52 * abs(step) + (1.1 if step else 0.)
        return 1.4 * upper + peak + 1.6 * bottom + .32 * center + (2 if step else 0)
    shift = min(choices, key=score)
    upper, peak, bottom, _ = costs(shift)
    alerts = []
    if max(upper, peak) > 1:
        alerts.append("高音仍超出这张卡常唱的范围。" + ("可在手动调整中试试同步降调。" if not shift and mode != "linked" else "建议先试听高音段，或补录稳定的高音。"))
    if bottom > 1:
        alerts.append("部分低音超出常唱范围，请留意主歌是否过沉。")
    return shift, alerts


def _track(audio):
    """Autocorrelation for quick screening only. Ignore weak and aperiodic frames."""
    from scipy.fft import rfft, irfft
    size = 800
    if len(audio) < size:
        return np.array([]), 0.
    frames = np.lib.stride_tricks.sliding_window_view(audio, size)[::400]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = rms > max(.001, np.percentile(rms, 95) * .055)
    pitches = []
    for i in range(0, len(frames), 512):
        x = frames[i:i+512][active[i:i+512]]
        if not len(x):
            continue
        x = x - x.mean(axis=1, keepdims=True)
        corr = irfft(abs(rfft(x, n=1600)) ** 2)[:, :270]
        power = np.cumsum(np.pad(x*x, ((0, 0), (1, 0))), axis=1)
        corr *= 2 / np.maximum(power[:, size-np.arange(270)] + power[:, -1:] - power[:, :270], 1e-8)
        y = corr[:, 16:268]
        peaks = (y >= corr[:, 15:267]) & (y > corr[:, 17:269])
        ok = peaks & (y > np.maximum(.68, .91 * y.max(axis=1, keepdims=True)))
        pitches.extend(16000 / (16 + ok[ok.any(axis=1)].argmax(axis=1)))
    return np.asarray(pitches), float(active.mean())


@lru_cache(maxsize=96)
def _inspect(path, size, mtime):
    result = subprocess.run([str(FFMPEG), "-nostdin", "-v", "error", "-xerror",
                             "-protocol_whitelist", "file,pipe", "-i", path,
                             "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                             "-t", "1801", "-f", "f32le", "pipe:1"],
                            capture_output=True, timeout=100, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode or len(result.stdout) < 4:
        raise ValueError("解码失败")
    audio = np.frombuffer(result.stdout, dtype="<f4")
    duration = len(audio) / 16000
    if duration > 1800:
        raise ValueError("单段请拆成 30 分钟以内")
    if not np.isfinite(audio).all():
        raise ValueError("音频数据无效")
    pitches, active = _track(audio)
    warnings = []
    if (np.abs(audio) >= .995).mean() > .001:
        warnings.append("疑似削波，降低录音增益后再录")
    if active < .5:
        warnings.append("空白较多，剪掉长停顿")
    if np.max(abs(audio)) < .035:
        warnings.append("音量偏低，靠近麦克风重录")
    if len(pitches) < 40:
        warnings.append("未检测到足够的稳定歌声，请换一段清唱")
    elif len(pitches) / 40 < duration * .25:
        warnings.append("可识别音高较少，检查杂音或伴奏")
    return hashlib.sha256(result.stdout).digest(), duration, pitches, warnings


def check_samples(files):
    if not files:
        return "上传清唱录音后自动检查音量、空白、重复和音区。", False
    seen, usable, lines = set(), [], []
    valid = True
    for file in files:
        path = Path(file)
        label = html.escape(path.name).replace("|", "｜").replace("\n", " ")
        try:
            stat = path.stat()
            fingerprint, duration, notes, flags = _inspect(str(path.resolve()), stat.st_size, stat.st_mtime_ns)
            if fingerprint in seen:
                flags = ["录音内容重复，请移除这一份"]
                valid = False
            elif len(notes) < 40:
                valid = False
            else:
                usable.append(notes)
            seen.add(fingerprint)
            detail = "、".join(flags) or "可用"
            lines.append(f"| {label} | {duration:.1f} 秒 | {len(notes)/40:.1f} 秒 | {detail} |")
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            issue = str(exc) if isinstance(exc, ValueError) else "读取失败，请换用 WAV 文件"
            lines.append(f"| {label} | — | — | {issue} |")
            valid = False
    tips = []
    if usable:
        notes = np.concatenate(usable)
        low, center, high = np.percentile(notes, [5, 50, 95])
        tips.append(f"估计有效歌声 **{len(notes)/40:.0f} 秒**　常唱音区 **{low:.0f}–{high:.0f} Hz**")
        counts = np.histogram(notes, [0, center / 2**(4/12), center * 2**(4/12), np.inf])[0] / 40
        tips.append("按个人中间音上下 4 个半音划分　" + "　".join(f"{part}音 {value:.1f} 秒" for part, value in zip("低中高", counts)))
        if len(notes) < 2400:
            tips.append("有效歌声不足 1 分钟，建议再录几段主歌和副歌，帮助自动匹配音区。")
        for part, count in zip("低中高", counts):
            if count < min(20., len(notes)/400):
                tips.append(f"{part}音样本偏少，建议补一段舒适的{part}音清唱。")
    tips.insert(0, "**录音体检完成**" if valid else "**请先移除重复或无法使用的录音，再开始训练。**")
    tips.append("| 录音 | 总时长 | 稳定音高 | 建议 |\n|---|---:|---:|---|\n" + "\n".join(lines))
    tips.append("体检为本机估算，无法确认是否混入伴奏或他人歌声。")
    return "\n\n".join(tips), valid
