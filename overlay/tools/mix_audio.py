"""Mix converted vocals with the matching instrumental; keep the backing stereo."""
import argparse
from datetime import datetime
import json
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent

def mix(vocal_path, instrumental_path, output_path, vocal_db=0.0, backing_db=0.0):
    vocal, vocal_sr = sf.read(vocal_path, dtype='float32', always_2d=True)
    backing, target_sr = sf.read(instrumental_path, dtype='float32', always_2d=True)
    if vocal_sr != target_sr:
        factor = gcd(vocal_sr, target_sr)
        vocal = resample_poly(vocal, target_sr // factor, vocal_sr // factor, axis=0)
    channels = backing.shape[1]
    if vocal.shape[1] != channels:
        vocal = np.repeat(vocal.mean(axis=1, keepdims=True), channels, axis=1)
    if len(vocal) < len(backing):
        vocal = np.pad(vocal, ((0, len(backing)-len(vocal)), (0, 0)))
    vocal = vocal[:len(backing)]
    result = vocal * (10**(vocal_db/20)) + backing * (10**(backing_db/20))
    peak = float(np.max(np.abs(result)))
    gain = min(1.0, 0.98 / max(peak, 1e-12))
    result *= gain
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, result, target_sr, subtype='PCM_16')
    return {'output':str(destination), 'seconds':len(result)/target_sr,
            'sample_rate':target_sr, 'channels':channels, 'vocal_db':vocal_db,
            'backing_db':backing_db, 'peak_protection_gain':gain,
            'peak':float(np.max(np.abs(result)))}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='将换声后的人声与原伴奏合成完整歌曲。')
    parser.add_argument('vocals', nargs='?')
    parser.add_argument('instrumental', nargs='?')
    parser.add_argument('--output')
    parser.add_argument('--vocal-db', type=float, default=0.0)
    parser.add_argument('--backing-db', type=float, default=0.0)
    args = parser.parse_args()
    vocals = (args.vocals or input('换声后的人声文件（拖入文件，再按回车）：')).strip().strip('"')
    instrumental = (args.instrumental or input('UVR 分离的伴奏文件（拖入文件，再按回车）：')).strip().strip('"')
    for item in (vocals, instrumental):
        if not Path(item).is_file():
            raise SystemExit('找不到音频文件：' + item)
    output = args.output or str(ROOT/'outputs'/('cover-mix-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'.wav'))
    if Path(output).exists():
        raise SystemExit('成品文件已存在，请更换输出文件名：'+output)
    result = mix(vocals, instrumental, output, args.vocal_db, args.backing_db)
    print('合并完成，成品已保存到：'+result['output'])
