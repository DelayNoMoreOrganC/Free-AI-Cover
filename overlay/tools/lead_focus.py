"""Conservative, local suppression of a competing lower harmony on high notes.
The stronger lower line is not necessarily the lead. This is for stacked high vocals.
No notes are synthesized, moved or snapped to a scale.
"""
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import stft, istft


def _competing_lines(mag, hz):
    """Look for two persistent, non-octave harmonic stacks in the upper register."""
    bands = np.where((hz >= 195) & (hz <= 650))[0]
    peaks = (mag == maximum_filter1d(mag, 7, axis=0))[bands]
    values = mag[bands] * peaks
    from itertools import combinations
    candidates = np.argsort(values, axis=0)[-5:]
    i = np.arange(mag.shape[1])
    idx = candidates[-2:].copy()
    best = np.zeros(len(i))
    for j,k in combinations(range(5),2):
        a,b = candidates[j], candidates[k]
        low,high = np.minimum(a,b),np.maximum(a,b)
        ratio = hz[bands[high]]/hz[bands[low]]
        possible = (ratio>1.12)&(ratio<1.48)&(hz[bands[high]]>=280)
        score = values[a,i]*values[b,i]/hz[bands[high]]
        update = possible & (score>best)
        idx[:,update] = np.stack((low[update],high[update]))
        best[update] = score[update]
    bins = np.sort(bands[idx], axis=0)
    strength = mag[bins, i]
    # Parabolic interpolation of the peak frequencies.
    left, right = mag[bins-1, i], mag[bins+1, i]
    notes = hz[bins] + (hz[1]/2) * np.clip((right-left)/np.maximum(2*strength-left-right, 1e-9), -1, 1)
    lo, hi = notes
    ratio = hi / np.maximum(lo,1)
    good = (hi >= 285) & (ratio > 1.13) & (ratio < 1.46)
    top = np.max(mag[1:],axis=0)
    good &= (strength.min(axis=0) > np.maximum(.0015, .13*top))
    good &= (strength.min(axis=0) > .21*strength.max(axis=0))
    good &= (values[idx,i].min(axis=0) > 0)
    support = np.zeros_like(notes)
    peaks_h = maximum_filter1d(mag[:np.searchsorted(hz,3500)], 9, axis=0)
    # Rich low notes can produce both apparent stacks (e.g. partials 3 and 4).
    # If we see their shared fundamental, leave this frame alone.
    for gap in (1, 2):
        base = (hi - lo) / gap
        order = np.rint(lo / np.maximum(base, 1))
        common = (base >= 45) & (np.abs(lo - order * base) < 13)
        power = peaks_h[np.rint(base / hz[1]).astype(int), i]
        good &= ~(common & (power > .09 * top))
    for h in (2,3,4,5):
        level = peaks_h[np.rint(notes*h/hz[1]).astype(int),i]
        support += level > .09*top
    good &= (support.min(axis=0) >= 2)
    # Bridge brief gaps; reject passing transients and single-track vibrato.
    density = uniform_filter1d(good.astype(float), 15)
    keep = good & (density >= .42)
    if not np.any(keep):
        return lo,hi,np.zeros(len(i))
    def fill(line):
        return median_filter(np.interp(i,i[keep],line[keep]),size=5)
    weight = gaussian_filter1d(maximum_filter1d(keep.astype(float), 7), 2)
    return fill(lo),fill(hi),weight


def _block(x, sr):
    n = round(sr*.09)//2*2
    hop = round(sr*.01)
    hz,t,z = stft(x,sr,nperseg=n,noverlap=n-hop,nfft=2*n)
    limit = np.searchsorted(hz, 4300)
    lo,hi,weight = _competing_lines(np.abs(z[:limit]),hz[:limit])
    if not np.any(weight):
        return x,weight
    f = hz[:limit,None]
    # Attenuate just the competing partials, tapering around shared harmonics.
    a = np.maximum(1, np.rint(f/lo))
    b = np.maximum(1, np.rint(f/hi))
    width = 15 + f*.009
    lower = np.exp(-.5*((f-a*lo)/width)**2)
    upper = np.exp(-.5*((f-b*hi)/width)**2)
    attenuation = .91*weight*lower*(1-upper)*np.clip((4250-f)/550,0,1)
    z[:limit] *= (1-attenuation).astype('f')
    _,out = istft(z,sr,nperseg=n,noverlap=n-hop,nfft=2*n)
    return out[:len(x)],weight


def focus_lead(source, dest):
    """Render only the isolated mono input to RVC; leave original stems untouched."""
    info = sf.info(source)
    sr = info.samplerate
    if sr < 12000 or info.frames < sr//2:
        return Path(source), 0.
    observed = 0.
    with sf.SoundFile(source) as inp, sf.SoundFile(dest,mode='x',samplerate=sr,channels=1,subtype='FLOAT') as out:
        for offset in range(0,info.frames,sr*10):
            begin = max(0,offset-sr)
            end = min(info.frames,offset+sr*10)
            inp.seek(begin)
            x = inp.read(end+sr-begin,always_2d=True,dtype="float32").mean(axis=1)
            y,weights = _block(x,sr)
            out.write(y[offset-begin:end-begin])
            observed += np.count_nonzero(weights[round((offset-begin)/round(sr*.01)):round((end-begin)/round(sr*.01))]>.5) * round(sr*.01)/sr
    return (Path(dest) if observed else Path(source)), round(observed,2)
