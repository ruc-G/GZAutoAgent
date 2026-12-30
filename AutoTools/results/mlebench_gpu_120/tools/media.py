"""Cheap numeric features for image / audio datasets — folders **or** .zip/.tar, read in place.

    from tools.media import probe, audio_frame, image_frame
    probe('data/train2.zip')                       # {'family':'audio','n':22692,'exts':{'.aif':1},...}
    df = audio_frame('data/train2.zip', budget_s=30)   # key/rel + 37 numeric cols per clip (~1ms/clip)
    df = image_frame('data/train', budget_s=30)        # key/rel + 91 numeric cols per image

Why: Kaggle-style tasks ship 20k-clip audio / 10k-image folders inside archives, and unzipping +
hand-written loops burn the whole ~6 min clock (a batch task scored 0 with no submission). Members
are streamed straight out of the archive (no extraction), every loop is capped by ``n_max`` and
``budget_s``, and each returned row carries ``key`` (basename, usually the submission id) and
``rel`` (in-archive path) so you can join it to the csv and fit LightGBM/logreg in seconds.
Not for real modelling (no CNN/transformer training) and never for tabular csv data (tools.dataio).
"""
from __future__ import annotations

import io
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
AUDIO_EXTS = (".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg", ".m4a")
_MEDIA = IMAGE_EXTS + AUDIO_EXTS
_AUDIO_COLS = (["dur", "log_energy", "rms", "peak", "zcr"]
               + [f"rms_f{i}" for i in range(8)]
               + [f"band_mean_{i}" for i in range(12)] + [f"band_std_{i}" for i in range(12)])


class _Src:
    """Uniform member access for a directory or an archive (nothing is extracted to disk)."""

    def __init__(self, src: str | Path):
        self.path = Path(src)
        self._zip = self._tar = None
        low = self.path.name.lower()
        if self.path.is_file() and low.endswith(".zip"):
            self._zip = zipfile.ZipFile(self.path)
        elif self.path.is_file():
            self._tar = tarfile.open(self.path)

    def names(self, exts=_MEDIA) -> list[str]:
        if self.path.is_dir():
            out = [str(p.relative_to(self.path)) for p in self.path.rglob("*")
                   if p.is_file() and p.suffix.lower() in exts]
        elif self._zip is not None:
            out = [n for n in self._zip.namelist()
                   if not n.endswith("/") and Path(n).suffix.lower() in exts]
        elif self._tar is not None:
            out = [m.name for m in self._tar.getmembers()
                   if m.isfile() and Path(m.name).suffix.lower() in exts]
        else:
            out = []
        return sorted(n for n in out if "__MACOSX" not in n)

    def read(self, rel: str) -> bytes:
        if self.path.is_dir():
            return (self.path / rel).read_bytes()
        if self._zip is not None:
            return self._zip.read(rel)
        return self._tar.extractfile(rel).read()

    def close(self) -> None:
        for h in (self._zip, self._tar):
            if h is not None:
                h.close()


def probe(src: str | Path) -> dict:
    """What is inside a folder/archive: family, member count, extension histogram, a few names."""
    s = _Src(src)
    try:
        names = s.names(_MEDIA)
    finally:
        s.close()
    exts: dict = {}
    for n in names:
        e = Path(n).suffix.lower()
        exts[e] = exts.get(e, 0) + 1
    fam = "audio" if sum(exts.get(e, 0) for e in AUDIO_EXTS) >= sum(
        exts.get(e, 0) for e in IMAGE_EXTS) else "image"
    kind = "dir" if Path(src).is_dir() else Path(src).suffix.lower().lstrip(".")
    return {"src": str(src), "kind": kind, "family": fam if names else "unknown",
            "n": len(names), "exts": dict(sorted(exts.items(), key=lambda kv: -kv[1])),
            "sample": names[:3]}


def _pick(names: list[str], n_max: Optional[int], seed: int) -> list[str]:
    if not n_max or len(names) <= n_max:
        return names
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(names), size=int(n_max), replace=False))
    return [names[i] for i in idx]


def _key(rel: str) -> str:
    return Path(rel).name


# ------------------------------------------------------------------ audio
def _load_audio(raw: bytes) -> tuple:
    """(mono float32 samples, sample_rate) via soundfile, falling back to stdlib wave."""
    try:
        import soundfile as sf

        w, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except Exception:
        import wave

        with wave.open(io.BytesIO(raw), "rb") as fh:
            sr, ch, n = fh.getframerate(), fh.getnchannels(), fh.getnframes()
            w = np.frombuffer(fh.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                w = w.reshape(-1, ch).mean(axis=1)
    w = np.asarray(w, dtype=np.float32)
    if w.ndim > 1:
        w = w.mean(axis=1)
    return w, int(sr)


def _frames(w: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """(n_frames, n_fft) strided view; pads short signals so at least one frame exists."""
    if len(w) < n_fft:
        w = np.pad(w, (0, n_fft - len(w)))
    n = 1 + (len(w) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    return w[idx]


def _audio_feats(w: np.ndarray, sr: int, n_fft: int = 512) -> list[float]:
    if len(w) == 0:
        return [0.0] * len(_AUDIO_COLS)
    hop = max(n_fft // 2, 1)
    spec = np.abs(np.fft.rfft(_frames(w, n_fft, hop) * np.hanning(n_fft), axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / max(sr, 1))
    edges = np.geomspace(max(freqs[1], 1.0), max(freqs[-1], 2.0), 13)
    band = np.stack([spec[:, (freqs >= edges[i]) & (freqs <= edges[i + 1])].mean(axis=1)
                     if ((freqs >= edges[i]) & (freqs <= edges[i + 1])).any()
                     else np.zeros(len(spec)) for i in range(12)], axis=1)
    logb = np.log1p(1e4 * band)
    cuts = np.linspace(0, len(w), 9).astype(int)
    prof = [float(np.sqrt(np.mean(w[cuts[i]:cuts[i + 1]] ** 2) + 1e-12)) for i in range(8)]
    return ([float(len(w) / max(sr, 1)), float(np.log1p(1e3 * np.mean(w ** 2))),
             float(np.sqrt(np.mean(w ** 2))), float(np.abs(w).max()),
             float(np.mean(np.signbit(w[1:]) != np.signbit(w[:-1])))]
            + prof + [float(x) for x in logb.mean(axis=0)] + [float(x) for x in logb.std(axis=0)])


def audio_frame(src: str | Path, n_max: Optional[int] = 4000, budget_s: float = 30.0,
                exts=AUDIO_EXTS, n_fft: int = 512, seed: int = 0) -> pd.DataFrame:
    """Per-clip spectral summary features (``key``/``rel`` + 37 cols); capped by n_max/budget_s."""
    t0, s = time.time(), _Src(src)
    rows, truncated, avail = [], False, 0
    try:
        names = s.names(exts)
        avail = len(names)
        for rel in _pick(names, n_max, seed):
            if rows and time.time() - t0 > budget_s:
                truncated = True
                break
            try:
                w, sr = _load_audio(s.read(rel))
                rows.append([_key(rel), rel] + _audio_feats(w, sr, n_fft))
            except Exception:
                continue
    finally:
        s.close()
    df = pd.DataFrame(rows, columns=["key", "rel"] + _AUDIO_COLS)
    df.attrs.update(truncated=truncated, n_available=avail, seconds=round(time.time() - t0, 2))
    return df


# ------------------------------------------------------------------ images
def _image_feats(raw: bytes, size: int = 8) -> list[float]:
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        rgb = im.convert("RGB")
        thumb = np.asarray(rgb.resize((size, size)), dtype=np.float32) / 255.0
        small = np.asarray(rgb.resize((4, 4)), dtype=np.float32) / 255.0
    gray = thumb.mean(axis=2).ravel()
    ch = thumb.reshape(-1, 3)
    return ([float(x) for x in gray]
            + [float(x) for x in ch.mean(axis=0)] + [float(x) for x in ch.std(axis=0)]
            + [float(x) for x in small.mean(axis=(0, 1))]
            + [float(x) for x in small.std(axis=(0, 1))]
            + [float(x) for x in small.ravel()[:12]]
            + [float(np.log1p(w)), float(np.log1p(h)), float(w / max(h, 1))])


def image_frame(src: str | Path, n_max: Optional[int] = 1200, budget_s: float = 30.0,
                exts=IMAGE_EXTS, size: int = 8, seed: int = 0) -> pd.DataFrame:
    """Per-image thumbnail/color-statistic features (``key``/``rel`` + 91 cols); capped like audio."""
    t0, s = time.time(), _Src(src)
    rows, truncated, avail = [], False, 0
    ncols = 0
    try:
        names = s.names(exts)
        avail = len(names)
        for rel in _pick(names, n_max, seed):
            if rows and time.time() - t0 > budget_s:
                truncated = True
                break
            try:
                f = _image_feats(s.read(rel), size)
            except Exception:
                continue
            ncols = ncols or len(f)
            rows.append([_key(rel), rel] + f)
    finally:
        s.close()
    cols = ["key", "rel"] + [f"px_{i}" for i in range(ncols)]
    df = pd.DataFrame(rows, columns=cols)
    df.attrs.update(truncated=truncated, n_available=avail, seconds=round(time.time() - t0, 2))
    return df


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m tools.media")
    ap.add_argument("src", help="image/audio directory or .zip/.tar")
    ap.add_argument("--frame", choices=["none", "audio", "image"], default="none")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--budget", type=float, default=20.0)
    a = ap.parse_args(argv)
    info = probe(a.src)
    print(f"[media] {info}")
    if a.frame != "none":
        fn = audio_frame if a.frame == "audio" else image_frame
        df = fn(a.src, n_max=a.n, budget_s=a.budget)
        print(f"[media] frame {df.shape} attrs={df.attrs}\n{df.head(3).to_string()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
