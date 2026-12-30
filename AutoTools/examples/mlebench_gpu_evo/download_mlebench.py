#!/usr/bin/env python3
"""Fast selective downloader for real prepared MLE-bench competitions (public + private).

Downloads:
  1. `xkcc/mle-bench-select` (867 MB) -> 7 prepared competitions (incl. lmsys-chatbot-arena,
     ventilator-pressure-prediction, whale-categorization-playground, tweet-sentiment-extraction).
  2. Selected competitions from `TIGER-Lab/mle-bench` (22 MLE-Bench Lite + spaceship-titanic)
     via parallel HTTP Range requests against the ZIP64 central directory — zero need to download
     the 86 GB siim-isic-melanoma archive.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

PART_SIZE = 21474836480  # 20 GiB per split part (data_part_aa .. data_part_ae)
PART_NAMES = ["data_part_aa", "data_part_ab", "data_part_ac", "data_part_ad", "data_part_ae", "data_part_af"]
PART_SIZES = [PART_SIZE, PART_SIZE, PART_SIZE, PART_SIZE, PART_SIZE, 4858287276]
TIGER_BASE = "https://huggingface.co/datasets/TIGER-Lab/mle-bench/resolve/main"
CD_OFF_ABS = 112166657872
CD_SIZE = 65811706

XKCC_URL = "https://huggingface.co/datasets/xkcc/mle-bench-select/resolve/main/data.zip"
XKCC_SIZE = 867446686

# Core 18 Lite+spaceship competitions (~5.2 GB total) + 3 larger medical/vision competitions (~20 GB)
TIGER_CORE_18 = [
    "spaceship-titanic",
    "spooky-author-identification",
    "detecting-insults-in-social-commentary",
    "random-acts-of-pizza",
    "nomad2018-predict-transparent-conductors",
    "aerial-cactus-identification",
    "leaf-classification",
    "jigsaw-toxic-comment-classification-challenge",
    "tabular-playground-series-dec-2021",
    "tabular-playground-series-may-2022",
    "the-icml-2013-whale-challenge-right-whale-redux",
    "mlsp-2013-birds",
    "text-normalization-challenge-english-language",
    "dog-breed-identification",
    "plant-pathology-2020-fgvc7",
    "text-normalization-challenge-russian-language",
    "dogs-vs-cats-redux-kernels-edition",
    "new-york-city-taxi-fare-prediction",
]

TIGER_HEAVY_3 = [
    "histopathologic-cancer-detection",
    "ranzcr-clip-catheter-line-classification",
    "aptos2019-blindness-detection",
]


def _http_range(url: str, start: int, end: int, retries: int = 5) -> bytes:
    """Fetch inclusive byte range [start, end] with retries."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                if len(data) == (end - start + 1):
                    return data
        except Exception as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"Range fetch failed {url} [{start}-{end}]: {exc}") from exc
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _read_virtual_range(abs_start: int, abs_end: int) -> bytes:
    """Read inclusive virtual range [abs_start, abs_end] across TIGER-Lab split parts."""
    out = bytearray()
    cur = abs_start
    while cur <= abs_end:
        pidx = cur // PART_SIZE
        if pidx >= len(PART_NAMES):
            raise ValueError(f"Offset {cur} beyond archive")
        p_base = pidx * PART_SIZE
        p_max = p_base + PART_SIZES[pidx] - 1
        seg_end = min(abs_end, p_max)
        url = f"{TIGER_BASE}/{PART_NAMES[pidx]}"
        out.extend(_http_range(url, cur - p_base, seg_end - p_base))
        cur = seg_end + 1
    return bytes(out)


def load_tiger_cd(cache_path: Path) -> bytes:
    if cache_path.is_file() and cache_path.stat().st_size == CD_SIZE:
        return cache_path.read_bytes()
    print(f"Downloading TIGER-Lab ZIP64 central directory ({CD_SIZE / 1e6:.1f} MB)...", flush=True)
    n_chunks = 8
    chunk = (CD_SIZE + n_chunks - 1) // n_chunks
    off0 = CD_OFF_ABS - 5 * PART_SIZE
    url = f"{TIGER_BASE}/data_part_af"

    def _fetch(i: int) -> tuple[int, bytes]:
        s = off0 + i * chunk
        e = min(off0 + CD_SIZE - 1, s + chunk - 1)
        return i, _http_range(url, s, e)

    parts: list[bytes | None] = [None] * n_chunks
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_chunks) as ex:
        for i, buf in ex.map(_fetch, range(n_chunks)):
            parts[i] = buf
    cd = b"".join(parts)  # type: ignore[arg-type]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(cd)
    return cd


def parse_tiger_entries(cd: bytes, target_comps: set[str]) -> dict[str, list[dict[str, Any]]]:
    pos = 0
    by_comp: dict[str, list[dict[str, Any]]] = {c: [] for c in target_comps}
    while pos < len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_sz, uncomp_sz, nlen, xlen, clen = struct.unpack_from("<IIHHH", cd, pos + 20)
        lh_off = struct.unpack_from("<I", cd, pos + 42)[0]
        extra = cd[pos + 46 + nlen : pos + 46 + nlen + xlen]
        if comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF or lh_off == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                hid, hsz = struct.unpack_from("<HH", extra, ep)
                if hid == 1:
                    vals = struct.unpack_from(f"<{hsz // 8}Q", extra, ep + 4)
                    idx = 0
                    if uncomp_sz == 0xFFFFFFFF and idx < len(vals):
                        uncomp_sz = vals[idx]
                        idx += 1
                    if comp_sz == 0xFFFFFFFF and idx < len(vals):
                        comp_sz = vals[idx]
                        idx += 1
                    if lh_off == 0xFFFFFFFF and idx < len(vals):
                        lh_off = vals[idx]
                        idx += 1
                    break
                ep += 4 + hsz
        name = cd[pos + 46 : pos + 46 + nlen].decode("utf-8", "replace")
        pos += 46 + nlen + xlen + clen

        if name.endswith("/") or name.startswith("__MACOSX") or "/.DS_Store" in name:
            continue
        ps = name.strip("/").split("/")
        if len(ps) >= 3 and ps[0] == "data" and ps[1] in target_comps:
            by_comp[ps[1]].append(
                {
                    "name": name,
                    "rel": "/".join(ps[1:]),  # <comp>/prepared/...
                    "method": method,
                    "comp_sz": comp_sz,
                    "uncomp_sz": uncomp_sz,
                    "lh_off": lh_off,
                }
            )
    return by_comp


def extract_competition_from_tiger(
    comp: str,
    entries: list[dict[str, Any]],
    out_root: Path,
    workers: int = 8,
) -> None:
    marker = out_root / comp / ".download_ok"
    if marker.is_file():
        print(f"[SKIP] {comp} already extracted.", flush=True)
        return
    if not entries:
        print(f"[WARN] {comp} has 0 entries in CD.", flush=True)
        return

    entries.sort(key=lambda e: e["lh_off"])
    total_mb = sum(e["comp_sz"] for e in entries) / 1e6
    print(f"[TIGER] Extracting {comp}: {len(entries)} files ({total_mb:.1f} MB compressed)...", flush=True)
    t0 = time.time()

    # Merge contiguous entries into spans <= 24 MB (gap <= 128 KB) for super-fast batched HTTP ranges
    MAX_SPAN = 24 * 1024 * 1024
    MAX_GAP = 128 * 1024
    spans: list[tuple[int, int, list[dict[str, Any]]]] = []
    for e in entries:
        est_end = e["lh_off"] + 30 + len(e["name"].encode("utf-8")) + 128 + e["comp_sz"]
        if not spans:
            spans.append((e["lh_off"], est_end, [e]))
            continue
        s0, s1, lst = spans[-1]
        if e["lh_off"] - s1 <= MAX_GAP and (est_end - s0) <= MAX_SPAN:
            spans[-1] = (s0, max(s1, est_end), lst)
            lst.append(e)
        else:
            spans.append((e["lh_off"], est_end, [e]))

    def _process_span(span: tuple[int, int, list[dict[str, Any]]]) -> int:
        s0, s1, lst = span
        # Ensure we cover the exact local header + extra field of the last entry
        last = lst[-1]
        req_end = min(5 * PART_SIZE + PART_SIZES[-1] - 1, max(s1, last["lh_off"] + 256 + len(last["name"].encode()) + last["comp_sz"]))
        buf = _read_virtual_range(s0, req_end)
        written = 0
        for e in lst:
            rel_off = e["lh_off"] - s0
            if buf[rel_off : rel_off + 4] != b"PK\x03\x04":
                # Fallback exact fetch for this single entry
                hdr = _read_virtual_range(e["lh_off"], e["lh_off"] + 29)
                nlen, xlen = struct.unpack_from("<HH", hdr, 26)
                d_start = e["lh_off"] + 30 + nlen + xlen
                comp_data = _read_virtual_range(d_start, d_start + e["comp_sz"] - 1) if e["comp_sz"] > 0 else b""
            else:
                nlen, xlen = struct.unpack_from("<HH", buf, rel_off + 26)
                d_off = rel_off + 30 + nlen + xlen
                if d_off + e["comp_sz"] > len(buf):
                    d_start = e["lh_off"] + 30 + nlen + xlen
                    comp_data = _read_virtual_range(d_start, d_start + e["comp_sz"] - 1) if e["comp_sz"] > 0 else b""
                else:
                    comp_data = buf[d_off : d_off + e["comp_sz"]]
            if e["method"] == 0:
                raw = comp_data
            elif e["method"] == 8:
                raw = zlib.decompress(comp_data, -zlib.MAX_WBITS)
            else:
                raise RuntimeError(f"Unsupported ZIP method {e['method']} for {e['name']}")
            dst = out_root / e["rel"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
            written += 1
        return written

    done_files = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_span, sp) for sp in spans]
        for fut in concurrent.futures.as_completed(futs):
            done_files += fut.result()

    marker.write_text(f"ok files={done_files} elapsed={time.time() - t0:.1f}s\n", encoding="utf-8")
    print(f"[TIGER] Done {comp}: {done_files} files in {time.time() - t0:.1f}s ({total_mb / max(0.1, time.time() - t0):.1f} MB/s)", flush=True)


def download_xkcc_select(out_root: Path, workers: int = 8) -> None:
    target_new = [
        "lmsys-chatbot-arena",
        "tweet-sentiment-extraction",
        "ventilator-pressure-prediction",
        "whale-categorization-playground",
        "leaf-classification",
        "mlsp-2013-birds",
        "text-normalization-challenge-english-language",
    ]
    if all((out_root / c / ".download_ok").is_file() for c in target_new[:4]):
        print("[SKIP] xkcc/mle-bench-select already extracted.", flush=True)
        return

    zip_path = out_root / "_xkcc_select.zip"
    if not (zip_path.is_file() and zip_path.stat().st_size == XKCC_SIZE):
        print(f"[XKCC] Downloading xkcc/mle-bench-select ({XKCC_SIZE / 1e6:.1f} MB) with {workers} threads...", flush=True)
        t0 = time.time()
        chunk = 16 * 1024 * 1024
        ranges = [(s, min(XKCC_SIZE - 1, s + chunk - 1)) for s in range(0, XKCC_SIZE, chunk)]
        tmp_zip = out_root / "_xkcc_select.zip.part"
        with open(tmp_zip, "wb") as f:
            f.truncate(XKCC_SIZE)

        def _dl(idx_rng: tuple[int, tuple[int, int]]) -> int:
            _, (s, e) = idx_rng
            data = _http_range(XKCC_URL, s, e)
            with open(tmp_zip, "r+b") as fh:
                fh.seek(s)
                fh.write(data)
            return len(data)

        got = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for n in ex.map(_dl, enumerate(ranges)):
                got += n
        os.replace(tmp_zip, zip_path)
        dt = time.time() - t0
        print(f"[XKCC] Downloaded {got / 1e6:.1f} MB in {dt:.1f}s ({got / 1e6 / max(0.1, dt):.1f} MB/s)", flush=True)

    print("[XKCC] Unpacking competitions...", flush=True)
    counts: dict[str, int] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or name.startswith("__MACOSX") or name.endswith(".DS_Store"):
                continue
            ps = name.strip("/").split("/")
            if len(ps) < 3 or ps[0] != "data":
                continue
            comp = ps[1]
            if (out_root / comp / ".download_ok").is_file():
                continue
            dst = out_root / "/".join(ps[1:])
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            counts[comp] = counts.get(comp, 0) + 1
    for comp, cnt in counts.items():
        (out_root / comp / ".download_ok").write_text(f"ok xkcc files={cnt}\n", encoding="utf-8")
        print(f"[XKCC] Extracted {comp}: {cnt} files", flush=True)
    zip_path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/mlebench_data", help="Destination directory for prepared MLE-bench competitions.")
    ap.add_argument("--include-heavy", action="store_true", help="Also download the 3 large CV/medical competitions (~20 GB).")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", help="Optional explicit list of TIGER competitions to extract.")
    args = ap.parse_args()

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    download_xkcc_select(out_root, workers=args.workers)

    comps = list(args.only) if args.only else list(TIGER_CORE_18)
    if args.include_heavy and not args.only:
        comps.extend(TIGER_HEAVY_3)

    # Skip any already downloaded from xkcc
    todo = [c for c in comps if not (out_root / c / ".download_ok").is_file()]
    if todo:
        cd = load_tiger_cd(Path("/tmp/tiger_mlebench_cd.bin"))
        by_comp = parse_tiger_entries(cd, set(todo))
        for c in todo:
            extract_competition_from_tiger(c, by_comp.get(c, []), out_root, workers=args.workers)

    print("\n=== SUMMARY OF PREPARED MLE-BENCH COMPETITIONS ===", flush=True)
    for d in sorted(out_root.iterdir()):
        if d.is_dir() and (d / "prepared").is_dir():
            pub = d / "prepared" / "public"
            priv = d / "prepared" / "private"
            n_pub = sum(1 for _ in pub.rglob("*") if _.is_file()) if pub.is_dir() else 0
            n_priv = sum(1 for _ in priv.rglob("*") if _.is_file()) if priv.is_dir() else 0
            print(f"  {d.name:52s} pub={n_pub:7d}  priv={n_priv:3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
