#!/usr/bin/env python3
"""display_probe.py - measure an MJPEG stream without a browser.

Reads GET /stream (multipart/x-mixed-replace), parses every part, and reports:

  * achieved fps (inter-frame intervals of the received parts),
  * latency = client_recv_wall_ns - X-Frame-Ts, where X-Frame-Ts is the Unix
    epoch nanosecond timestamp stamped when the panorama entered MjpegSink
    (so it covers encode wait + JPEG encode + socket + client read),
  * P50 / P95 / max latency, seq gaps (frames skipped by the server/client),
  * JPEG size and structural sanity (SOI/EOI, Content-Length match).

Only the Python standard library is used; no camera, browser or OpenCV needed.

Examples:
    python3 tools/display_probe.py --duration 10
    python3 tools/display_probe.py --url http://127.0.0.1:8080/stream --max-p95-ms 200
    python3 tools/display_probe.py --duration 30 --json /tmp/probe.json
"""
from __future__ import annotations

import argparse
import json
import socket
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BOUNDARY = b"--frame"
JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = p * (len(ordered) - 1)
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    frac = index - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def open_stream(url: str, timeout: float):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", ""):
        raise ValueError(f"unsupported scheme {parsed.scheme!r}; use http://")
    if not parsed.hostname:
        raise ValueError("URL needs a host, e.g. http://127.0.0.1:8080/stream")
    request = urllib.request.Request(url, headers={"User-Agent": "hikquad-display-probe/1.0"})
    response = urllib.request.urlopen(request, timeout=timeout)
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status} for {url}")
    content_type = response.headers.get("Content-Type", "")
    if "multipart/x-mixed-replace" not in content_type:
        raise RuntimeError(f"not an MJPEG stream: Content-Type={content_type!r}")
    return response, content_type


def parse_boundary(content_type: str) -> bytes:
    for part in content_type.split(";"):
        key, _, value = part.strip().partition("=")
        if key.lower() == "boundary" and value:
            return b"--" + value.strip().strip('"').encode()
    return BOUNDARY


def find(haystack: bytes, needle: bytes, start: int = 0) -> int:
    return haystack.find(needle, start)


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure an MJPEG display stream")
    ap.add_argument("--url", default="http://127.0.0.1:8080/stream")
    ap.add_argument("--duration", type=float, default=10.0,
                    help="seconds to measure after the warmup frames (default 10)")
    ap.add_argument("--warmup-frames", type=int, default=5,
                    help="received parts excluded from the statistics (default 5)")
    ap.add_argument("--read-timeout", type=float, default=10.0)
    ap.add_argument("--max-p95-ms", type=float, default=0.0,
                    help="fail (exit 3) when latency P95 exceeds this; 0 disables")
    ap.add_argument("--min-fps", type=float, default=0.0,
                    help="fail (exit 4) when measured fps is below this")
    ap.add_argument("--json", default="",
                    help="write the summary as JSON to this path")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    try:
        response, content_type = open_stream(args.url, args.read_timeout)
    except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
        print(f"probe: cannot open {args.url}: {exc}", file=sys.stderr)
        return 2

    boundary = parse_boundary(content_type)
    # read1() returns as soon as some bytes are available. Plain read(n) on a
    # BufferedReader blocks until n bytes arrive, which would delay a frame's
    # tail by one frame interval and inflate the measured latency.
    read_some = getattr(response, "read1", response.read)
    buffer = b""
    latencies: list[float] = []
    recv_ns: list[int] = []
    jpeg_sizes: list[int] = []
    seqs: list[int] = []
    gaps = 0
    bad_jpeg = 0
    total_parts = 0
    started = None
    last_report = 0.0
    stop_at = None

    print(f"probe: {args.url}")
    print(f"probe: boundary={boundary.decode(errors='replace')} "
          f"duration={args.duration:g}s warmup={args.warmup_frames} frames")

    try:
        while True:
            now = time.time()
            if stop_at is None and started is not None and now - started >= args.duration:
                break
            try:
                chunk = read_some(65536)
            except socket.timeout:
                print("probe: read timeout", file=sys.stderr)
                break
            if not chunk:
                print("probe: stream closed by server", file=sys.stderr)
                break
            buffer += chunk

            while True:
                begin = find(buffer, boundary)
                if begin < 0:
                    if len(buffer) > 8192:
                        buffer = buffer[-8192:]
                    break
                if begin > 0:
                    buffer = buffer[begin:]
                head_end = find(buffer, b"\r\n\r\n")
                if head_end < 0:
                    if len(buffer) > 65536:
                        buffer = buffer[-4096:]
                    break
                head = buffer[:head_end].decode("latin-1")
                headers = {}
                for line in head.split("\r\n")[1:]:
                    key, _, value = line.partition(":")
                    if value:
                        headers[key.strip().lower()] = value.strip()
                try:
                    length = int(headers.get("content-length", ""))
                except ValueError:
                    length = -1
                body_start = head_end + 4
                if length <= 0 or len(buffer) < body_start + length + 2:
                    break
                jpeg = buffer[body_start:body_start + length]
                recv = time.time_ns()
                rest = buffer[body_start + length:body_start + length + 2]
                buffer = buffer[body_start + length + (2 if rest == b"\r\n" else 0):]
                total_parts += 1

                frame_ts = headers.get("x-frame-ts", "")
                frame_seq = headers.get("x-frame-seq", "")
                try:
                    ts_ns = int(frame_ts)
                except ValueError:
                    ts_ns = 0
                try:
                    seq = int(frame_seq)
                except ValueError:
                    seq = -1

                if not (jpeg[:2] == JPEG_SOI and jpeg[-2:] == JPEG_EOI):
                    bad_jpeg += 1
                if total_parts <= args.warmup_frames:
                    continue
                if started is None:
                    started = time.time()
                    last_report = started
                if ts_ns > 0:
                    latencies.append((recv - ts_ns) / 1e6)
                recv_ns.append(recv)
                jpeg_sizes.append(len(jpeg))
                if seq >= 0:
                    if seqs and seq > seqs[-1] + 1:
                        gaps += seq - seqs[-1] - 1
                    seqs.append(seq)

                wall = time.time()
                if args.verbose and wall - last_report >= 1.0:
                    last_report = wall
                    sample = latencies[-min(len(latencies), 100):]
                    print(f"  t={wall - started:5.1f}s frames={len(latencies)} "
                          f"fps={len(latencies) / max(1e-9, wall - started):5.1f} "
                          f"p95={percentile(sample, 0.95):6.1f}ms "
                          f"size={statistics.mean(jpeg_sizes) / 1024:6.1f}KiB")
    finally:
        response.close()

    frames = len(latencies)
    elapsed = (recv_ns[-1] - recv_ns[0]) / 1e9 if len(recv_ns) >= 2 else 0.0
    fps = (frames - 1) / elapsed if elapsed > 0 and frames >= 2 else 0.0
    summary = {
        "url": args.url,
        "parts_received": total_parts,
        "frames_measured": frames,
        "duration_s": round(elapsed, 3),
        "fps": round(fps, 2),
        "latency_ms": {
            "p50": round(percentile(latencies, 0.50), 2) if latencies else None,
            "p95": round(percentile(latencies, 0.95), 2) if latencies else None,
            "p99": round(percentile(latencies, 0.99), 2) if latencies else None,
            "max": round(max(latencies), 2) if latencies else None,
            "min": round(min(latencies), 2) if latencies else None,
        },
        "jpeg_kib": {
            "mean": round(statistics.mean(jpeg_sizes) / 1024, 1) if jpeg_sizes else None,
            "min": round(min(jpeg_sizes) / 1024, 1) if jpeg_sizes else None,
            "max": round(max(jpeg_sizes) / 1024, 1) if jpeg_sizes else None,
        },
        "seq_first": seqs[0] if seqs else None,
        "seq_last": seqs[-1] if seqs else None,
        "seq_gaps": gaps,
        "corrupt_jpeg": bad_jpeg,
    }

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")

    if frames == 0:
        print("probe: no measured frames (warmup too large or stream empty)", file=sys.stderr)
        return 2

    print()
    print(f"frames      : {frames} in {elapsed:.2f}s  (received {total_parts}, "
          f"warmup {args.warmup_frames})")
    print(f"fps         : {fps:.2f}")
    lat = summary["latency_ms"]
    print(f"latency ms  : p50 {lat['p50']:.1f}  p95 {lat['p95']:.1f}  "
          f"p99 {lat['p99']:.1f}  min {lat['min']:.1f}  max {lat['max']:.1f}")
    size = summary["jpeg_kib"]
    print(f"jpeg KiB    : mean {size['mean']:.1f}  min {size['min']:.1f}  max {size['max']:.1f}")
    print(f"seq         : {summary['seq_first']}..{summary['seq_last']}  gaps {gaps}")
    print(f"corrupt     : {bad_jpeg}")

    if args.max_p95_ms > 0 and lat["p95"] is not None and lat["p95"] > args.max_p95_ms:
        print(f"probe: FAIL latency p95 {lat['p95']:.1f}ms > {args.max_p95_ms:.0f}ms",
              file=sys.stderr)
        return 3
    if args.min_fps > 0 and fps < args.min_fps:
        print(f"probe: FAIL fps {fps:.2f} < {args.min_fps:.2f}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
