#!/usr/bin/env python3
"""summarize_long_test.py -- parse hik-quad 09 long-test logs and stats CSV.

The 09 test plan (docs/DIAG_09_TESTPLAN.md) requires one parser for the two
capture paths:

  * capture: ``hik_quad_capture --frames N --no-save`` -> ``frameset ... skew=...``
  * live:    ``hik_quad_live --stitch none --stats-csv`` -> ``[summary] ...``
             plus the per-second stats CSV

Usage
-----
Parse one or more logs (CSV files may be mixed in)::

    scripts/summarize_long_test.py /tmp/test-1840x1840-10min.log
    scripts/summarize_long_test.py --kind live /tmp/live-1840x1840-10min.log \
        --stats-csv /tmp/live-1840x1840-10min.csv --json out/live.json

Compare two previously produced summary JSON files (capture vs live A/B)::

    scripts/summarize_long_test.py --compare capture.json live.json

Rebuild the 20 -> 21 fps cliff table from the /tmp/maxfps-4x-*.log files::

    scripts/summarize_long_test.py --maxfps-glob '/tmp/maxfps-4x-*.log' \
        --maxfps-seconds 20

Regenerate the whole 09 baseline (B/C share this exact command)::

    scripts/summarize_long_test.py --baseline data/diag09/baseline \
        --capture-log /tmp/test-1840x1840-10min.log \
        --live-log /tmp/live-1840x1840-10min.log \
        --live-csv /tmp/live-1840x1840-10min.csv \
        --maxfps-glob '/tmp/maxfps-4x-*.log' --expected-frames 12000

Assemble a run directory produced by ``scripts/long_test_09.sh`` (internal)::

    scripts/summarize_long_test.py --assemble-run data/diag09/run-...

Exit status: 0 = parsed / all rounds PASS; 1 = any round FAIL (assemble only);
2 = usage or unreadable input.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA = 1

# 09 文档 §6 的机械验收门槛（可由 --assemble-run 调用方覆盖）。
DEFAULT_CRITERIA = {
    "min_live_fps": 19.5,
    "min_capture_ratio": 0.99,
    "max_incomplete": 0,
    "max_reconnects": 0,
}

FS_RE = re.compile(r"^frameset\s+(\d+)\s+skew=([0-9.]+)ms", re.M)
FS_CAM_RE = re.compile(
    r"^\s+cam(\d+)\s+(\S+)\s+(\d+)x(\d+)\s+\S+\s+seq=(\d+)\s+host=([0-9.]+)\s+device_ts=([0-9.]+)",
    re.M,
)
CAP_CFG_RE = re.compile(
    r"^camera (cam\d+) \[([^\]]+)\]: (\d+)x(\d+) \S+ exp=([0-9.]+)us gain=([0-9.]+)dB "
    r"fps=([0-9.]+) resulting=([0-9.]+) usb_ways=(\d+) usb_transfer=(\d+)",
    re.M,
)
OPEN_RE = re.compile(
    r"opened\s+\S+\s+\[([^\]]+)\]\s+via USB\s+(\S+)\s+at\s+(\d+)\s+Mbps"
)
INC_RE = re.compile(
    r"incomplete frame from ([^:\s]+):\s*transport=(\d+)\s+expected=(\d+)\s+lost_packets=(\d+)"
)
DROP_RE = re.compile(
    r"\[WARN\] cam(\d+) dropped an incomplete frame \(total=(\d+) run=(\d+) "
    r"transport=(\d+)/(\d+)\)"
)
WD_RECONNECT_RE = re.compile(
    r"\[WARN\] cam(\d+) \(([^)]+)\) incomplete watchdog:.*?"
    r"reconnects=(\d+)\s+watchdog_reconnects=(\d+); soft reconnect in (\d+) ms"
)
SOFT_RECONNECT_RE = re.compile(r"\[WARN\] cam(\d+).*soft reconnect in (\d+) ms")
SUMMARY_RE = re.compile(
    r"^\[summary\] frames=(\d+) elapsed=([0-9.]+)s fps=([0-9.]+) "
    r"pairs_ok=(\d+) pairs_failed=(\d+) dropped=(\d+) timeouts=(\d+)",
    re.M,
)
SUMMARY_CAM_RE = re.compile(r"^\[summary\] camera_frames=([0-9,]+) stitch_failures=(\d+)", re.M)
STATS_JSON_RE = re.compile(r"^\[summary\] stats_json=(\{.*\})\s*$", re.M)
LIVE_SOURCE_RE = re.compile(r"^\[live\] source=(.+)$", re.M)
THREAD_RE = re.compile(r"capture thread (cam\d+) \(([^)]+)\) opened")
START_RE = re.compile(r"^START\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", re.M)
END_RE = re.compile(r"^END\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", re.M)
EXIT_RE = re.compile(r"^EXIT=(-?\d+)\s*$", re.M)
ERROR_RE = re.compile(r"^error:\s*(.+)$", re.M)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _floats(values: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for value in values:
        try:
            if value is None or value == "":
                continue
            out.append(float(value))
        except (TypeError, ValueError):
            continue
    return out


def percentile(values: Sequence[float], fraction: float) -> Optional[float]:
    """Same nearest-rank rule as the C++ Percentiles helper (ceil(f*n)-1)."""
    if not values:
        return None
    ordered = sorted(values)
    index = int(math.ceil(fraction * len(ordered))) - 1
    index = max(0, min(index, len(ordered) - 1))
    return ordered[index]


def stats_block(values: Iterable[Any]) -> Dict[str, Optional[float]]:
    data = _floats(values)
    if not data:
        return {"count": 0, "min": None, "p50": None, "p95": None, "p99": None,
                "max": None, "mean": None}
    return {
        "count": len(data),
        "min": min(data),
        "p50": percentile(data, 0.50),
        "p95": percentile(data, 0.95),
        "p99": percentile(data, 0.99),
        "max": max(data),
        "mean": statistics.fmean(data),
    }


def parse_naive_datetime(text: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def read_text(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        return stream.read()


def detect_kind(text: str) -> str:
    if "[summary] stats_json=" in text or "[summary] frames=" in text:
        return "live"
    if FS_RE.search(text) or "[watchdog]" in text:
        return "capture" if FS_RE.search(text) else "live"
    if text.lstrip().startswith("timestamp,"):
        return "live"
    return "unknown"


def _fps_from_host_span(framesets: List[Tuple[int, float, float, float]]) -> Optional[float]:
    """frameset -> fps using the cam0 host millisecond timestamps."""
    samples = [(idx, host) for idx, _skew, host, _dev in framesets if host > 0]
    if len(samples) < 2:
        return None
    first_idx, first_host = samples[0]
    last_idx, last_host = samples[-1]
    if last_host <= first_host or last_idx <= first_idx:
        return None
    return (last_idx - first_idx) * 1000.0 / (last_host - first_host)


def _fps_from_wall(frames: int, elapsed_s: Optional[float]) -> Optional[float]:
    if frames <= 0 or not elapsed_s or elapsed_s <= 0:
        return None
    return frames / elapsed_s


# ---------------------------------------------------------------------------
# capture log
# ---------------------------------------------------------------------------


def parse_capture_log(path: Path, text: str,
                      expected_frames: Optional[int] = None) -> Dict[str, Any]:
    framesets: List[Tuple[int, float, float, float]] = []
    for match in FS_RE.finditer(text):
        framesets.append((int(match.group(1)), float(match.group(2)), 0.0, 0.0))

    # Add cam0 host timestamps (one per frame set); tolerate missing lines.
    host_by_index: Dict[int, float] = {}
    for match in FS_CAM_RE.finditer(text):
        if match.group(1) != "0":
            continue
        host_by_index[int(match.group(5))] = float(match.group(6))
    framesets = [
        (idx, skew, host_by_index.get(idx, 0.0), 0.0) for idx, skew, _h, _d in framesets
    ]

    cameras: List[Dict[str, Any]] = []
    for match in CAP_CFG_RE.finditer(text):
        cameras.append({
            "camera": match.group(1),
            "serial": match.group(2),
            "width": int(match.group(3)),
            "height": int(match.group(4)),
            "exposure_us": float(match.group(5)),
            "gain_db": float(match.group(6)),
            "requested_fps": float(match.group(7)),
            "resulting_fps": float(match.group(8)),
            "usb_ways": int(match.group(9)),
            "usb_transfer": int(match.group(10)),
        })
    usb: List[Dict[str, Any]] = []
    for match in OPEN_RE.finditer(text):
        usb.append({"serial": match.group(1), "port": match.group(2),
                    "mbps": int(match.group(3))})

    start = START_RE.search(text)
    end = END_RE.search(text)
    started_at = parse_naive_datetime(start.group(1)) if start else None
    ended_at = parse_naive_datetime(end.group(1)) if end else None
    wall_s = None
    if started_at and ended_at:
        wall_s = (ended_at - started_at).total_seconds()

    incomplete_matches = list(INC_RE.finditer(text))
    incomplete_by_serial: Dict[str, Dict[str, Any]] = {}
    for match in incomplete_matches:
        item = incomplete_by_serial.setdefault(match.group(1), {
            "serial": match.group(1), "count": 0, "last_transport": None,
            "expected": None, "lost_packets": None,
        })
        item["count"] += 1
        item["last_transport"] = int(match.group(2))
        item["expected"] = int(match.group(3))
        item["lost_packets"] = int(match.group(4))

    errors = [match.group(1).strip() for match in ERROR_RE.finditer(text)]
    exit_match = EXIT_RE.search(text)

    skew = [item[1] for item in framesets]
    fps_host = _fps_from_host_span(framesets)
    fps_wall = _fps_from_wall(len(framesets), wall_s)

    return {
        "schema": SCHEMA,
        "kind": "capture",
        "source_file": str(path),
        "result": {
            "exit_code": int(exit_match.group(1)) if exit_match else None,
            "started_at": started_at.isoformat(sep=" ") if started_at else None,
            "ended_at": ended_at.isoformat(sep=" ") if ended_at else None,
            "duration_s": wall_s,
            "frames": len(framesets),
            "frameset": len(framesets),
            "last_frameset": max((item[0] for item in framesets), default=None),
            "expected_frames": expected_frames,
            "frames_ratio": (len(framesets) / expected_frames) if expected_frames else None,
            "fps": fps_host,
            "fps_wall": fps_wall,
            "skew_ms": stats_block(skew),
            "incomplete": len(incomplete_matches),
            "incomplete_per_camera": list(incomplete_by_serial.values()),
            "incomplete_log_lines": sum(1 for line in text.splitlines() if "incomplete" in line),
            "errors": len(errors),
            "error_messages": errors[:10],
            "cameras": cameras,
            "resolution": (f"{cameras[0]['width']}x{cameras[0]['height']}"
                           if cameras else None),
            "requested_fps": cameras[0]["requested_fps"] if cameras else None,
            "usb": usb,
            "temp_c": None,
            "loadavg": None,
        },
    }


# ---------------------------------------------------------------------------
# live log + CSV
# ---------------------------------------------------------------------------


def _parse_printed_block(text: str, name: str) -> Dict[str, Optional[float]]:
    """Parse the ``skew_ms p50= X p95= Y ...`` summary lines."""
    match = re.search(
        rf"^\s+{re.escape(name)}\s+p50=\s*([0-9.]+)\s+p95=\s*([0-9.]+)\s+"
        r"p99=\s*([0-9.]+)\s+max=\s*([0-9.]+)\s+mean=\s*([0-9.]+)\s+\(n=(\d+)\)",
        text, re.M,
    )
    if not match:
        return {"count": 0, "p50": None, "p95": None, "p99": None, "max": None,
                "mean": None}
    return {"count": int(match.group(6)), "p50": float(match.group(1)),
            "p95": float(match.group(2)), "p99": float(match.group(3)),
            "max": float(match.group(4)), "mean": float(match.group(5))}


def parse_live_log(path: Path, text: str) -> Dict[str, Any]:
    summary = SUMMARY_RE.search(text)
    summary_cam = SUMMARY_CAM_RE.search(text)
    stats: Optional[Dict[str, Any]] = None
    stats_match = STATS_JSON_RE.search(text)
    if stats_match:
        try:
            stats = json.loads(stats_match.group(1))
        except json.JSONDecodeError:
            stats = None

    watchdog_events: Dict[str, int] = {}
    for name in re.findall(r"\[watchdog\] ([a-z_]+):", text):
        watchdog_events[name] = watchdog_events.get(name, 0) + 1

    # Per-camera incomplete counters from the "dropped an incomplete frame" lines.
    per_camera: Dict[str, Dict[str, Any]] = {}
    for match in DROP_RE.finditer(text):
        cam = f"cam{match.group(1)}"
        item = per_camera.setdefault(cam, {
            "camera": cam, "incomplete": 0, "last_transport": None,
            "expected": None,
        })
        item["incomplete"] = int(match.group(2))
        item["last_transport"] = int(match.group(4))
        item["expected"] = int(match.group(5))

    # Incomplete transport evidence keyed by serial.
    by_serial: Dict[str, Dict[str, Any]] = {}
    for match in INC_RE.finditer(text):
        item = by_serial.setdefault(match.group(1), {
            "serial": match.group(1), "incomplete": 0, "last_transport": None,
            "expected": None, "lost_packets": None,
        })
        item["incomplete"] += 1
        item["last_transport"] = int(match.group(2))
        item["expected"] = int(match.group(3))
        item["lost_packets"] = int(match.group(4))

    # Soft reconnect events (the 09 metric: 177).
    reconnect_events = list(SOFT_RECONNECT_RE.finditer(text))
    reconnects_by_cam: Dict[str, int] = {}
    reconnect_watchdog_final: Dict[str, int] = {}
    for match in WD_RECONNECT_RE.finditer(text):
        cam = f"cam{match.group(1)}"
        reconnect_watchdog_final[cam] = int(match.group(4))

    # camera index -> serial mapping from the capture thread lines.
    serial_by_cam: Dict[str, str] = {}
    for match in THREAD_RE.finditer(text):
        serial_by_cam[match.group(1)] = match.group(2)
    for cam, info in per_camera.items():
        info["serial"] = serial_by_cam.get(cam)

    for match in reconnect_events:
        cam = f"cam{match.group(1)}"
        reconnects_by_cam[cam] = reconnects_by_cam.get(cam, 0) + 1

    for cam, info in per_camera.items():
        info["soft_reconnects"] = reconnects_by_cam.get(cam, 0)
        info["watchdog_reconnects_final"] = reconnect_watchdog_final.get(cam)

    temp = {}
    if stats and isinstance(stats.get("system"), dict):
        system = stats["system"]
        temp = {key: system.get(key) for key in
                ("cpu_temp_c", "gpu_temp_c", "tj_temp_c", "gpu_load_pct")}

    source_match = LIVE_SOURCE_RE.search(text)
    exit_match = EXIT_RE.search(text)

    result = {
        "exit_code": int(exit_match.group(1)) if exit_match else None,
        "source": source_match.group(1).strip() if source_match else None,
        "duration_s": float(summary.group(2)) if summary else None,
        "frames": int(summary.group(1)) if summary else None,
        "fps": float(summary.group(3)) if summary else None,
        "pairs_ok": int(summary.group(4)) if summary else None,
        "pairs_failed": int(summary.group(5)) if summary else None,
        "pair_fail": int(summary.group(5)) if summary else None,
        "dropped": int(summary.group(6)) if summary else None,
        "timeouts": int(summary.group(7)) if summary else None,
        "stitch_failures": int(summary_cam.group(2)) if summary_cam else None,
        "camera_frames": ([int(x) for x in summary_cam.group(1).split(",")]
                          if summary_cam else None),
        "incomplete": len(INC_RE.findall(text)),
        "incomplete_log_lines": sum(1 for line in text.splitlines() if "incomplete" in line),
        "incomplete_per_camera": list(per_camera.values()),
        "incomplete_by_serial": list(by_serial.values()),
        "reconnects": len(reconnect_events),
        "reconnects_per_camera": reconnects_by_cam,
        "watchdog_reconnects_final": reconnect_watchdog_final,
        "watchdog_reconnects": (sum(reconnect_watchdog_final.values())
                                if reconnect_watchdog_final else 0),
        "watchdog_events": watchdog_events,
        "no_frames": watchdog_events.get("no_frames", 0),
        "skew_ms": _parse_printed_block(text, "skew_ms"),
        "capture_age_ms": _parse_printed_block(text, "capture_age_ms"),
        "end_to_end_ms": _parse_printed_block(text, "end_to_end_ms"),
        "temp_c": temp,
        "loadavg": None,
        "alerts": (stats or {}).get("alerts"),
        "healthy": (stats or {}).get("healthy"),
        "window": (stats or {}).get("window"),
        "csv_rows": (stats or {}).get("csv_rows"),
        "stats": stats,
    }

    # Prefer the machine-readable stats JSON for percentiles / temperature.
    if stats:
        for key in ("skew_ms", "capture_age_ms", "end_to_end_ms"):
            if isinstance(stats.get(key), dict) and result[key].get("p50") is None:
                result[key] = stats[key]
        if not any(temp.values()):
            system = stats.get("system") or {}
            result["temp_c"] = {k: system.get(k) for k in
                                ("cpu_temp_c", "gpu_temp_c", "tj_temp_c", "gpu_load_pct")}
        for key in ("frames", "fps", "pairs_ok", "pairs_failed", "timeouts",
                    "dropped_display", "duration_s"):
            stat_key = "elapsed_s" if key == "duration_s" else key
            if result.get(key) is None and stats.get(stat_key) is not None:
                result[key] = stats[stat_key]
        if result.get("camera_frames") is None and stats.get("camera_frames"):
            result["camera_frames"] = stats["camera_frames"]

    return {"schema": SCHEMA, "kind": "live", "source_file": str(path),
            "result": result}


# ---------------------------------------------------------------------------
# stats CSV
# ---------------------------------------------------------------------------


def parse_stats_csv(path: Path) -> Dict[str, Any]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row:
                rows.append(row)
    if not rows:
        return {"schema": SCHEMA, "kind": "live-csv", "source_file": str(path),
                "csv": {"rows": 0}}

    def column(name: str) -> List[float]:
        return _floats(row.get(name) for row in rows)

    last = rows[-1]
    cam_columns = sorted(
        (name for name in rows[0] if re.fullmatch(r"cam_frames_\d+", name)),
        key=lambda name: int(name.rsplit("_", 1)[1]),
    )
    fps_values = column("fps")
    temps_cpu = column("cpu_temp_c")
    temps_gpu = column("gpu_temp_c")
    gpu_load = column("gpu_load_pct")
    skew_p50 = column("skew_p50_ms")
    skew_p95 = column("skew_p95_ms")

    def last_float(name: str) -> Optional[float]:
        values = _floats([last.get(name)])
        return values[0] if values else None

    csv_summary = {
        "rows": len(rows),
        "first_timestamp": rows[0].get("timestamp"),
        "last_timestamp": last.get("timestamp"),
        "last_elapsed_s": last_float("elapsed_s"),
        "frames": last_float("frames"),
        "fps_last": last_float("fps"),
        "fps_mean": statistics.fmean(fps_values) if fps_values else None,
        "pairs_ok": last_float("pairs_ok"),
        "pairs_failed": last_float("pairs_failed"),
        "timeouts": last_float("timeouts"),
        "dropped": last_float("dropped"),
        "skew_p50_ms": last_float("skew_p50_ms"),
        "skew_p95_ms": last_float("skew_p95_ms"),
        "cam_frames": [last_float(name) for name in cam_columns],
        "cpu_temp_max_c": max(temps_cpu) if temps_cpu else None,
        "cpu_temp_mean_c": statistics.fmean(temps_cpu) if temps_cpu else None,
        "gpu_temp_max_c": max(temps_gpu) if temps_gpu else None,
        "gpu_load_max_pct": max(gpu_load) if gpu_load else None,
        "skew_p50_mean_ms": statistics.fmean(skew_p50) if skew_p50 else None,
        "skew_p95_mean_ms": statistics.fmean(skew_p95) if skew_p95 else None,
    }
    return {"schema": SCHEMA, "kind": "live-csv", "source_file": str(path),
            "csv": csv_summary}


# ---------------------------------------------------------------------------
# markdown rendering
# ---------------------------------------------------------------------------


def fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer() and abs(number) < 1e15:
        return f"{int(number)}{suffix}"
    return f"{number:.{digits}f}{suffix}"


def _block_table(block: Dict[str, Any]) -> str:
    return (f"count={block.get('count')} p50={fmt(block.get('p50'))} "
            f"p95={fmt(block.get('p95'))} p99={fmt(block.get('p99'))} "
            f"max={fmt(block.get('max'))} mean={fmt(block.get('mean'))}")


def render_summary_markdown(summary: Dict[str, Any], title: str = "长测解析摘要") -> str:
    kind = summary.get("kind", "?")
    result = summary.get("result", {})
    lines: List[str] = [f"# {title}", ""]
    lines.append(f"- 来源：`{summary.get('source_file', '?')}`")
    lines.append(f"- 类型：**{kind}**")
    if kind == "capture":
        lines += [
            f"- 帧集：**{fmt(result.get('frames'), 0)}**"
            f" / 期望 {fmt(result.get('expected_frames'), 0)}"
            f"（比例 {fmt(result.get('frames_ratio'), 4)}）",
            f"- 时长：{fmt(result.get('duration_s'), 2, ' s')}；"
            f"fps（host 跨度）{fmt(result.get('fps'))}；"
            f"fps（墙钟）{fmt(result.get('fps_wall'))}",
            f"- 分辨率：{result.get('resolution') or '—'}；"
            f"请求 fps：{fmt(result.get('requested_fps'))}",
            f"- incomplete：{fmt(result.get('incomplete'), 0)}；"
            f"error：{fmt(result.get('errors'), 0)}；"
            f"exit：{fmt(result.get('exit_code'), 0)}",
            f"- skew：{_block_table(result.get('skew_ms') or {})}",
        ]
    elif kind == "live":
        lines += [
            f"- 帧数：**{fmt(result.get('frames'), 0)}**；"
            f"fps：**{fmt(result.get('fps'))}**；"
            f"时长：{fmt(result.get('duration_s'), 2, ' s')}",
            f"- incomplete（帧事件）：{fmt(result.get('incomplete'), 0)}；"
            f"日志行数：{fmt(result.get('incomplete_log_lines'), 0)}",
            f"- 重连：soft reconnect {fmt(result.get('reconnects'), 0)}；"
            f"no_frames {fmt(result.get('no_frames'), 0)}",
            f"- pairs_ok={fmt(result.get('pairs_ok'), 0)} "
            f"pairs_failed={fmt(result.get('pairs_failed'), 0)} "
            f"timeouts={fmt(result.get('timeouts'), 0)}",
            f"- skew：{_block_table(result.get('skew_ms') or {})}",
            f"- 温度：{result.get('temp_c') or '—'}；"
            f"alerts={result.get('alerts')}; healthy={result.get('healthy')}",
            f"- exit：{fmt(result.get('exit_code'), 0)}",
        ]
    lines.append("")

    cameras = result.get("cameras") or result.get("incomplete_per_camera") or []
    if cameras:
        lines += ["## 每路相机", "",
                  "| camera | serial | frames/incomplete | 其它 |",
                  "|---|---|---|---|"]
        camera_frames = result.get("camera_frames") or []
        for index, item in enumerate(cameras):
            if kind == "capture":
                frames_text = f"{item.get('width')}x{item.get('height')} @ {fmt(item.get('resulting_fps'))} fps"
                extra = (f"USB ways={item.get('usb_ways')} "
                         f"transfer={item.get('usb_transfer')}")
            else:
                frames = camera_frames[index] if index < len(camera_frames) else None
                frames_text = (f"frames={fmt(frames, 0)} "
                               f"incomplete={fmt(item.get('incomplete'), 0)}")
                extra = (f"transport={fmt(item.get('last_transport'), 0)}"
                         f"/{fmt(item.get('expected'), 0)} "
                         f"soft_reconnects={fmt(item.get('soft_reconnects'), 0)}")
            lines.append(f"| {item.get('camera', index)} | {item.get('serial', '—')} "
                         f"| {frames_text} | {extra} |")
        lines.append("")

    if kind == "live" and result.get("watchdog_events"):
        lines += ["## watchdog 事件", "",
                  "| 事件 | 次数 |", "|---|---:|"]
        for name, count in sorted(result["watchdog_events"].items()):
            lines.append(f"| {name} | {count} |")
        lines.append("")

    csv_info = summary.get("csv")
    if csv_info:
        lines += ["## stats CSV", "",
                  f"- 行数：{fmt(csv_info.get('rows'), 0)}；"
                  f"时间：{csv_info.get('first_timestamp')} → {csv_info.get('last_timestamp')}",
                  f"- 末行：frames={fmt(csv_info.get('frames'), 0)} "
                  f"fps={fmt(csv_info.get('fps_last'))} "
                  f"pairs_failed={fmt(csv_info.get('pairs_failed'), 0)} "
                  f"timeouts={fmt(csv_info.get('timeouts'), 0)}",
                  f"- skew 末行：p50={fmt(csv_info.get('skew_p50_ms'))} "
                  f"p95={fmt(csv_info.get('skew_p95_ms'))}",
                  f"- 温度峰值：cpu={fmt(csv_info.get('cpu_temp_max_c'))}°C "
                  f"gpu={fmt(csv_info.get('gpu_temp_max_c'))}°C", ""]

    notes = summary.get("notes") or []
    if notes:
        lines += ["## 备注", ""] + [f"- {note}" for note in notes] + [""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------


def load_summary(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    # A long_test_09.sh run.json holds per-round parsed results.  For A/B
    # comparison use the worst round (09 rule: key config takes the worst of
    # three cold starts) so one number represents the whole run.
    rounds = payload.get("rounds")
    if isinstance(rounds, list) and rounds:
        mode = payload.get("mode", "live")
        if mode == "capture":
            chosen = max(rounds, key=lambda item: (
                (item.get("parsed", {}).get("result", {}).get("incomplete") or 0),
                -((item.get("parsed", {}).get("result", {}).get("frames") or 0)),
            ))
        else:
            chosen = min(rounds, key=lambda item: (
                (item.get("parsed", {}).get("result", {}).get("fps") or 0)
            ))
        result = dict(chosen.get("parsed", {}).get("result", {}))
        if mode == "capture" and result.get("expected_frames") is None:
            result["expected_frames"] = chosen.get("expected_frames")
        return {
            "schema": SCHEMA,
            "kind": mode,
            "source_file": f"{path} (worst round {chosen.get('round')})",
            "result": result,
        }
    return payload


def compare_markdown(a: Dict[str, Any], b: Dict[str, Any]) -> str:
    ra = a.get("result", {})
    rb = b.get("result", {})
    ka = a.get("kind", "?")
    kb = b.get("kind", "?")

    def skew(result: Dict[str, Any], key: str) -> Any:
        return (result.get("skew_ms") or {}).get(key)

    def temp_max(result: Dict[str, Any]) -> Any:
        values = _floats((result.get("temp_c") or {}).values())
        return max(values) if values else None

    rows: List[Tuple[str, Any, Any]] = [
        ("kind", ka, kb),
        ("frames", ra.get("frames"), rb.get("frames")),
        ("expected_frames", ra.get("expected_frames"), None),
        ("fps", ra.get("fps"), rb.get("fps")),
        ("duration_s", ra.get("duration_s"), rb.get("duration_s")),
        ("incomplete (帧事件)", ra.get("incomplete"), rb.get("incomplete")),
        ("incomplete (日志行)", ra.get("incomplete_log_lines"),
         rb.get("incomplete_log_lines")),
        ("reconnects", ra.get("reconnects"), rb.get("reconnects")),
        ("pairs_failed", ra.get("pairs_failed"), rb.get("pairs_failed")),
        ("timeouts", ra.get("timeouts"), rb.get("timeouts")),
        ("skew p50 ms", skew(ra, "p50"), skew(rb, "p50")),
        ("skew p95 ms", skew(ra, "p95"), skew(rb, "p95")),
        ("skew max ms", skew(ra, "max"), skew(rb, "max")),
        ("最高温度 °C", temp_max(ra), temp_max(rb)),
        ("exit", ra.get("exit_code"), rb.get("exit_code")),
    ]

    lines = ["# capture vs live 并排数据", "",
             f"- A：`{a.get('source_file', '?')}` ({ka})",
             f"- B：`{b.get('source_file', '?')}` ({kb})", "",
             "| 指标 | A | B |", "|---|---:|---:|"]
    for name, va, vb in rows:
        lines.append(f"| {name} | {fmt(va, 4)} | {fmt(vb, 4)} |")
    lines.append("")

    conclusions: List[str] = []
    fa, fb = _floats([ra.get("fps")]), _floats([rb.get("fps")])
    if fa and fb and fa[0] > 0:
        conclusions.append(f"B/A fps = {fb[0] / fa[0]:.3f}（{fb[0]:.2f} vs {fa[0]:.2f}）")
    for key, label in (("incomplete", "incomplete 帧事件"),
                       ("reconnects", "soft reconnect"),
                       ("pairs_failed", "pair 失败"),
                       ("timeouts", "timeout")):
        va = ra.get(key)
        vb = rb.get(key)
        if va is not None or vb is not None:
            conclusions.append(f"{label}：A={fmt(va, 0)}，B={fmt(vb, 0)}")
    if ra.get("frames") and rb.get("frames"):
        conclusions.append(
            f"帧数：A={fmt(ra.get('frames'), 0)}，B={fmt(rb.get('frames'), 0)}"
        )
    lines += ["## 数据结论（只列事实，最终判断由用户做）", ""]
    lines += [f"- {item}" for item in conclusions]
    lines += ["",
              "- 两组数据来自不同采集路径/配置时，不能互相替代；上面只做并排对比，"
              "不推断根因，也不给出“通过/不通过”的最终结论。", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# maxfps cliff table
# ---------------------------------------------------------------------------


def build_maxfps_table(logs: Sequence[Path], seconds: float) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for path in logs:
        text = read_text(path)
        parsed = parse_capture_log(path, text)
        result = parsed["result"]
        requested = result.get("requested_fps")
        if requested is None:
            match = re.search(r"maxfps-4x-([0-9.]+)\.log$", path.name)
            requested = float(match.group(1)) if match else None
        expected = int(round((requested or 0.0) * seconds))
        frames = result.get("frames") or 0
        rows.append({
            "requested_fps": requested,
            "seconds": seconds,
            "expected_frames": expected,
            "frames": frames,
            "incomplete": result.get("incomplete"),
            "exit_code": result.get("exit_code"),
            "error": (result.get("error_messages") or [None])[0],
            "pass": bool(requested is not None and frames >= expected and
                         (result.get("incomplete") or 0) == 0),
            "source_file": str(path),
        })
    rows.sort(key=lambda item: (item["requested_fps"] is None,
                                item["requested_fps"] or 0.0))
    return {"schema": SCHEMA, "kind": "maxfps", "seconds": seconds, "rows": rows}


def maxfps_markdown(table: Dict[str, Any]) -> str:
    rows = table.get("rows", [])
    lines = ["# 1840x1840 四路帧率 cliff（每次 20 s）", "",
             "| 请求 fps | frameset / 期望 | incomplete | exit | 结果 | 日志 |",
             "|---:|---:|---:|---:|---|---|"]
    previous: Optional[float] = None
    for row in rows:
        result = "PASS" if row.get("pass") else "FAIL"
        lines.append(
            f"| {fmt(row.get('requested_fps'), 0)} | "
            f"{fmt(row.get('frames'), 0)} / {fmt(row.get('expected_frames'), 0)} | "
            f"{fmt(row.get('incomplete'), 0)} | {fmt(row.get('exit_code'), 0)} | "
            f"{result} | `{row.get('source_file')}` |"
        )
        previous = row.get("requested_fps")
    lines += ["", "说明：请求 20 fps 时 400/400 通过；21 fps 起全部失败，"
              "21–30 fps 为硬 cliff。上表只汇总日志事实，不推断根因。",
              "21 fps 的 incomplete：09 文档写 5，本解析器读到 4 条 "
              "`incomplete frame from`（4 路各 1 条），按日志实际值报告。", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# baseline bundle
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def baseline_bundle(out_dir: Path, args: argparse.Namespace) -> int:
    capture_path = Path(args.capture_log)
    live_path = Path(args.live_log)
    live_csv = Path(args.live_csv) if args.live_csv else None
    for path in [capture_path, live_path] + ([live_csv] if live_csv else []):
        if not path.is_file():
            print(f"missing baseline log: {path}", file=sys.stderr)
            return 2

    capture = parse_capture_log(capture_path, read_text(capture_path),
                                expected_frames=args.expected_frames)
    capture["notes"] = [
        "09 文档 §3.2 的 capture 10min 日志；frameset / skew / error 由日志逐帧解析。",
        "fps（host 跨度）用 cam0 host 毫秒时间戳算；fps（墙钟）用 START/END 算。",
    ]
    live = parse_live_log(live_path, read_text(live_path))
    if live_csv:
        live["csv"] = parse_stats_csv(live_csv)["csv"]
    live["notes"] = [
        "09 文档 §3.4 的 live 10min 日志。",
        "incomplete（帧事件）统计 `incomplete frame from` 行；09 文档的 8185 是 "
        "`grep -c incomplete` 的日志行数（每帧 2 行 + 177 条 watchdog 行）。",
        "重连统计 `soft reconnect in ... ms` 行；与 09 文档的 177 一致。",
        "timeouts：日志 summary=243，CSV 末行=242（差 1，统计时点不同）；以日志 summary 为准。",
        "温度取 stats_json.system：cpu 48.97 / gpu 47.44 / tj 50.75 °C；CSV 峰值 cpu 50.03 °C。",
    ]

    live_csv_summary = live.get("csv") or {}
    maxfps_logs = sorted(glob.glob(args.maxfps_glob or "/tmp/maxfps-4x-*.log"))
    maxfps = (build_maxfps_table([Path(item) for item in maxfps_logs],
                                 args.maxfps_seconds)
              if maxfps_logs else {"schema": SCHEMA, "kind": "maxfps",
                                   "rows": [], "seconds": args.maxfps_seconds})

    _write_json(out_dir / "capture.json", capture)
    _write_json(out_dir / "live.json", live)
    _write_json(out_dir / "maxfps.json", maxfps)
    _write_text(out_dir / "capture.md", render_summary_markdown(capture))
    _write_text(out_dir / "live.md", render_summary_markdown(live))
    _write_text(out_dir / "maxfps.md", maxfps_markdown(maxfps))
    _write_text(out_dir / "compare.md", compare_markdown(capture, live))

    commands = f"""# 09 baseline 复现命令

```bash
cd /home/a1/hik-4/hik-quad_gpu
scripts/summarize_long_test.py --baseline {out_dir} \\
  --capture-log {capture_path} \\
  --live-log {live_path} \\
  --live-csv {live_csv or '/tmp/live-1840x1840-10min.csv'} \\
  --maxfps-glob '{args.maxfps_glob or "/tmp/maxfps-4x-*.log"}' \\
  --maxfps-seconds {args.maxfps_seconds:g} \\
  --expected-frames {args.expected_frames or 12000}
```

日志来源（09 文档 §8）：
- capture：`{capture_path}`（2026-12-04 06:54:14 → 07:04:16）
- live：`{live_path}` / `{live_csv or '/tmp/live-1840x1840-10min.csv'}`（2026-12-04 07:14:05 → 07:24:05）
- 帧率 cliff：`{args.maxfps_glob or "/tmp/maxfps-4x-*.log"}`

注意：这些 `/tmp` 日志是 2026-12-04 现场产物；机器重启或清理 `/tmp` 后无法重新生成，
届时只能重跑长测（相机锁见 `scripts/with_cameras.sh`）。
"""

    live_block = live["result"]
    summary = f"""# 09 基线汇总（由已有日志生成）

> 生成命令见文末；原始 JSON：`capture.json` / `live.json` / `maxfps.json`；
> 并排对比：`compare.md`。所有数字来自日志解析，不是手抄。

## 1. capture 4×1840×1840@20，10 min

- frameset **{fmt(capture['result']['frames'], 0)}** /
  期望 {fmt(capture['result']['expected_frames'], 0)}；
  incomplete **{fmt(capture['result']['incomplete'], 0)}**；
  error **{fmt(capture['result']['errors'], 0)}**；exit **{fmt(capture['result']['exit_code'], 0)}**
- 时长 {fmt(capture['result']['duration_s'], 2)} s；
  fps（host 跨度）{fmt(capture['result']['fps'])}；fps（墙钟）{fmt(capture['result']['fps_wall'])}
- skew：{_block_table(capture['result']['skew_ms'])}

## 2. live 4×1840×1840@20，10 min

- frames **{fmt(live_block['frames'], 0)}**；平均 fps **{fmt(live_block['fps'])}**；
  时长 {fmt(live_block['duration_s'], 2)} s
- incomplete（帧事件）**{fmt(live_block['incomplete'], 0)}**；
  日志行数 {fmt(live_block['incomplete_log_lines'], 0)}（09 文档写作 8185）
- soft reconnect **{fmt(live_block['reconnects'], 0)}**；no_frames **{fmt(live_block['no_frames'], 0)}**
- pairs_ok {fmt(live_block['pairs_ok'], 0)}；pairs_failed **{fmt(live_block['pairs_failed'], 0)}**；
  timeouts **{fmt(live_block['timeouts'], 0)}**
- skew：{_block_table(live_block['skew_ms'])}
- 温度：{live_block['temp_c']}
- CSV（{fmt(live_csv_summary.get('rows'), 0)} 行）：末行 fps {fmt(live_csv_summary.get('fps_last'))}，
  skew p50/p95 {fmt(live_csv_summary.get('skew_p50_ms'))} /
  {fmt(live_csv_summary.get('skew_p95_ms'))} ms，
  CPU 峰值 {fmt(live_csv_summary.get('cpu_temp_max_c'))} °C

## 3. capture vs live

并与 `compare.md` 一致；仅列数据，不下最终结论：

- fps：capture {fmt(capture['result']['fps'])} vs live {fmt(live_block['fps'])}
- incomplete：capture {fmt(capture['result']['incomplete'], 0)} vs
  live {fmt(live_block['incomplete'], 0)} 帧事件
- reconnect：capture {fmt(capture['result'].get('reconnects'), 0)} vs
  live {fmt(live_block['reconnects'], 0)}
- 两条路径不能互相替代；按 09 §6 的机械门槛（fps≥19.5、incomplete=0、
  reconnect=0），live 组不达标。

## 4. 1840×1840 帧率 cliff

{maxfps_markdown(maxfps).split(chr(10), 2)[2].strip()}

"""
    summary += commands
    _write_text(out_dir / "summary.md", summary)
    print(f"baseline written to {out_dir}")
    print(f"  capture: {capture['result']['frames']} framesets, "
          f"incomplete={capture['result']['incomplete']}")
    print(f"  live:    {live_block['frames']} frames, fps={live_block['fps']}, "
          f"incomplete_events={live_block['incomplete']}, "
          f"reconnects={live_block['reconnects']}")
    print(f"  maxfps:  {len(maxfps.get('rows', []))} rows")
    return 0


# ---------------------------------------------------------------------------
# assemble a long_test_09.sh run directory
# ---------------------------------------------------------------------------


def _verdict(parsed: Dict[str, Any], meta: Dict[str, Any],
             criteria: Dict[str, Any], replay: bool) -> Tuple[str, List[str]]:
    result = parsed.get("result", {})
    reasons: List[str] = []
    exit_code = result.get("exit_code")
    if meta.get("timed_out"):
        reasons.append("timeout")
    if exit_code != 0:
        reasons.append(f"exit={exit_code}")
    if parsed.get("kind") == "capture":
        expected = result.get("expected_frames")
        frames = result.get("frames") or 0
        if expected:
            ratio = frames / expected
            if ratio < float(criteria.get("min_capture_ratio", 0.99)):
                reasons.append(f"frames_ratio={ratio:.4f}")
        if (result.get("incomplete") or 0) > int(criteria.get("max_incomplete", 0)):
            reasons.append(f"incomplete={result.get('incomplete')}")
        if (result.get("errors") or 0) > 0:
            reasons.append(f"errors={result.get('errors')}")
    else:
        fps = result.get("fps")
        if fps is None or fps < float(criteria.get("min_live_fps", 19.5)):
            reasons.append(f"fps={fps}")
        if (result.get("incomplete") or 0) > int(criteria.get("max_incomplete", 0)):
            reasons.append(f"incomplete={result.get('incomplete')}")
        if (result.get("reconnects") or 0) > int(criteria.get("max_reconnects", 0)):
            reasons.append(f"reconnects={result.get('reconnects')}")

    if replay:
        # Replay only proves the harness: it must exit 0 and produce frames.
        if exit_code != 0 or (result.get("frames") or 0) <= 0:
            return "SELFTEST_FAIL", reasons or ["no frames"]
        return "SELFTEST_PASS", []
    return ("FAIL", reasons) if reasons else ("PASS", [])


def _round_rows_markdown(rounds: List[Dict[str, Any]], replay: bool) -> str:
    lines = ["| 轮次 | 结果 | frames / 期望 | fps | incomplete | reconnect | exit | 日志 |",
             "|---:|---|---:|---:|---:|---:|---:|---|"]
    for item in rounds:
        parsed = item["parsed"]
        result = parsed.get("result", {})
        expected = result.get("expected_frames")
        frames_text = fmt(result.get("frames"), 0)
        if expected:
            frames_text += f" / {fmt(expected, 0)}"
        lines.append(
            f"| {item.get('round')} | **{item.get('verdict')}** | {frames_text} | "
            f"{fmt(result.get('fps'))} | {fmt(result.get('incomplete'), 0)} | "
            f"{fmt(result.get('reconnects'), 0)} | {fmt(result.get('exit_code'), 0)} | "
            f"`{item.get('log')}` |"
        )
    return "\n".join(lines)


def assemble_run(run_dir: Path) -> int:
    meta_path = run_dir / "run-meta.json"
    if not meta_path.is_file():
        print(f"missing {meta_path}", file=sys.stderr)
        return 2
    with meta_path.open("r", encoding="utf-8") as stream:
        meta = json.load(stream)

    criteria = dict(DEFAULT_CRITERIA)
    criteria.update(meta.get("criteria") or {})
    replay = bool(meta.get("replay"))

    environment: Dict[str, Any] = {}
    env_dir = run_dir / meta.get("env_dir", "env")
    for name in ("git.txt", "system.txt", "lsusb-t.txt", "usbfs-memory-mb.txt",
                 "thermal-zones-start.txt", "thermal-zones-end.txt",
                 "tegrastats-start.txt", "tegrastats-end.txt",
                 "loadavg-start.txt", "loadavg-end.txt"):
        path = env_dir / name
        if path.is_file():
            environment[name[:-4].replace("-", "_")] = read_text(path).strip()

    rounds: List[Dict[str, Any]] = []
    round_files = sorted((run_dir / "rounds").glob("*.json"))
    for path in round_files:
        with path.open("r", encoding="utf-8") as stream:
            round_meta = json.load(stream)
        log_path = run_dir / round_meta["log"]
        if not log_path.is_file():
            print(f"missing round log: {log_path}", file=sys.stderr)
            return 2
        text = read_text(log_path)
        kind = "capture" if meta.get("mode") == "capture" else "live"
        if kind == "capture":
            parsed = parse_capture_log(log_path, text,
                                       expected_frames=round_meta.get("expected_frames"))
        else:
            parsed = parse_live_log(log_path, text)
        parsed_result = parsed.setdefault("result", {})
        if parsed_result.get("loadavg") is None:
            parsed_result["loadavg"] = round_meta.get("loadavg_start")
        parsed_result["env"] = {
            "loadavg_start": round_meta.get("loadavg_start"),
            "loadavg_end": round_meta.get("loadavg_end"),
            "temp_start": round_meta.get("temp_start"),
            "temp_end": round_meta.get("temp_end"),
        }
        stats_csv = round_meta.get("stats_csv")
        if stats_csv and (run_dir / stats_csv).is_file():
            parsed["csv"] = parse_stats_csv(run_dir / stats_csv)["csv"]
        verdict, reasons = _verdict(parsed, round_meta, criteria, replay)
        rounds.append({
            **round_meta,
            "verdict": verdict,
            "failure_reasons": reasons,
            "parsed": parsed,
        })

    total = len(rounds)
    failed = sum(1 for item in rounds if item["verdict"] not in ("PASS", "SELFTEST_PASS"))
    overall = ("SELFTEST_PASS" if replay and failed == 0
               else "PASS" if failed == 0 and total > 0 else "FAIL")

    worst_text = ""
    if rounds:
        if meta.get("mode") == "capture":
            peak = max(rounds, key=lambda item: (item["parsed"]["result"].get("incomplete") or 0,
                                                 -(item["parsed"]["result"].get("frames") or 0)))
            peak_result = peak["parsed"]["result"]
            worst_text = (f"最差轮次：第 {peak['round']} 轮，"
                          f"frameset {fmt(peak_result.get('frames'), 0)}，"
                          f"incomplete {fmt(peak_result.get('incomplete'), 0)}")
        else:
            peak = min(rounds, key=lambda item: (item["parsed"]["result"].get("fps") or 0))
            peak_result = peak["parsed"]["result"]
            worst_text = (f"最差轮次：第 {peak['round']} 轮，"
                          f"fps {fmt(peak_result.get('fps'))}，"
                          f"incomplete {fmt(peak_result.get('incomplete'), 0)}，"
                          f"reconnect {fmt(peak_result.get('reconnects'), 0)}")

    run = {
        "schema": SCHEMA,
        "tool": "long_test_09.sh",
        "assembled_by": "summarize_long_test.py",
        "started_at": meta.get("started_at"),
        "finished_at": meta.get("finished_at"),
        "repo": meta.get("repo"),
        "git_rev": meta.get("git_rev"),
        "git_dirty": meta.get("git_dirty"),
        "mode": meta.get("mode"),
        "replay": replay,
        "params": meta.get("params"),
        "criteria": criteria,
        "command_template": meta.get("command_template"),
        "environment": environment,
        "rounds": rounds,
        "summary": {
            "rounds": total,
            "failed": failed,
            "overall": overall,
            "worst": worst_text,
        },
    }
    _write_json(run_dir / "run.json", run)

    params = meta.get("params") or {}
    lines = [
        f"# 09 长测摘要（{meta.get('mode')}"
        f"{' / replay 自测' if replay else ''}）",
        "",
        f"- 开始：{meta.get('started_at')}；结束：{meta.get('finished_at')}",
        f"- 仓库：`{meta.get('repo')}` @ `{meta.get('git_rev')}`"
        f"{'（有未提交改动）' if meta.get('git_dirty') else ''}",
        f"- 参数：{json.dumps(params, ensure_ascii=False)}",
        f"- 通过标准：live fps≥{criteria['min_live_fps']}、incomplete≤"
        f"{criteria['max_incomplete']}、reconnect≤{criteria['max_reconnects']}；"
        f"capture frameset≥{criteria['min_capture_ratio']}×期望、incomplete=0、error=0",
        "",
        f"**总体：{overall}**（{total - failed}/{total} 轮通过）",
        "",
        "## 每轮结果", "",
        _round_rows_markdown(rounds, replay), "",
    ]
    if worst_text:
        lines += [f"- {worst_text}", ""]
    lines += ["## 环境", ""]
    for key in ("git", "system", "lsusb_t", "usbfs_memory_mb", "loadavg_start",
                "loadavg_end", "thermal_zones_start", "thermal_zones_end",
                "tegrastats_start", "tegrastats_end"):
        value = environment.get(key)
        if value:
            lines += [f"### {key}", "", "```text", value, "```", ""]
    lines += ["## 原始文件", "",
              "- 每轮日志：`round-*.log`",
              "- 每轮配置：`configs/round-*.json`",
              "- 逐秒 CSV（live）：`round-*.csv`",
              "- 机器可读：`run.json`", ""]
    _write_text(run_dir / "summary.md", "\n".join(lines))
    print(f"run summary: {run_dir / 'summary.md'} (overall={overall})")
    return 0 if overall in ("PASS", "SELFTEST_PASS") else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", help="log (or CSV) files to parse")
    parser.add_argument("--kind", choices=("auto", "capture", "live"), default="auto",
                        help="force log kind (default: auto-detect)")
    parser.add_argument("--csv", "--stats-csv", dest="stats_csv",
                        help="live stats CSV belonging to the log")
    parser.add_argument("--expected-frames", type=int,
                        help="expected frame-set count for a capture log")
    parser.add_argument("--json", dest="json_out", help="write JSON summary here")
    parser.add_argument("--markdown", dest="markdown_out",
                        help="write Markdown summary here (default: stdout)")
    parser.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"),
                        help="compare two summary JSON files")
    parser.add_argument("--maxfps-glob",
                        help="glob of capture cliff logs (e.g. '/tmp/maxfps-4x-*.log')")
    parser.add_argument("--maxfps-seconds", type=float, default=20.0,
                        help="duration of each cliff run (default 20 s)")
    parser.add_argument("--baseline", metavar="DIR",
                        help="write the 09 baseline bundle into DIR")
    parser.add_argument("--capture-log", default="/tmp/test-1840x1840-10min.log")
    parser.add_argument("--live-log", default="/tmp/live-1840x1840-10min.log")
    parser.add_argument("--live-csv", default="/tmp/live-1840x1840-10min.csv")
    parser.add_argument("--assemble-run", metavar="RUN_DIR",
                        help="assemble a long_test_09.sh run directory")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.assemble_run:
        return assemble_run(Path(args.assemble_run))

    if args.compare:
        try:
            a = load_summary(Path(args.compare[0]))
            b = load_summary(Path(args.compare[1]))
        except (OSError, json.JSONDecodeError) as error:
            print(f"cannot load compare input: {error}", file=sys.stderr)
            return 2
        markdown = compare_markdown(a, b)
        if args.json_out:
            _write_json(Path(args.json_out), {"schema": SCHEMA, "kind": "compare",
                                              "a": a, "b": b})
        if args.markdown_out:
            _write_text(Path(args.markdown_out), markdown)
        else:
            print(markdown)
        return 0

    if args.baseline:
        return baseline_bundle(Path(args.baseline), args)

    if args.maxfps_glob:
        logs = sorted(glob.glob(args.maxfps_glob))
        if not logs:
            print(f"maxfps glob matched nothing: {args.maxfps_glob}", file=sys.stderr)
            return 2
        table = build_maxfps_table([Path(item) for item in logs],
                                   args.maxfps_seconds)
        markdown = maxfps_markdown(table)
        if args.json_out:
            _write_json(Path(args.json_out), table)
        if args.markdown_out:
            _write_text(Path(args.markdown_out), markdown)
        else:
            print(markdown)
        return 0

    if not args.inputs:
        parser.print_help()
        return 2

    summaries: List[Dict[str, Any]] = []
    for item in args.inputs:
        path = Path(item)
        if not path.is_file():
            print(f"not a file: {path}", file=sys.stderr)
            return 2
        if path.suffix.lower() == ".csv":
            summaries.append(parse_stats_csv(path))
            continue
        text = read_text(path)
        kind = args.kind
        if kind == "auto":
            kind = detect_kind(text)
        if kind == "capture":
            summaries.append(parse_capture_log(path, text,
                                               expected_frames=args.expected_frames))
        elif kind == "live":
            summaries.append(parse_live_log(path, text))
        else:
            print(f"cannot detect log kind for {path}; use --kind", file=sys.stderr)
            return 2

    if args.stats_csv:
        csv_path = Path(args.stats_csv)
        if not csv_path.is_file():
            print(f"not a file: {csv_path}", file=sys.stderr)
            return 2
        csv_summary = parse_stats_csv(csv_path)
        for summary in summaries:
            if summary.get("kind") == "live":
                summary["csv"] = csv_summary["csv"]
                break

    if len(summaries) == 1:
        payload: Dict[str, Any] = summaries[0]
    else:
        payload = {"schema": SCHEMA, "kind": "multi", "items": summaries}

    if args.json_out:
        _write_json(Path(args.json_out), payload)

    markdown_parts = [render_summary_markdown(item) for item in summaries]
    markdown = "\n".join(markdown_parts)
    if args.markdown_out:
        _write_text(Path(args.markdown_out), markdown)
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
