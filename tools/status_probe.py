#!/usr/bin/env python3
"""dir07/09 status probe: poll a running hik_quad_live /status endpoint.

Validates the frozen JSON contract (field presence/types), prints one line per
poll with fps / latency percentiles / skew / camera fps / temperatures / alerts,
plus the optional dir09 per-camera health block, and can dump raw JSON or CSV.
Exit code is non-zero on HTTP or schema errors.

Examples:
  python3 tools/status_probe.py --port 8081
  python3 tools/status_probe.py --port 8081 --duration 60 --csv /tmp/status.csv
  python3 tools/status_probe.py --port 8081 --raw            # pretty JSON each second
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

PERCENTILE_KEYS = ("p50", "p95", "p99", "max", "mean", "count")
REQUIRED_PERCENTILES = ("capture_age_ms", "stitch_ms", "display_ms", "end_to_end_ms", "skew_ms")
CSV_COLUMNS = [
    "time",
    "elapsed_s",
    "fps",
    "frames",
    "pairs_ok",
    "pairs_failed",
    "timeouts",
    "dropped_display",
    "source_dropped",
    "capture_p50_ms",
    "stitch_p50_ms",
    "stitch_p95_ms",
    "display_p50_ms",
    "display_p95_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "skew_p50_ms",
    "skew_p95_ms",
    "cam0_fps",
    "cam1_fps",
    "cam2_fps",
    "cam3_fps",
    "display_drops_1s",
    "cpu_temp_c",
    "gpu_temp_c",
    "gpu_load_pct",
    "alerts",
    "health_state",
    "health_reasons",
]

TOP_LEVEL_TYPES = {
    "elapsed_s": float,
    "frames": int,
    "pairs_ok": int,
    "pairs_failed": int,
    "dropped_display": int,
    "timeouts": int,
    "source_dropped": int,
    "fps": float,
    "camera_frames": list,
    "camera_fps": list,
    "display_drops_1s": int,
    "window": int,
    "system": dict,
    "alerts": list,
    "alert_count": int,
    "healthy": bool,
    "watchdog": dict,
}


def validate(payload: dict) -> list[str]:
    problems: list[str] = []
    for key, expected in TOP_LEVEL_TYPES.items():
        if key not in payload:
            problems.append(f"missing field '{key}'")
            continue
        value = payload[key]
        if expected is float:
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif expected is int:
            ok = isinstance(value, int) and not isinstance(value, bool)
        else:
            ok = isinstance(value, expected)
        if not ok:
            problems.append(f"field '{key}' expected {expected.__name__}, got {type(value).__name__}")
    for key in REQUIRED_PERCENTILES:
        section = payload.get(key)
        if not isinstance(section, dict):
            problems.append(f"missing percentile section '{key}'")
            continue
        for sub in PERCENTILE_KEYS:
            if sub not in section:
                problems.append(f"'{key}.{sub}' missing")
            elif not isinstance(section[sub], (int, float)):
                problems.append(f"'{key}.{sub}' not numeric")
    if isinstance(payload.get("camera_frames"), list) and len(payload["camera_frames"]) != 4:
        problems.append("camera_frames length != 4")
    if isinstance(payload.get("camera_fps"), list) and len(payload["camera_fps"]) != 4:
        problems.append("camera_fps length != 4")
    alerts = payload.get("alerts")
    healthy = payload.get("healthy")
    if isinstance(alerts, list) and isinstance(healthy, bool):
        if healthy != (len(alerts) == 0):
            problems.append("healthy inconsistent with alerts")
    watchdog = payload.get("watchdog")
    if isinstance(watchdog, dict) and not isinstance(watchdog.get("thresholds"), dict):
        problems.append("watchdog.thresholds missing")
    # dir09 health fields are optional so older binaries stay valid.
    cameras = payload.get("cameras")
    if cameras is not None:
        if not isinstance(cameras, list) or len(cameras) > 4:
            problems.append("cameras must be a list of at most 4 entries")
        else:
            for position, camera in enumerate(cameras):
                if not isinstance(camera, dict):
                    problems.append(f"cameras[{position}] not an object")
                    continue
                if not isinstance(camera.get("index"), int):
                    problems.append(f"cameras[{position}].index not an int")
                if not isinstance(camera.get("fps"), (int, float)):
                    problems.append(f"cameras[{position}].fps not numeric")
                if not isinstance(camera.get("open"), bool):
                    problems.append(f"cameras[{position}].open not a bool")
    health = payload.get("health")
    if health is not None:
        if not isinstance(health, dict):
            problems.append("health not an object")
        else:
            if health.get("state") not in ("healthy", "degraded", "storm"):
                problems.append(f"health.state invalid: {health.get('state')!r}")
            if not isinstance(health.get("reasons"), list):
                problems.append("health.reasons not a list")
    return problems


def number(value, digits=2) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return "na"


def row(payload: dict) -> dict:
    def pct(section: str, key: str):
        return payload.get(section, {}).get(key)

    cam = payload.get("camera_fps", [0, 0, 0, 0])
    cameras = payload.get("cameras")
    health = payload.get("health") if isinstance(payload.get("health"), dict) else {}
    health_state = health.get("state", "unknown")
    health_reasons = ";".join(health.get("reasons", []))
    if isinstance(cameras, list) and cameras:
        # Prefer the detailed per-camera block when the binary provides it.
        cam = [camera.get("fps") for camera in cameras if isinstance(camera, dict)]
        cam += [None] * (4 - len(cam))
    system = payload.get("system", {})
    return {
        "time": time.strftime("%H:%M:%S"),
        "elapsed_s": number(payload.get("elapsed_s"), 1),
        "fps": number(payload.get("fps")),
        "frames": payload.get("frames"),
        "pairs_ok": payload.get("pairs_ok"),
        "pairs_failed": payload.get("pairs_failed"),
        "timeouts": payload.get("timeouts"),
        "dropped_display": payload.get("dropped_display"),
        "source_dropped": payload.get("source_dropped"),
        "capture_p50_ms": number(pct("capture_age_ms", "p50")),
        "stitch_p50_ms": number(pct("stitch_ms", "p50")),
        "stitch_p95_ms": number(pct("stitch_ms", "p95")),
        "display_p50_ms": number(pct("display_ms", "p50")),
        "display_p95_ms": number(pct("display_ms", "p95")),
        "e2e_p50_ms": number(pct("end_to_end_ms", "p50")),
        "e2e_p95_ms": number(pct("end_to_end_ms", "p95")),
        "skew_p50_ms": number(pct("skew_ms", "p50")),
        "skew_p95_ms": number(pct("skew_ms", "p95")),
        "cam0_fps": number(cam[0] if len(cam) > 0 else None),
        "cam1_fps": number(cam[1] if len(cam) > 1 else None),
        "cam2_fps": number(cam[2] if len(cam) > 2 else None),
        "cam3_fps": number(cam[3] if len(cam) > 3 else None),
        "display_drops_1s": payload.get("display_drops_1s"),
        "cpu_temp_c": number(system.get("cpu_temp_c"), 1),
        "gpu_temp_c": number(system.get("gpu_temp_c"), 1),
        "gpu_load_pct": number(system.get("gpu_load_pct"), 1),
        "alerts": ";".join(payload.get("alerts", [])),
        "health_state": health_state,
        "health_reasons": health_reasons,
    }


def fetch(host: str, port: int, timeout: float) -> dict:
    url = f"http://{host}:{port}/status"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--interval", type=float, default=1.0, help="poll interval seconds")
    parser.add_argument("--duration", type=float, default=0.0, help="0 = run until Ctrl-C")
    parser.add_argument("--timeout", type=float, default=2.0, help="HTTP timeout seconds")
    parser.add_argument("--csv", help="append the probe's own CSV rows here")
    parser.add_argument("--raw", action="store_true", help="print pretty JSON instead of a line")
    parser.add_argument("--quiet", action="store_true", help="only errors / final summary")
    args = parser.parse_args()

    csv_file = None
    if args.csv:
        csv_file = open(args.csv, "a", encoding="utf-8")
        csv_file.write(",".join(CSV_COLUMNS) + "\n")
        csv_file.flush()

    polls = 0
    failures = 0
    started = time.time()
    try:
        while True:
            try:
                payload = fetch(args.host, args.port, args.timeout)
            except (urllib.error.URLError, OSError, RuntimeError, json.JSONDecodeError) as error:
                failures += 1
                print(f"[{time.strftime('%H:%M:%S')}] /status error: {error}", file=sys.stderr)
                if args.duration == 0 and failures > 5:
                    return 2
            else:
                problems = validate(payload)
                if problems:
                    failures += 1
                    print(f"[{time.strftime('%H:%M:%S')}] schema: {'; '.join(problems)}", file=sys.stderr)
                data = row(payload)
                if args.raw:
                    print(json.dumps(payload, indent=2, sort_keys=False))
                elif not args.quiet:
                    print(
                        f"{data['time']} t={data['elapsed_s']}s fps={data['fps']} "
                        f"frames={data['frames']} ok={data['pairs_ok']} bad={data['pairs_failed']} "
                        f"to={data['timeouts']} drop={data['dropped_display']} "
                        f"skew={data['skew_p50_ms']}/{data['skew_p95_ms']}ms "
                        f"stitch={data['stitch_p50_ms']}/{data['stitch_p95_ms']}ms "
                        f"disp={data['display_p50_ms']}/{data['display_p95_ms']}ms "
                        f"e2e={data['e2e_p50_ms']}/{data['e2e_p95_ms']}ms "
                        f"cam={data['cam0_fps']}/{data['cam1_fps']}/{data['cam2_fps']}/{data['cam3_fps']} "
                        f"temp={data['cpu_temp_c']}/{data['gpu_temp_c']}C gpu={data['gpu_load_pct']}% "
                        f"health={data['health_state']} alerts=[{data['alerts']}]"
                    )
                    if data["health_state"] != "healthy":
                        print(
                            f"{data['time']} health_reasons={data['health_reasons']}",
                            file=sys.stderr,
                        )
                if csv_file is not None:
                    csv_file.write(",".join(str(data[column]) for column in CSV_COLUMNS) + "\n")
                    csv_file.flush()
                polls += 1
            if args.duration > 0 and time.time() - started >= args.duration:
                break
            time.sleep(max(0.05, args.interval))
    except KeyboardInterrupt:
        pass
    finally:
        if csv_file is not None:
            csv_file.close()

    print(f"polls={polls} failures={failures}", file=sys.stderr)
    return 0 if failures == 0 and polls > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
