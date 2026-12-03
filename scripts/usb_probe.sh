#!/usr/bin/env bash
# usb_probe.sh -- read-only USB / camera / system evidence collector for hik-quad.
#
# Usage:
#   scripts/usb_probe.sh                 # print to stdout
#   scripts/usb_probe.sh --out FILE      # also write everything to FILE
#   scripts/usb_probe.sh --quick         # skip slow/optional sections (lsusb -v, debugfs)
#
# This script never writes to the camera, the USB stack or the system: it only
# reads sysfs / procfs / dmesg / lsusb / udevadm. Every section is timestamped.
# Optional root-only sources are used through `sudo -n` when available; a
# missing privilege is reported, not escalated.
#
# Exit status: 0 if the probe itself ran to completion (individual command
# failures are recorded but not fatal), 2 on usage error.
set -uo pipefail

OUT=""
QUICK=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="${2:-}"; [[ -n "$OUT" ]] || { echo "--out needs a file" >&2; exit 2; }; shift 2 ;;
    --quick) QUICK=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

ts()  { date '+%F %T'; }
sec() { echo; echo "===== $* | $(ts) ====="; }
run() {
  echo "\$ $*"
  "$@" 2>&1
  echo "  (exit=$?)"
}
# sudo only when passwordless sudo already works; never prompt.
SUDO=""
if sudo -n true 2>/dev/null; then SUDO="sudo -n"; fi
runsudo() {
  if [[ -n "$SUDO" ]]; then echo "\$ $SUDO $*"; $SUDO "$@" 2>&1; echo "  (exit=$?)";
  else echo "  [skip] root required: $*"; fi
}

exec > >(if [[ -n "$OUT" ]]; then tee "$OUT"; else cat; fi) 2>&1

sec "usb_probe meta"
echo "time:      $(ts)"
echo "host:      $(hostname)  kernel: $(uname -r)  arch: $(uname -m)"
echo "up:        $(uptime -p 2>/dev/null || uptime)"
echo "cwd:       $(pwd)"
echo "user:      $(id -un) (groups: $(id -Gn))"
[[ -r /etc/nv_tegra_release ]] && sed 's/^/L4T: /' /etc/nv_tegra_release
if command -v nvpmodel >/dev/null 2>&1; then
  echo "nvpmodel:  $(nvpmodel -q 2>&1 | tr '\n' ' ')"
fi
if command -v jetson_clocks >/dev/null 2>&1; then
  runsudo jetson_clocks --show
fi
if command -v dpkg-query >/dev/null 2>&1; then
  dpkg-query -W -f='MVS package: ${Package} ${Version} ${Architecture}\n' 'mvs*' 2>/dev/null
  echo "MVS tree:  $(ls -d /opt/MVS 2>/dev/null || echo missing)  lib: $(ls -d /opt/MVS/lib/* 2>/dev/null | tr '\n' ' ')"
fi

sec "camera / MVS processes"
echo "\$ pgrep -af 'hik_quad_capture|hik_quad_live|MvCameraControl|MvLogServer'"
pgrep -af 'hik_quad_capture|hik_quad_live|MvCameraControl|MvLogServer' 2>/dev/null || echo "  (none)"
echo "\$ fuser -v /tmp/hikq-cam.lock"
fuser -v /tmp/hikq-cam.lock 2>&1 || echo "  (lock free)"

sec "USB topology (lsusb -t)"
run lsusb -t
echo "\$ lsusb | grep -Ei '2bdf|2109'"
lsusb 2>/dev/null | grep -Ei '2bdf|2109' || echo "  (no matching devices)"

sec "USB descriptors for Hikrobot cameras (lsusb -v, filtered)"
if [[ $QUICK -eq 0 ]] && command -v lsusb >/dev/null 2>&1; then
  # The full descriptor dump is long; keep the fields that matter for power,
  # endpoint sizing and interface count.
  lsusb -v -d 2bdf:0001 2>/dev/null | grep -E \
    '^Bus|idVendor|idProduct|bcdUSB|bDeviceClass|bMaxPacketSize0|iManufacturer|iProduct|iSerial|bNumConfigurations|bNumInterfaces|bConfigurationValue|bmAttributes|bMaxPower|bInterfaceNumber|bInterfaceClass|bInterfaceSubClass|bInterfaceProtocol|bNumEndpoints|bEndpointAddress|wMaxPacketSize|bInterval|USB 2\.0|SuperSpeed' \
    | sed 's/^/  /'
  [[ ${PIPESTATUS[0]} -eq 0 ]] || echo "  (lsusb -v unavailable)"
else
  echo "  (skipped)"
fi

sec "sysfs: camera devices on bus 002"
for dev in /sys/bus/usb/devices/2-1.*; do
  [[ -e "$dev/idVendor" ]] || continue
  [[ "$(cat "$dev/idVendor" 2>/dev/null)" == "2bdf" ]] || continue
  echo "--- ${dev##*/} ---"
  printf '  idVendor:Product = %s:%s  serial=%s\n' \
    "$(cat "$dev/idVendor" 2>/dev/null)" "$(cat "$dev/idProduct" 2>/dev/null)" \
    "$(cat "$dev/serial" 2>/dev/null)"
  printf '  busnum=%s devnum=%s speed=%s bNumInterfaces=%s bConfigurationValue=%s\n' \
    "$(cat "$dev/busnum" 2>/dev/null)" "$(cat "$dev/devnum" 2>/dev/null)" \
    "$(cat "$dev/speed" 2>/dev/null)" "$(cat "$dev/bNumInterfaces" 2>/dev/null)" \
    "$(cat "$dev/bConfigurationValue" 2>/dev/null)"
  if [[ -r "$dev/configuration" ]]; then
    grep -E 'bmAttributes|bMaxPower' "$dev/configuration" | sed 's/^/  config: /'
  fi
  for f in power/control power/runtime_status power/runtime_enabled \
           power/autosuspend_delay_ms power/persist power/wakeup power/level; do
    [[ -r "$dev/$f" ]] && printf '  %-28s = %s\n' "$f" "$(cat "$dev/$f" 2>/dev/null)"
  done
  for intf in "$dev":*; do
    [[ -d "$intf" ]] || continue
    driver=$(basename "$(readlink -f "$intf/driver" 2>/dev/null)" 2>/dev/null)
    [[ "$driver" == "." ]] && driver="(none)"
    printf '  interface %-4s driver=%s\n' "${intf##*:}" "${driver:-unknown}"
  done
  echo "  device node: $(ls -l /dev/bus/usb/$(printf '%03d' "$(cat "$dev/busnum" 2>/dev/null)" 2>/dev/null)/$(printf '%03d' "$(cat "$dev/devnum" 2>/dev/null)" 2>/dev/null) 2>/dev/null | awk '{print $1, $3, $4, $NF}')"
done

sec "sysfs: hubs / parents (2-1 and root)"
for dev in /sys/bus/usb/devices/usb2 /sys/bus/usb/devices/2-0:1.0 /sys/bus/usb/devices/2-1; do
  [[ -e "$dev" ]] || continue
  echo "--- $dev ---"
  for f in idVendor idProduct manufacturer product serial speed bNumInterfaces bMaxPower bmAttributes; do
    [[ -r "$dev/$f" ]] && printf '  %-14s = %s\n' "$f" "$(cat "$dev/$f" 2>/dev/null)"
  done
  for f in power/control power/runtime_status; do
    [[ -r "$dev/$f" ]] && printf '  %-20s = %s\n' "$f" "$(cat "$dev/$f" 2>/dev/null)"
  done
done

sec "usbfs / usbcore parameters"
for f in /sys/module/usbcore/parameters/usbfs_memory_mb \
         /sys/module/usbcore/parameters/usbfs_snoop \
         /sys/module/usbcore/parameters/autosuspend; do
  [[ -r "$f" ]] && printf '  %s = %s\n' "${f##*/}" "$(cat "$f" 2>/dev/null)"
done
if [[ -r /proc/meminfo ]]; then
  grep -E 'MemTotal|MemAvailable|Committed_AS' /proc/meminfo | sed 's/^/  /'
fi

sec "udev rules and device permissions"
echo "\$ ls -l /etc/udev/rules.d/*hik* /etc/udev/rules.d/*2bdf* /etc/udev/rules.d/*SDK*"
ls -l /etc/udev/rules.d/*hik* /etc/udev/rules.d/*2bdf* /etc/udev/rules.d/*SDK* 2>/dev/null || echo "  (none)"
for f in /etc/udev/rules.d/*2bdf*.rules /etc/udev/rules.d/99-hikrobot.rules; do
  [[ -f "$f" ]] || continue
  echo "--- $f ---"; sed 's/^/  /' "$f"
done
for node in /dev/bus/usb/002/*; do
  [[ -e "$node" ]] || continue
  stat -c '  %n %A %U:%G major:minor=%t:%T' "$node" 2>/dev/null
done
echo "\$ udevadm info -q property -n /dev/bus/usb/002/003 (first camera node)"
udevadm info -q property -n /dev/bus/usb/002/003 2>/dev/null | grep -E 'ID_VENDOR_ID|ID_MODEL_ID|ID_SERIAL|ID_USB_INTERFACES|DEVNAME|DEVTYPE' | sed 's/^/  /'

sec "dmesg (last 120 lines, ctime)"
if [[ -n "$SUDO" ]]; then
  $SUDO dmesg --ctime 2>/dev/null | tail -120 | sed 's/^/  /'
else
  dmesg --ctime 2>/dev/null | tail -120 | sed 's/^/  /' || journalctl -k -n 120 --no-pager 2>&1 | sed 's/^/  /'
fi

sec "dmesg USB events (whole ring, filtered)"
DMESG_CMD="dmesg"
[[ -n "$SUDO" ]] && DMESG_CMD="$SUDO dmesg"
$DMESG_CMD --ctime 2>/dev/null | grep -Ei 'usb 2-1|tegra-xusb|usbfs|over-current|overcurrent|disconnect|SuperSpeed|hikrobot|2bdf' | tail -80 | sed 's/^/  /' \
  || echo "  (dmesg not readable)"

sec "kernel USB debugfs (usb/devices, 2bdf sections)"
if [[ $QUICK -eq 0 && -n "$SUDO" ]]; then
  $SUDO cat /sys/kernel/debug/usb/devices 2>/dev/null | awk '
    /^T:  Bus=02/ {show=0}
    /^S:  Manufacturer=Hikrobot|^S:  Product=USB3 Vision|Vendor=2bdf|2bdf/ {show=1}
    show {print "  " $0}
  ' | head -120
else
  echo "  (skipped: needs root, or --quick)"
fi

sec "CPU / thermal / frequency"
echo "nproc: $(nproc)"
for cpu in /sys/devices/system/cpu/cpu[0-9]*; do
  [[ -d "$cpu/cpufreq" ]] || continue
  printf '  %s governor=%s cur=%s kHz min=%s max=%s\n' "${cpu##*/}" \
    "$(cat "$cpu/cpufreq/scaling_governor" 2>/dev/null)" \
    "$(cat "$cpu/cpufreq/scaling_cur_freq" 2>/dev/null)" \
    "$(cat "$cpu/cpufreq/scaling_min_freq" 2>/dev/null)" \
    "$(cat "$cpu/cpufreq/scaling_max_freq" 2>/dev/null)"
done
for tz in /sys/class/thermal/thermal_zone*; do
  [[ -r "$tz/temp" ]] || continue
  printf '  thermal %-14s %s = %s mC\n' "${tz##*/}" "$(cat "$tz/type" 2>/dev/null)" "$(cat "$tz/temp" 2>/dev/null)"
done
echo "  loadavg: $(cat /proc/loadavg)"
echo "  pressure(cpu/io): $(grep -E 'some' /proc/pressure/cpu 2>/dev/null) $(grep -E 'some' /proc/pressure/io 2>/dev/null)"

sec "probe finished at $(ts)"
