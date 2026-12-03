#!/usr/bin/env bash
# tune_usb.sh -- idempotent USB / power tuning for the hik-quad camera path.
#
# Everything this script changes is printed with the exact command, verified
# afterwards, and has a documented rollback (see the summary at the end).
#
# Usage:
#   scripts/tune_usb.sh --check                 # report state vs. target, no changes
#   scripts/tune_usb.sh --apply                 # usbfs_memory + udev rule (safe, default targets)
#   scripts/tune_usb.sh --apply --persist       # also persist usbfs_memory across reboot
#   scripts/tune_usb.sh --apply --power max     # additionally nvpmodel -m 0 + jetson_clocks
#   scripts/tune_usb.sh --apply --power restore # restore the pre-apply nvpmodel mode
#   scripts/tune_usb.sh --rollback              # remove udev rule + modprobe.d file, restore power
#
# Options:
#   --usbfs-mb N     target usbfs_memory_mb (default 4000)
#   --power MODE     off (default) | max | restore
#   --persist        write /etc/modprobe.d/99-hikrobot-usbcore.conf so the value
#                    survives reboot (this is the ONLY cold-start-safe method:
#                    usbfs_memory_mb is a module parameter, it is NOT in sysctl)
#   --dry-run        print the commands without running them
#   --quiet          only errors + final summary
#
# Exit code: 0 all requested steps verified, 1 a step failed, 2 usage error.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RULE_FILE=/etc/udev/rules.d/99-hikrobot.rules
MODPROBE_FILE=/etc/modprobe.d/99-hikrobot-usbcore.conf
STATE_DIR=/run/hikquad-tune
STATE_NVPMODEL="$STATE_DIR/nvpmodel-orig"
SYSFS_USBFS=/sys/module/usbcore/parameters/usbfs_memory_mb

ACTION=check
POWER=off
PERSIST=0
DRY=0
QUIET=0
USBFS_MB=4000
FAILED=0

log()  { [[ $QUIET -eq 1 ]] || echo "$*"; }
warn() { echo "WARN: $*" >&2; }
die()  { echo "ERROR: $*" >&2; exit 2; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)    ACTION=check; shift ;;
    --apply)    ACTION=apply; shift ;;
    --rollback) ACTION=rollback; shift ;;
    --usbfs-mb) USBFS_MB="${2:-}"; [[ "$USBFS_MB" =~ ^[0-9]+$ ]] || die "--usbfs-mb needs an integer"; shift 2 ;;
    --power)    POWER="${2:-}"; [[ "$POWER" =~ ^(off|max|restore)$ ]] || die "--power must be off|max|restore"; shift 2 ;;
    --persist)  PERSIST=1; shift ;;
    --dry-run)  DRY=1; shift ;;
    --quiet)    QUIET=1; shift ;;
    -h|--help)  sed -n '2,30p' "$0"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

SUDO=""
if sudo -n true 2>/dev/null; then SUDO="sudo -n"; else die "passwordless sudo is required for tune_usb.sh"; fi

do_cmd() {  # do_cmd <description> <cmd...>
  local what="$1"; shift
  log "\$ $*"
  if [[ $DRY -eq 1 ]]; then log "  (dry-run)"; return 0; fi
  "$@"
}

pass() { log "  PASS: $*"; }
fail() { echo "  FAIL: $*" >&2; FAILED=1; }

camera_nodes() {
  # usb device nodes whose idVendor is 2bdf, as /dev/bus/usb/BBB/DDD
  local dev
  for dev in /sys/bus/usb/devices/*; do
    [[ -r "$dev/idVendor" ]] || continue
    [[ "$(cat "$dev/idVendor" 2>/dev/null)" == "2bdf" ]] || continue
    printf '/dev/bus/usb/%03d/%03d\n' \
      "$(cat "$dev/busnum" 2>/dev/null)" "$(cat "$dev/devnum" 2>/dev/null)"
  done
}

check_usbfs() {
  local cur target
  cur=$(cat "$SYSFS_USBFS" 2>/dev/null || echo "?")
  log "usbfs_memory_mb: current=$cur target=$USBFS_MB"
  if [[ "$cur" == "$USBFS_MB" ]]; then
    pass "usbfs_memory_mb == $USBFS_MB"
  else
    warn "usbfs_memory_mb is $cur, target $USBFS_MB (run --apply)"
    return 1
  fi
}

apply_usbfs() {
  log "== step: usbfs_memory_mb =="
  local cur; cur=$(cat "$SYSFS_USBFS" 2>/dev/null || echo "")
  if [[ "$cur" == "$USBFS_MB" ]]; then
    pass "already $USBFS_MB (no change)"
  else
    do_cmd "set usbfs_memory_mb" bash -c "echo $USBFS_MB | $SUDO tee $SYSFS_USBFS >/dev/null" || fail "cannot write $SYSFS_USBFS"
    cur=$(cat "$SYSFS_USBFS" 2>/dev/null || echo "")
    [[ "$cur" == "$USBFS_MB" ]] && pass "usbfs_memory_mb now $cur" || fail "usbfs_memory_mb still $cur"
  fi
  if [[ $PERSIST -eq 1 ]]; then
    local content="options usbcore usbfs_memory_mb=$USBFS_MB"
    if [[ -f "$MODPROBE_FILE" ]] && [[ "$(cat "$MODPROBE_FILE")" == "$content" ]]; then
      pass "persisted config unchanged ($MODPROBE_FILE)"
    else
      printf '%s\n' "$content" | $SUDO tee "$MODPROBE_FILE" >/dev/null || fail "cannot write $MODPROBE_FILE"
      [[ "$(cat "$MODPROBE_FILE" 2>/dev/null)" == "$content" ]] && pass "persisted: $content" || fail "persist verify failed"
    fi
  fi
  log "  rollback: echo 2000 | sudo tee $SYSFS_USBFS   (or the original value you noted)"
}

UDEV_CONTENT='# Hikrobot MV-CB060 (USB3 Vision) -- stable access for usbfs.
# Installed by hik-quad_gpu scripts/tune_usb.sh. Late-ordered (99) so it wins
# over 80-drivers-SDK-2bdf.rules; matching on ATTR (device) is stricter than ATTRS.
ACTION=="add|change", SUBSYSTEM=="usb", ATTR{idVendor}=="2bdf", ATTR{idProduct}=="0001", MODE="0666", GROUP="plugdev", TAG+="uaccess"'

check_udev() {
  log "udev rule: $RULE_FILE"
  if [[ -f "$RULE_FILE" ]] && grep -q 'idVendor}=="2bdf"' "$RULE_FILE"; then
    pass "rule present"
  else
    warn "rule missing (run: scripts/tune_usb.sh --apply)"; return 1
  fi
  local node mode
  for node in $(camera_nodes); do
    mode=$(stat -c '%a' "$node" 2>/dev/null || echo "missing")
    if [[ "$mode" == "666" ]]; then pass "$node mode 0666"
    else warn "$node mode $mode (expected 666; replug/trigger may be needed)"; fi
  done
}

apply_udev() {
  log "== step: udev rule =="
  if [[ -f "$RULE_FILE" ]] && [[ "$(cat "$RULE_FILE")" == "$UDEV_CONTENT" ]]; then
    pass "rule unchanged"
  else
    printf '%s\n' "$UDEV_CONTENT" | $SUDO tee "$RULE_FILE" >/dev/null || fail "cannot write $RULE_FILE"
  fi
  do_cmd "reload rules" $SUDO udevadm control --reload-rules || fail "udevadm control --reload-rules"
  # Re-run rules for every camera device (change action re-applies MODE/GROUP).
  local dev
  for dev in /sys/bus/usb/devices/*; do
    [[ -r "$dev/idVendor" ]] || continue
    [[ "$(cat "$dev/idVendor" 2>/dev/null)" == "2bdf" ]] || continue
    do_cmd "trigger ${dev##*/}" $SUDO udevadm trigger --action=change "$dev" || fail "udevadm trigger ${dev##*/}"
  done
  sleep 0.3
  local node mode ok=1
  for node in $(camera_nodes); do
    mode=$(stat -c '%a' "$node" 2>/dev/null || echo "missing")
    if [[ "$mode" == "666" ]]; then pass "$node mode 0666"
    else fail "$node mode $mode after trigger"; ok=0; fi
  done
  [[ $ok -eq 1 ]] && log "  cold-start note: rule is on disk; after boot udev applies it on device add."
  log "  rollback: sudo rm -f $RULE_FILE && sudo udevadm control --reload-rules"
}

check_power() {
  local mode; mode=$(nvpmodel -q 2>/dev/null | head -1)
  log "power: nvpmodel mode: ${mode:-unknown}; power mode request: $POWER"
  if command -v jetson_clocks >/dev/null 2>&1; then
    $SUDO jetson_clocks --show 2>/dev/null | sed -n '1,12p' | sed 's/^/  /'
  fi
  return 0
}

save_nvpmodel() {
  local cur
  local name id
  name=$(nvpmodel -q 2>/dev/null | head -1 | awk '{print $NF}')
  id=$(nvpmodel -q 2>/dev/null | tail -1)
  if [[ -n "$id" ]] && [[ ! -f "$STATE_NVPMODEL" ]]; then
    do_cmd "save current nvpmodel ($id $name)" bash -c "mkdir -p $STATE_DIR && printf '%s %s\n' '$id' '$name' | $SUDO tee $STATE_NVPMODEL >/dev/null"
  fi
}

apply_power_max() {
  log "== step: nvpmodel max + jetson_clocks =="
  command -v nvpmodel >/dev/null 2>&1 || { fail "nvpmodel not found"; return; }
  save_nvpmodel
  local cur; cur=$(nvpmodel -q 2>/dev/null | head -1 | awk '{print $NF}')
  if [[ "$cur" == "MAXN" ]]; then
    pass "nvpmodel already MAXN"
  else
    # mode 0 is MAXN on Orin NX; on this L4T build the switch may need a reboot
    # (nvpmodel exits 234 with "Reboot required" -- never reboot silently).
    local out="" rc=0
    if [[ $DRY -eq 1 ]]; then
      log "\$ $SUDO nvpmodel -m 0  (dry-run)"
    else
      out=$($SUDO nvpmodel -m 0 2>&1); rc=$?
      [[ -n "$out" ]] && printf '%s\n' "$out" | sed 's/^/  /'
    fi
    cur=$(nvpmodel -q 2>/dev/null | head -1 | awk '{print $NF}')
    if [[ "$cur" == "MAXN" ]]; then
      pass "nvpmodel now MAXN"
    elif [[ "$out" == *"Reboot required"* ]] || [[ "$out" == *"reboot"* ]]; then
      fail "nvpmodel -m 0 needs a reboot on this L4T build; NOT applied (mode stays $cur)."
      warn "MAXN 未生效：要么重启后生效，要么保持 15W（CPU 已可跑满 1420.8 MHz，见 jetson_clocks --show）。"
    else
      fail "nvpmodel -m 0 failed (rc=$rc, mode=$cur)"
    fi
  fi
  if [[ "$(nvpmodel -q 2>/dev/null | head -1 | awk '{print $NF}')" == "MAXN" ]]; then
    if command -v jetson_clocks >/dev/null 2>&1; then
      $SUDO jetson_clocks --store >/dev/null 2>&1 || true   # save pre-pin clocks for --restore
      do_cmd "jetson_clocks" $SUDO jetson_clocks || fail "jetson_clocks"
    fi
  else
    warn "skip jetson_clocks: MAXN 未生效；15W 下 pin 时钟不会改善 USB 接收路径，且会拉高 GPU/EMC 功耗。"
  fi
  log "  thermal: $(for z in /sys/class/thermal/thermal_zone*; do t=$(cat "$z/type" 2>/dev/null); v=$(cat "$z/temp" 2>/dev/null); [[ "$t" =~ cpu|tj|gpu ]] && printf '%s=%s ' "$t" "$v"; done)"
  log "  rollback: scripts/tune_usb.sh --power restore"
}

apply_power_restore() {
  log "== step: restore power mode =="
  local id=""
  if [[ -f "$STATE_NVPMODEL" ]]; then
    id=$(awk '{print $1}' "$STATE_NVPMODEL")
    if [[ -n "$id" ]]; then
      do_cmd "nvpmodel -m $id (restore $(cat "$STATE_NVPMODEL"))" $SUDO nvpmodel -m "$id" || fail "nvpmodel -m $id"
      local now; now=$(nvpmodel -q 2>/dev/null | tail -1)
      [[ "$now" == "$id" ]] && pass "nvpmodel restored to mode $id" || fail "nvpmodel is mode $now, wanted $id"
    fi
  else
    warn "no saved original mode in $STATE_NVPMODEL; nothing to restore"
  fi
  if command -v jetson_clocks >/dev/null 2>&1; then
    do_cmd "jetson_clocks --restore" $SUDO jetson_clocks --restore || warn "jetson_clocks --restore failed"
    # belt and braces: jetson_clocks may leave GPC/EMC pinned if it had no saved state
    if [[ -w /sys/class/devfreq/bwmgr/min_freq ]]; then
      echo 204000000 | $SUDO tee /sys/class/devfreq/bwmgr/min_freq >/dev/null 2>&1 || true
    fi
  fi
}

rollback_all() {
  log "== rollback =="
  if [[ -f "$RULE_FILE" ]]; then
    do_cmd "remove rule" $SUDO rm -f "$RULE_FILE"
    do_cmd "reload rules" $SUDO udevadm control --reload-rules
  fi
  if [[ -f "$MODPROBE_FILE" ]]; then
    do_cmd "remove modprobe.d" $SUDO rm -f "$MODPROBE_FILE"
  fi
  apply_power_restore
  log "note: a reboot is required for the modprobe.d removal to take effect on the module value."
}

log "tune_usb.sh action=$ACTION target_usbfs_mb=$USBFS_MB power=$POWER persist=$PERSIST $(date '+%F %T')"
case "$ACTION" in
  check)
    check_usbfs; check_udev; check_power
    ;;
  apply)
    apply_usbfs; apply_udev
    case "$POWER" in
      max) apply_power_max ;;
      restore) apply_power_restore ;;
      off) check_power || true ;;
    esac
    ;;
  rollback)
    rollback_all
    ;;
esac

if [[ $FAILED -eq 0 ]]; then
  log "RESULT: PASS ($(date '+%F %T'))"
  exit 0
else
  log "RESULT: FAIL ($(date '+%F %T'))"
  exit 1
fi
