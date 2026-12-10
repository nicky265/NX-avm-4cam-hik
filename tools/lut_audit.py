#!/usr/bin/env python3
"""Audit / improve the shipped hik-quad LUT without touching its geometry.

Facts: the blend weight the builder writes is exp(-0.5*(theta_cam/sigma)^2)
where theta_cam is the field angle of the source pixel, i.e. it only depends on
the LUT mapping and the camera intrinsics.  The shipped lut.bin therefore fixes
the geometry; only weight.bin needs to be rewritten to change the blend.

    lut_audit.py --calib DIR --frames DIR --sigma 20 --sigma 12 --out DIR
"""
import argparse
import copy
import json
import os
import struct
import shutil

import cv2
import numpy as np

MAGIC = b'PLUT'


def read_bin(path):
    with open(path, 'rb') as stream:
        magic, version, dtype, w, h, cam, reserved = struct.unpack('<4sHHiiii', stream.read(24))
        assert magic == MAGIC, path
        data = np.fromfile(stream, dtype=np.float32)
    return w, h, data


def read_lut(path):
    w, h, data = read_bin(path)
    n = w * h
    return w, h, data[:n].reshape(h, w), data[n:2 * n].reshape(h, w)


def read_weight(path):
    with open(path, 'rb') as stream:
        magic, version, dtype, w, h, cam, reserved = struct.unpack('<4sHHiiii', stream.read(24))
        assert magic == b'PWGT', path
        data = np.fromfile(stream, dtype=np.float32)
    return data[:w * h].reshape(h, w)


def write_weight(path, weight, camera=0):
    h, w = weight.shape
    with open(path, 'wb') as stream:
        stream.write(struct.pack('<4sHHiiii', b'PWGT', 1, 0, w, h, camera, 0))
        np.ascontiguousarray(weight, dtype=np.float32).tofile(stream)


def read_intrinsics(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    k = fs.getNode('K').mat()
    d = fs.getNode('D').mat()
    width = int(fs.getNode('image_width').real())
    height = int(fs.getNode('image_height').real())
    center = fs.getNode('circle_center').mat().reshape(-1)
    cx, cy = float(center[0]), float(center[1])
    radius = float(fs.getNode('circle_radius').real())
    fs.release()
    return k, d.reshape(-1), width, height, (cx, cy), radius


def td_of_theta(theta, d):
    return theta * (1 + d[0] * theta ** 2 + d[1] * theta ** 4 + d[2] * theta ** 6
                    + d[3] * theta ** 8)


def field_angle(mapx, mapy, k, d):
    """theta_cam of every valid LUT sample (the angle the builder weights on)."""
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    un = (mapx - cx) / fx
    vn = (mapy - cy) / fy
    td = np.hypot(un, vn).astype(np.float64)
    grid = np.linspace(0.0, 1.95, 4000)
    td_grid = td_of_theta(grid, d)
    theta = np.interp(np.clip(td, 0.0, td_grid.max()), td_grid, grid)
    theta[mapx < 0] = np.nan
    return theta


def weights_from_angles(angles, sigma, cap_deg):
    w = np.exp(-0.5 * (angles / np.radians(sigma)) ** 2)
    w[~np.isfinite(angles)] = 0.0
    if cap_deg:
        w[~(angles <= np.radians(cap_deg))] = 0.0
    return w


def render_layers(frames, maps, w, h):
    layers = []
    for image, (mapx, mapy) in zip(frames, maps):
        layer = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        valid = mapx >= 0
        layers.append((layer.astype(np.float32), valid))
    return layers


def phase_shift(a, b, mask):
    """Shift that maps b onto a, over the masked area."""
    gray_a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) * (mask > 0)
    gray_b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) * (mask > 0)
    win = cv2.createHanningWindow((gray_a.shape[1], gray_a.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(gray_a, gray_b, win)
    return dx, dy, response


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--calib', default='../Calibration/2027-12-4_1_1840')
    parser.add_argument('--frames', default='data/audit-1840')
    parser.add_argument('--sigmas', default='20,12')
    parser.add_argument('--cap', type=float, default=0.0)
    parser.add_argument('--out', default='/tmp/lut-variants')
    args = parser.parse_args()

    cameras = 4
    maps, angles, weights = [], [], []
    for camera in range(cameras):
        directory = os.path.join(args.calib, 'camera_%d' % camera)
        k, d, width, height, center, radius = read_intrinsics(os.path.join(directory, 'intrinsics.yml'))
        w, h, mapx, mapy = read_lut(os.path.join(directory, 'lut.bin'))
        angle = field_angle(mapx, mapy, k, d)
        angles.append(angle)
        weights.append(read_weight(os.path.join(directory, 'weight.bin')))
        maps.append((mapx, mapy))
        print('camera %d: %dx%d theta %.1f..%.1f deg, weight sum %.4f'
              % (camera, w, h, np.degrees(np.nanmin(angle)), np.degrees(np.nanmax(angle)),
                 float(weights[-1].sum())))

    # How much of the ideal fisheye disc survives the sensor ROI crop?
    yy, xx = np.mgrid[0:height, 0:width]
    inside = (xx + 0.5 - center[0]) ** 2 + (yy + 0.5 - center[1]) ** 2 <= radius ** 2
    full = np.pi * radius ** 2
    lost = full - inside.sum()
    print('\nfisheye disc: %.1f%% of %dx%d sensor, %.1f%% of the disc is outside the'
          ' sensor ROI (%d px)' % (100.0 * inside.mean(), width, height,
                                   100.0 * lost / full, int(lost)))

    frames = [cv2.imread(os.path.join(args.frames, 'cam%d.png' % c)) for c in range(cameras)]
    layers = render_layers(frames, maps, w, h)

    # --- photometry: median gain of camera k+1 relative to k over the overlap
    print('\npair  overlap_px  gain(k+1/k)  p25..p75        shift_dx dy resp')
    for pair in range(cameras):
        nxt = (pair + 1) % cameras
        common = layers[pair][1] & layers[nxt][1]
        la = cv2.cvtColor(layers[pair][0], cv2.COLOR_BGR2GRAY)
        lb = cv2.cvtColor(layers[nxt][0], cv2.COLOR_BGR2GRAY)
        lum_tot = la + lb
        use = common & (lum_tot > 40) & (lum_tot < 400)
        ratio = (lb[use] + 1.0) / (la[use] + 1.0)
        p25, p50, p75 = np.percentile(ratio, [25, 50, 75])
        roi = np.zeros_like(lum_tot, dtype=np.uint8)
        roi[use] = 255
        dx, dy, resp = phase_shift(layers[pair][0], layers[nxt][0], roi)
        print('%d->%d %9d  %6.3f       %.3f..%.3f  %6.2f %6.2f %.3f'
              % (pair, nxt, int(use.sum()), p50, p25, p75, dx, dy, resp))

    # --- vertical scale of the mapping (rows per degree), to expose a kink
    print('\nvertical scale (deg/row) per band, camera 0, column %d' % (w // 2))
    k0 = read_intrinsics(os.path.join(args.calib, 'camera_0', 'intrinsics.yml'))[0]
    d0 = read_intrinsics(os.path.join(args.calib, 'camera_0', 'intrinsics.yml'))[1]
    theta = angles[0][:, w // 2]
    span = max(24, h // 10)
    bands = [(lo, min(lo + span, h)) for lo in range(0, h, span)]
    slopes = []
    for lo, hi in bands:
        band = theta[lo:hi]
        finite = np.isfinite(band)
        if np.count_nonzero(finite) < 6:
            continue
        slope = np.polyfit(np.arange(lo, hi)[finite], np.degrees(band[finite]), 1)[0]
        slopes.append((lo, hi, slope))
        print('  rows %3d..%3d  %+.4f deg/row' % (lo, hi, slope))
    if len(slopes) > 1:
        jumps = [abs(slopes[i + 1][2] - slopes[i][2]) for i in range(len(slopes) - 1)]
        print('  max |slope jump| between adjacent bands: %.4f deg/row at band %d'
              % (max(jumps), int(np.argmax(jumps))))

    # --- rewrite weight.bin for alternative sigmas, keep lut.bin untouched
    os.makedirs(args.out, exist_ok=True)
    for sigma in [float(s) for s in args.sigmas.split(',') if s]:
        directory = os.path.join(args.out, 'sigma%.0f' % sigma)
        os.makedirs(directory, exist_ok=True)
        total = np.zeros((h, w), dtype=np.float64)
        wl = []
        for camera in range(cameras):
            weight = weights_from_angles(angles[camera], sigma, args.cap)
            wl.append(weight)
            total += weight
        covered = total > 0
        print('\nsigma %.0f: coverage %.2f%%, single camera %.2f%%, mean cameras/px %.2f'
              % (sigma, 100.0 * covered.mean(),
                 100.0 * ((total > 0).sum() - (np.count_nonzero(np.sum(
                     [w_ > 1e-6 for w_ in wl], axis=0) > 1)) ) / float(w * h),
                 float(np.sum([w_ > 1e-6 for w_ in wl], axis=0)[covered].mean())))
        for camera in range(cameras):
            source = os.path.join(args.calib, 'camera_%d' % camera)
            target = os.path.join(directory, 'camera_%d' % camera)
            os.makedirs(target, exist_ok=True)
            for name in ('intrinsics.yml', 'extrinsics.yml', 'lut.bin'):
                if not os.path.exists(os.path.join(target, name)):
                    os.symlink(os.path.abspath(os.path.join(source, name)),
                               os.path.join(target, name))
            normalized = np.where(covered, wl[camera] / np.maximum(total, 1e-9), 0.0)
            write_weight(os.path.join(target, 'weight.bin'), normalized.astype(np.float32))


if __name__ == '__main__':
    main()
