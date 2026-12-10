#!/usr/bin/env python3
"""Build a variant calibration directory with narrow-ramp blend weights.

The shipped weight.bin blends with a 35 degree Gaussian, which keeps ~50% of the
panorama in a two-camera blend band; near objects (parallax from the 220 mm
camera baseline) then show up as translucent double images.  This tool rewrites
only weight.bin -- lut.bin is reused through a symlink -- so the panorama
geometry is untouched.

    ./tools/lut_weight_ramp.py --src ../Calibration/2027-12-4_1_1840 \
        --dst ../Calibration/2027-12-4_1_1840_ramp8 --ramp 8

weight_k = softmax_k(-theta_k / ramp)   (theta_k = field angle of camera k)
so the transition between two cameras spans roughly 2*ramp degrees instead of
the ~90 degrees a sigma=35 Gaussian produces.
"""
import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lut_audit as A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='source calibration directory')
    ap.add_argument('--dst', required=True, help='destination (created)')
    ap.add_argument('--ramp', type=float, default=8.0, help='ramp width in degrees')
    ap.add_argument('--cameras', type=int, default=4)
    args = ap.parse_args()

    angles = []
    for cam in range(args.cameras):
        raw = A.read_lut(f'{args.src}/camera_{cam}/lut.bin')
        k, d, _w, _h, _cc, _r = A.read_intrinsics(f'{args.src}/camera_{cam}/intrinsics.yml')
        angles.append(A.field_angle(raw[2], raw[3], k, d))
    angle = np.nan_to_num(np.stack(angles), nan=1e9)

    weight = np.exp(-angle / np.radians(args.ramp))
    weight[angle > 1e8] = 0.0
    total = weight.sum(axis=0, keepdims=True)
    weight = weight / np.maximum(total, 1e-12)
    # Drop cameras whose share is invisible (1e-3 of the pixel's weight); this keeps the
    # stitcher from iterating over them, but it must never leave a pixel uncovered -- a
    # lone camera at theta > 55 deg would otherwise fall below the cut and turn black.
    weight[weight < 1e-3] = 0.0
    total = weight.sum(axis=0)
    lonely = total <= 0
    if lonely.any():
        best = np.argmin(angle, axis=0)
        ly, lx = np.nonzero(lonely)
        weight[best[ly, lx], ly, lx] = 1.0
        print(f'restored coverage on {len(ly)} pixels ({100 * lonely.mean():.2f}%)')
    weight /= np.maximum(weight.sum(axis=0, keepdims=True), 1e-12)

    for cam in range(args.cameras):
        out = f'{args.dst}/camera_{cam}'
        os.makedirs(out, exist_ok=True)
        for name in ('intrinsics.yml', 'extrinsics.yml'):
            shutil.copy(f'{args.src}/camera_{cam}/{name}', f'{out}/{name}')
        link = f'{out}/lut.bin'
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(f'{args.src}/camera_{cam}/lut.bin'), link)
        A.write_weight(f'{out}/weight.bin', weight[cam], camera=cam)
        valid = weight[cam] > 1e-3
        print(f'camera {cam}: weight written, valid {100 * valid.mean():.2f}%')

    band = (weight > 0.25).sum(axis=0) >= 2
    print(f'blend band (two cameras > 0.25): {100 * band.mean():.2f}% of the panorama')
    print(f'wrote {args.dst}')


if __name__ == '__main__':
    main()
