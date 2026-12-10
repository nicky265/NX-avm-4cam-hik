#!/usr/bin/env python3
"""Rebuild the cylindrical LUT in Python (parity with src/lut.cpp) and write
variant calibration dirs with different blend widths / angle caps."""
import argparse, os, shutil, struct
import numpy as np
import cv2

def load_calib(cam_dir):
    fs = cv2.FileStorage(os.path.join(cam_dir, 'intrinsics.yml'), cv2.FILE_STORAGE_READ)
    K = fs.getNode('K').mat(); D = fs.getNode('D').mat().ravel()
    W = int(fs.getNode('image_width').real()); H = int(fs.getNode('image_height').real())
    cc = fs.getNode('circle_center').mat().ravel()
    cr = fs.getNode('circle_radius').real(); fold = fs.getNode('fold_radius').real()
    fs.release()
    fs = cv2.FileStorage(os.path.join(cam_dir, 'extrinsics.yml'), cv2.FILE_STORAGE_READ)
    R = fs.getNode('R_cw').mat()
    fs.release()
    return dict(K=K, D=D, W=W, H=H, cc=cc, cr=cr, fold=fold, R=R)

def build(cam, out_w, out_h, fov_deg=360.0, sigma_deg=35.0, theta_cap_deg=None):
    fov = np.deg2rad(fov_deg); focal = out_w / fov
    sigma = np.deg2rad(max(1e-3, sigma_deg))
    K, D = cam['K'], cam['D']
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    cols = (np.arange(out_w) + 0.5 - 0.5*out_w) / focal
    yv = (np.arange(out_h) + 0.5 - 0.5*out_h) / focal
    Th = np.repeat(cols[None, :], out_h, 0); Y = np.repeat(yv[:, None], out_w, 1)
    d = np.stack([np.sin(Th), Y, np.cos(Th)], -1)
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    xc = d @ cam['R']  # R^T * d
    x, y, z = xc[...,0], xc[...,1], xc[...,2]
    r = np.hypot(x, y)
    th = np.arctan2(r, z)
    t2 = th*th
    dist = 1 + D[0]*t2 + D[1]*t2**2 + D[2]*t2**3 + D[3]*t2**4
    td = th * dist
    rs = np.where(r < 1e-12, 1.0, r)
    u = fx*td*x/rs + cx; v = fy*td*y/rs + cy
    ok = (u >= 0) & (v >= 0) & (u < cam['W']) & (v < cam['H'])
    if cam['cr'] > 0:
        ok &= (u-cam['cc'][0])**2 + (v-cam['cc'][1])**2 <= cam['cr']**2
    if cam['fold'] > 0:
        ok &= td <= cam['fold']
    if theta_cap_deg is not None:
        ok &= th <= np.deg2rad(theta_cap_deg)
    forward = cam['R'] @ np.array([0., 0., 1.])
    cosang = np.clip(d @ forward, -1, 1)
    ang = np.arccos(cosang)
    w = np.exp(-0.5*(ang/sigma)**2)
    w = np.where(ok & (w >= 1e-6), w, 0.0)
    w = w.astype(np.float32)
    mx = np.where(ok & (w > 0), u, -1.0).astype(np.float32)
    my = np.where(ok & (w > 0), v, -1.0).astype(np.float32)
    m = w.max()
    if m > 0: w /= m
    return mx, my, w

def write_bin(path, magic, arr, cam_idx):
    h, w = arr.shape
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sHHiiii', magic, 1, 0, w, h, cam_idx, 0))
        f.write(arr.astype(np.float32).tobytes())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='../Calibration/2027-12-4_1_1840')
    ap.add_argument('--out', default='data/lut-variants')
    ap.add_argument('--sigma', type=float, nargs='+', default=[20.0, 12.0])
    ap.add_argument('--theta-cap', type=float, default=None)
    ap.add_argument('--width', type=int, default=3072)
    ap.add_argument('--height', type=int, default=768)
    a = ap.parse_args()
    cams = [load_calib(os.path.join(a.src, f'camera_{i}')) for i in range(4)]
    # parity check against the shipped LUT
    mx, my, w = build(cams[0], a.width, a.height, 360.0, 35.0)
    def read_bin(p):
        with open(p, 'rb') as f:
            _, _, _, W, H, _, _ = struct.unpack('<4sHHiiii', f.read(24))
            d = np.fromfile(f, dtype=np.float32)
        return W, H, d
    W, H, d = read_bin(os.path.join(a.src, 'camera_0', 'lut.bin'))
    ref_mx, ref_my = d[:W*H].reshape(H, W), d[W*H:].reshape(H, W)
    W2, H2, dw = read_bin(os.path.join(a.src, 'camera_0', 'weight.bin'))
    ref_w = dw[:W2*H2].reshape(H2, W2)
    valid = ref_mx >= 0
    print('parity cam0: max|dmapx|=%.4f max|dmapy|=%.4f  valid_mismatch=%d  max|dweight|=%.2e'
          % (np.abs(mx-ref_mx)[valid].max(), np.abs(my-ref_my)[valid].max(),
             int(((mx >= 0) != valid).sum()), np.abs(w-ref_w)[valid].max()))
    for s in a.sigma:
        name = f's{int(s)}' + (f'_cap{int(a.theta_cap)}' if a.theta_cap else '')
        dst = os.path.join(a.out, name)
        for i, cam in enumerate(cams):
            cd = os.path.join(dst, f'camera_{i}')
            os.makedirs(cd, exist_ok=True)
            for f in ('intrinsics.yml', 'extrinsics.yml'):
                shutil.copy(os.path.join(a.src, f'camera_{i}', f), cd)
            mx, my, w = build(cam, a.width, a.height, 360.0, s, a.theta_cap)
            write_bin(os.path.join(cd, 'lut.bin'), b'PLUT', np.stack([mx, my]), i)
            write_bin(os.path.join(cd, 'weight.bin'), b'PWGT', w, i)
        # partition of unity across cameras
        ws = [read_bin(os.path.join(dst, f'camera_{i}', 'weight.bin'))[2].reshape(a.height, a.width) for i in range(4)]
        S = np.sum(ws, 0)
        print(name, 'coverage holes:', int((S <= 0).sum()), 'sum range: %.4f..%.4f' % (S.min(), S.max()))
        for i in range(4):
            wi = ws[i] / np.where(S > 0, S, 1)
            write_bin(os.path.join(dst, f'camera_{i}', 'weight.bin'), b'PWGT', wi.astype(np.float32), i)
        ws = [read_bin(os.path.join(dst, f'camera_{i}', 'weight.bin'))[2].reshape(a.height, a.width) for i in range(4)]
        S = np.sum(ws, 0)
        print(name, 'normalized sum range: %.5f..%.5f' % (S.min(), S.max()))

if __name__ == '__main__':
    main()
