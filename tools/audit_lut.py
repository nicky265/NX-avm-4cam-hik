#!/usr/bin/env python3
"""Audit a cylindrical fisheye LUT set: coverage, sampling density, seam
alignment (measured on a captured 4-camera frame set) and photometry."""
import argparse, json, os, struct
import numpy as np
import cv2

def load_bin(path):
    with open(path, 'rb') as f:
        magic, ver, dt, w, h, cam, res = struct.unpack('<4sHHiiii', f.read(24))
        data = np.fromfile(f, dtype=np.float32)
    n = w * h
    second = data[n:].reshape(h, w) if data.size >= 2 * n else None
    return w, h, data[:n].reshape(h, w), second

def read_yaml_mat(fs, node):
    return fs.getNode(node).mat() if hasattr(fs, 'getNode') else None

def load_calib(root, n=4):
    cams = []
    for i in range(n):
        d = os.path.join(root, f'camera_{i}')
        with open(os.path.join(d, 'intrinsics.yml')) as f:
            intr_txt = f.read()
        with open(os.path.join(d, 'extrinsics.yml')) as f:
            extr_txt = f.read()
        temp = {}
        # cv2.FileStorage reads from file only; write temp copies untouched
        fs = cv2.FileStorage(os.path.join(d, 'intrinsics.yml'), cv2.FILE_STORAGE_READ)
        K = fs.getNode('K').mat(); D = fs.getNode('D').mat()
        W = int(fs.getNode('image_width').real()); H = int(fs.getNode('image_height').real())
        cc = fs.getNode('circle_center').mat().ravel()
        cr = fs.getNode('circle_radius').real(); fold = fs.getNode('fold_radius').real()
        fs.release()
        fs = cv2.FileStorage(os.path.join(d, 'extrinsics.yml'), cv2.FILE_STORAGE_READ)
        R = fs.getNode('R_cw').mat(); T = fs.getNode('T_cw').mat().ravel()
        ang = fs.getNode('center_angle_deg').real()
        fs.release()
        cams.append(dict(K=K, D=D.ravel(), W=W, H=H, cc=cc, cr=cr, fold=fold, R=R, T=T, angle=ang))
    return cams

def theta_of_theta_d(td, D):
    # invert td = theta * (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8)
    lo, hi = np.zeros_like(td, dtype=np.float64), np.full_like(td, np.pi, dtype=np.float64)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        t2 = mid * mid
        d = 1 + D[0]*t2 + D[1]*t2**2 + D[2]*t2**3 + D[3]*t2**4
        lower = mid * d < td
        lo = np.where(lower, mid, lo); hi = np.where(lower, hi, mid)
    return 0.5 * (lo + hi)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', default='../Calibration/2027-12-4_1_1840')
    ap.add_argument('--frames', default='data/audit-1840')
    ap.add_argument('--out', default='output/lut-audit')
    ap.add_argument('--width', type=int, default=3072)
    ap.add_argument('--height', type=int, default=768)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    W, H = a.width, a.height
    focal = W / (2 * np.pi)
    cams = load_calib(a.calib)
    lut = [load_bin(os.path.join(a.calib, f'camera_{i}', 'lut.bin')) for i in range(4)]
    wgt = [load_bin(os.path.join(a.calib, f'camera_{i}', 'weight.bin')) for i in range(4)]
    report = {}
    # panorama grid -> unit direction
    cols = np.arange(W); rows = np.arange(H)
    theta = (cols + 0.5 - 0.5*W) / focal
    yv = (rows + 0.5 - 0.5*H) / focal
    dirs = np.stack(np.meshgrid(np.sin(theta), yv), -1)
    dirs = np.concatenate([dirs, np.cos(theta)[None, :].repeat(H, 0)[..., None]], -1)
    dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
    elev = np.degrees(np.arctan(yv))[:, None].repeat(W, 1)
    azim = np.degrees(theta)[None, :].repeat(H, 0)

    valid = np.zeros((4, H, W), bool)
    J = np.full((4, H, W), np.nan)
    theta_used = np.full((4, H, W), np.nan)
    report['per_camera'] = []
    for i in range(4):
        mx, my = lut[i][2], lut[i][3]
        wi = wgt[i][2]
        v = mx >= 0
        valid[i] = v
        # source sampling area ratio |J|
        du = np.gradient(mx, axis=1); dv = np.gradient(mx, axis=0)
        du2 = np.gradient(my, axis=1); dv2 = np.gradient(my, axis=0)
        Jj = np.abs(du*dv2 - dv*du2)
        J[i] = Jj
        c = cams[i]
        td = np.hypot((mx - c['K'][0,2]) / c['K'][0,0], (my - c['K'][1,2]) / c['K'][1,1])
        th = theta_of_theta_d(np.clip(td, 0, 3), c['D'])
        theta_used[i] = th
        nz = v & (Jj > 0)
        report['per_camera'].append(dict(
            camera=i,
            center_angle_deg=round(c['angle'], 3),
            valid_pct=round(100*v.mean(), 2),
            mapx_range=[round(float(mx[v].min()),1), round(float(mx[v].max()),1)],
            mapy_range=[round(float(my[v].min()),1), round(float(my[v].max()),1)],
            weight_max=round(float(wi.max()),4),
            weight_sum_on_valid=round(float(wi[v].mean()),4),
            theta_used_max_deg=round(float(np.degrees(theta_used[i][v].max())),2),
            theta_used_p99_deg=round(float(np.degrees(np.percentile(theta_used[i][v],99))),2),
            jacobian_p5=round(float(np.percentile(Jj[nz],5)),3),
            jacobian_p50=round(float(np.percentile(Jj[nz],50)),3),
            jacobian_p95=round(float(np.percentile(Jj[nz],95)),3),
        ))
    cov = valid.sum(0)
    wsum = np.stack([wgt[i][2] for i in range(4)]).sum(0)
    # blend width: pixels where both top-2 weights are in (0.2, 0.8)
    sortedw = -np.sort(-np.stack([wgt[i][2] for i in range(4)]), axis=0)
    report['coverage'] = dict(
        pixels_no_camera=int((cov == 0).sum()),
        pixels_one_camera=int((cov == 1).sum()),
        pixels_two_cameras=int((cov == 2).sum()),
        pixels_more=int((cov > 2).sum()),
        weight_sum_min=round(float(wsum.min()), 5),
        weight_sum_max=round(float(wsum.max()), 5),
        balanced_blend_pct=round(100*float(((sortedw[0] > 0.2) & (sortedw[1] > 0.2)).mean()), 2),
        single_camera_pct=round(100*float((cov == 1).mean()), 2),
    )
    # where single-camera coverage lives (rows/elevation)
    single = cov == 1
    if single.any():
        rows_single = np.where(single.any(1))[0]
        report['coverage']['single_camera_elev_range_deg'] = [round(float(elev[rows_single.min(),0]),1), round(float(elev[rows_single.max(),0]),1)]
        report['coverage']['single_camera_rows'] = [int(rows_single.min()), int(rows_single.max())]
    # effective sampling density, weight-averaged
    wsum_safe = np.where(wsum > 0, wsum, 1)
    Jw = np.nansum(np.stack([np.where(valid[i], J[i], 0) * wgt[i][2] for i in range(4)]), 0) / wsum_safe
    report['sampling'] = dict(jac_p1=round(float(np.percentile(Jw, 1)),3),
                              jac_p5=round(float(np.percentile(Jw, 5)),3),
                              jac_p50=round(float(np.percentile(Jw, 50)),3),
                              upsampled_pct=round(100*float((Jw < 0.7).mean()),2),
                              severe_upsample_pct=round(100*float((Jw < 0.4).mean()),2))
    # where the upsampled regions are
    ups = Jw < 0.7
    if ups.any():
        rr = np.where(ups.any(1))[0]; cc2 = np.where(ups.any(0))[0]
        report['sampling']['upsampled_rows'] = [int(rr.min()), int(rr.max())]
        report['sampling']['upsampled_cols'] = [int(cc2.min()), int(cc2.max())]

    # ---- image based analysis ----
    imgs = {}
    for i in range(4):
        im = cv2.imread(os.path.join(a.frames, f'cam{i}.png'))
        if im is None: raise SystemExit(f'missing cam{i}.png')
        imgs[i] = im
    layers = []
    for i in range(4):
        mx, my = lut[i][2], lut[i][3]
        mi = np.where(lut[i][2] >= 0, mx, 0).astype(np.float32)
        mj = np.where(lut[i][2] >= 0, my, 0).astype(np.float32)
        lay = cv2.remap(imgs[i], mi, mj, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        layers.append(lay)
    gray = [cv2.cvtColor(l, cv2.COLOR_BGR2GRAY).astype(np.float32) for l in layers]
    # photometry: mean gray per camera on its confident area
    photo = []
    for i in range(4):
        m = valid[i] & (wgt[i][2] > 0.9)
        photo.append(dict(camera=i, mean_gray=round(float(gray[i][m].mean()),2), n=int(m.sum())))
    report['photometry'] = photo

    # pairwise seam measurement by block template matching
    order = [0, 3, 2, 1]  # around the ring (angles 0, 90.6, 179.7, -89.6)
    pairs = []
    absJ = lambda i: J[i]
    for k in range(4):
        A, B = order[k], order[(k+1) % 4]
        ov = valid[A] & valid[B] & (wgt[A][2] > 0.02) & (wgt[B][2] > 0.02)
        if ov.sum() < 1000: continue
        ys, xs = np.where(ov)
        blocks = []
        BW, BH = 96, 72
        for cy in range(H//2, H, BH):
            row = []
            for cx in range(BW//2, W, BW):
                y0, y1 = max(0, cy-BH//2), min(H, cy+BH//2)
                x0, x1 = max(0, cx-BW//2), min(W, cx+BW//2)
                m = ov[y0:y1, x0:x1]
                if m.mean() < 0.7:  # need clean overlap
                    continue
                pa = gray[A][y0:y1, x0:x1]
                # search window in B
                pad = 40
                sy0, sy1 = max(0, y0-pad), min(H, y1+pad)
                sx0, sx1 = max(0, x0-pad), min(W, x1+pad)
                sb = gray[B][sy0:sy1, sx0:sx1]
                if sb.shape[0] < pa.shape[0]+4 or sb.shape[1] < pa.shape[1]+4: continue
                res = cv2.matchTemplate(sb, pa, cv2.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv2.minMaxLoc(res)
                if mv < 0.5: continue
                dx = (sx0 + ml[0]) - x0
                dy = (sy0 + ml[1]) - y0
                row.append((cx, cy, dx, dy, mv))
            if row: blocks.append(row)
        if not blocks: continue
        vals = np.array([[b[2], b[3], b[4]] for r in blocks for b in r])
        deg = 360.0 / W
        pairs.append(dict(a=A, b=B, n=int(len(vals)),
                          dx_p50=round(float(np.percentile(vals[:,0],50)),2),
                          dx_abs_p95=round(float(np.percentile(np.abs(vals[:,0]),95)),2),
                          dy_p50=round(float(np.percentile(vals[:,1],50)),2),
                          dy_abs_p95=round(float(np.percentile(np.abs(vals[:,1]),95)),2),
                          dx_deg_p50=round(float(np.percentile(vals[:,0],50))*deg,2),
                          dy_deg_p50=round(float(np.percentile(vals[:,1],50))*deg,2)))
    report['seam_shifts'] = pairs
    # diagnostic renders
    norm = lambda x: cv2.normalize(np.nan_to_num(x), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, 'coverage_count.png'), (cov*60).astype(np.uint8))
    cv2.imwrite(os.path.join(a.out, 'sampling_jacobian.png'), cv2.applyColorMap(norm(Jw), cv2.COLORMAP_TURBO))
    cv2.imwrite(os.path.join(a.out, 'theta_used_max.png'), cv2.applyColorMap(norm(np.nanmax(theta_used, 0)), cv2.COLORMAP_TURBO))
    lay = layers[0]
    with open(os.path.join(a.out, 'report.json'), 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
