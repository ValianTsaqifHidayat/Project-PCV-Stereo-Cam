import csv
import json
import os

import cv2
import numpy as np

from stereo_utils import StereoSource, build_rect_maps, load_calib, rectify_pair


def make_sgbm(width, num_disp=160, block=5):
    """Buat objek StereoSGBM. width = lebar gambar (setelah disp_scale tidak dipakai di sini)."""
    num_disp = max(16, int(round(num_disp / 16)) * 16)
    block = block if block % 2 == 1 else block + 1
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=block,
        P1=8 * 3 * block ** 2, P2=32 * 3 * block ** 2,
        disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2,
        preFilterCap=63, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def compute_disparity(Lr, Rr, sgbm, scale=1.0):
    """Disparity (piksel, float32, resolusi penuh). scale<1 = hitung di resolusi kecil agar cepat."""
    if scale != 1.0:
        Ls = cv2.resize(Lr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        Rs = cv2.resize(Rr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        Ls, Rs = Lr, Rr
    gl, gr = cv2.cvtColor(Ls, cv2.COLOR_BGR2GRAY), cv2.cvtColor(Rs, cv2.COLOR_BGR2GRAY)
    d = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    if scale != 1.0:
        d = cv2.resize(d, (Lr.shape[1], Lr.shape[0]), interpolation=cv2.INTER_NEAREST) / scale
    d[d < 0] = 0
    return d


def select_roi(img, title="pilih ROI"):
    """Drag kotak dengan mouse lalu ENTER. Kembalikan (x, y, w, h) di koordinat asli."""
    s = 1.0 if img.shape[1] <= 1280 else 1280.0 / img.shape[1]
    view = cv2.resize(img, None, fx=s, fy=s) if s != 1.0 else img
    x, y, w, h = cv2.selectROI(title, view, showCrosshair=False)
    cv2.destroyWindow(title)
    return (int(x / s), int(y / s), int(w / s), int(h / s))


def _largest(mask, min_area=500):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return (lab == i) if st[i, cv2.CC_STAT_AREA] >= min_area else None


def _px_to_cm(px, Z, f):
    return px * Z / f


def cmd_measure(a):
    c = load_calib(a.calib)
    m1, m2, size = build_rect_maps(c)
    Q = c["Q"]
    f = float(c["P1"][0, 0])
    sgbm = make_sgbm(size[0], a.num_disp, a.block)
    os.makedirs(a.out, exist_ok=True)

    src = StereoSource(a.video, a.sbs, a.src2, swap=a.swap)
    fps = src.cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(os.path.join(a.out, "hasil.avi"), cv2.VideoWriter_fourcc(*"XVID"),
                             max(1.0, fps / a.step), size)
    rows, idx = [], 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    while True:
        ok, L, R = src.read()
        if not ok:
            break
        idx += 1
        if idx <= a.start or (idx - a.start - 1) % a.step:
            continue
        Lr, Rr = rectify_pair(L, R, (m1, m2), size)
        disp = compute_disparity(Lr, Rr, sgbm, a.disp_scale)
        Z = cv2.reprojectImageTo3D(disp, Q, handleMissingValues=False)[:, :, 2]
        valid = (disp > a.min_disp) & (Z > a.zmin) & (Z < a.zmax)
        H, W = Z.shape
        vis = Lr.copy()

        # --- ORANG: kedalaman median di kolom tengah-badan, lalu ambil piksel sedepth ---
        core = valid[int(.3 * H):int(.7 * H), int(.35 * W):int(.65 * W)]
        zc = Z[int(.3 * H):int(.7 * H), int(.35 * W):int(.65 * W)][core]
        if len(zc) < 200:
            continue
        # orang = lapisan depth terjauh dari 2 lapisan (objek lebih dekat ke kamera)
        zp = float(np.percentile(zc, 70))
        pm = valid & (np.abs(Z - zp) < a.person_tol)
        pm = cv2.morphologyEx(pm.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        pm = cv2.morphologyEx(pm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        pmask = _largest(pm, 3000)
        if pmask is None:
            continue
        ys, xs = np.where(pmask)
        y0, y1 = int(np.percentile(ys, 0.5)), int(np.percentile(ys, 99.5))
        zp = float(np.median(Z[pmask & valid]))
        if a.height_mode == "norm":
            xc = int(np.median(xs))
            ray0 = np.linalg.inv(c["P1"][:, :3]) @ np.array([xc, y0, 1.0])
            ray1 = np.linalg.inv(c["P1"][:, :3]) @ np.array([xc, y1, 1.0])
            ph = float(np.linalg.norm(ray0 * zp / ray0[2] - ray1 * zp / ray1[2]))
        else:
            ph = _px_to_cm(y1 - y0, zp, f)

        # --- OBJEK: piksel di depan badan (lebih dekat kamera) dalam bbox orang ---
        x0, x1 = int(xs.min()), int(xs.max())
        near = valid & (Z < zp - a.obj_tol) & (Z > zp - 120)
        box = np.zeros_like(near)
        box[y0:y1, max(0, x0 - 60):min(W, x1 + 60)] = True
        box[:int(y0 + 0.2 * (y1 - y0))] = False     # abaikan area kepala
        om = (near & box).astype(np.uint8)
        om = cv2.morphologyEx(om, cv2.MORPH_OPEN, kernel)
        om = cv2.morphologyEx(om, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        omask = _largest(om, 800)
        row = {"frame": idx, "person_Z": zp, "person_H": ph}
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
        txt = f"Orang: {ph:.1f} cm  Z={zp:.0f} cm"
        if omask is not None:
            oy, ox = np.where(omask)
            ox0, ox1 = int(np.percentile(ox, 1)), int(np.percentile(ox, 99))
            oy0, oy1 = int(np.percentile(oy, 1)), int(np.percentile(oy, 99))
            zo_pix = Z[omask & valid]
            zo = float(np.median(zo_pix))
            row.update(obj_Z=zo, obj_W=_px_to_cm(ox1 - ox0, zo, f), obj_H=_px_to_cm(oy1 - oy0, zo, f),
                       obj_D=float(np.percentile(zo_pix, 95) - np.percentile(zo_pix, 5)))
            cv2.rectangle(vis, (ox0, oy0), (ox1, oy1), (0, 165, 255), 2)
            txt += f" | Objek W={row['obj_W']:.1f} H={row['obj_H']:.1f} cm"
        cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        rows.append(row)
        writer.write(vis)
        print(f"frame {idx}: " + txt)
        if not a.no_show:
            cv2.imshow("hasil", cv2.resize(vis, None, fx=a.show_scale, fy=a.show_scale))
            if cv2.waitKey(1) & 0xFF == 27:
                break
    src.release()
    writer.release()
    cv2.destroyAllWindows()
    if not rows:
        raise SystemExit("Tidak ada frame valid. Coba perbesar --person_tol atau cek --start.")

    keys = ["person_Z", "person_H", "obj_Z", "obj_W", "obj_H", "obj_D"]
    summary = {}
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if v:
            summary[k] = {"median": float(np.median(v)), "mean": float(np.mean(v)),
                          "std": float(np.std(v)), "n": len(v)}
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["frame"] + keys)
        wr.writeheader()
        wr.writerows(rows)
    print("\nHasil (median):")
    for k, v in summary.items():
        print(f"  {k:9s}: {v['median']:.2f} cm (std {v['std']:.2f}, n={v['n']})")