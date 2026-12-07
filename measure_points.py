import json
import os

import cv2
import numpy as np

from measure import compute_disparity, make_sgbm, select_roi
from stereo_utils import StereoSource, build_rect_maps, load_calib, rectify_pair


def click_points(img, prompts, title="klik titik (ESC = batal)"):
    """Tampilkan gambar, minta klik sebanyak len(prompts). Kembalikan koordinat piksel asli."""
    s = 1.0 if img.shape[1] <= 1280 else 1280.0 / img.shape[1]
    pts = []

    def cb(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < len(prompts):
            pts.append((x / s, y / s))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, cb)
    while len(pts) < len(prompts):
        view = cv2.resize(img, None, fx=s, fy=s) if s != 1.0 else img.copy()
        for px, py in pts:
            cv2.circle(view, (int(px * s), int(py * s)), 4, (0, 0, 255), -1)
        cv2.putText(view, f"{len(pts) + 1}/{len(prompts)}: {prompts[len(pts)]}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(title, view)
        if cv2.waitKey(20) & 0xFF == 27:
            raise SystemExit("Dibatalkan.")
    cv2.destroyWindow(title)
    return pts


def robust_depth(Z, valid, roi):
    """Median kedalaman (cm) di dalam ROI, dengan membuang outlier (MAD)."""
    x, y, w, h = [int(v) for v in roi]
    sub = Z[y:y + h, x:x + w][valid[y:y + h, x:x + w]]
    if len(sub) < 30:
        return np.nan
    med = np.median(sub)
    mad = np.median(np.abs(sub - med))
    sub = sub[np.abs(sub - med) <= max(5.0, 3 * 1.4826 * mad)]
    return float(np.median(sub)) if len(sub) >= 30 else np.nan


def to_3d(pt, Z, Kinv):
    """Titik piksel -> koordinat 3D (cm) pada bidang sejajar kamera di kedalaman Z."""
    ray = Kinv @ np.array([pt[0], pt[1], 1.0])
    return ray * (Z / ray[2])


def cmd_points(a):
    c = load_calib(a.calib)
    m1, m2, size = build_rect_maps(c)
    Q = c["Q"]
    Kinv = np.linalg.inv(c["P1"][:, :3])
    sgbm = make_sgbm(size[0], a.num_disp, a.block)
    os.makedirs(a.out, exist_ok=True)

    # --- kumpulkan beberapa frame setelah --start ---
    src = StereoSource(a.video, a.sbs, a.src2, swap=a.swap)
    frames, idx = [], 0
    while len(frames) < a.frames:
        ok, L, R = src.read()
        if not ok:
            break
        idx += 1
        if idx <= a.start or (idx - a.start - 1) % a.step:
            continue
        frames.append(rectify_pair(L, R, (m1, m2), size))
    src.release()
    if not frames:
        raise SystemExit("Tidak ada frame yang bisa dibaca (cek --start / video).")
    print(f"{len(frames)} frame dipakai (mulai frame {a.start + 1}, tiap {a.step} frame).")

    ref = frames[0][0]

    # --- 1. ROI referensi kedalaman ---
    print("1) Gambar kotak di BADAN orang (dada/perut, jangan kena objek), lalu ENTER.")
    roi_p = select_roi(ref, "ROI badan orang")
    print("2) Gambar kotak di PERMUKAAN objek (di dalam objek, jauh dari tepi), lalu ENTER.")
    roi_o = select_roi(ref, "ROI permukaan objek")
    if min(roi_p[2:]) < 10 or min(roi_o[2:]) < 10:
        raise SystemExit("ROI kosong. Jalankan ulang dan drag kotak dengan mouse.")

    # --- 2. klik titik ukur ---
    ph = click_points(ref, ["UJUNG ATAS KEPALA (rambut)", "DASAR KAKI (lantai, di bawah telapak)"])
    ow = click_points(ref, ["TEPI KIRI objek (lebar)", "TEPI KANAN objek (lebar)"])
    oh = click_points(ref, ["TEPI ATAS objek (tinggi)", "TEPI BAWAH objek (tinggi)"])

    # --- 3. hitung di setiap frame (kedalaman dari disparity stereo) ---
    res = {"person_Z": [], "person_H": [], "obj_Z": [], "obj_W": [], "obj_H": []}
    for k, (Lr, Rr) in enumerate(frames, 1):
        disp = compute_disparity(Lr, Rr, sgbm, a.disp_scale)
        valid = disp > a.min_disp
        Z = cv2.reprojectImageTo3D(disp, Q, handleMissingValues=False)[:, :, 2]
        valid &= (Z > a.zmin) & (Z < a.zmax)
        zp, zo = robust_depth(Z, valid, roi_p), robust_depth(Z, valid, roi_o)
        if np.isnan(zp) or np.isnan(zo):
            print(f"  frame {k}: kedalaman tidak valid, dilewati")
            continue
        res["person_Z"].append(zp)
        res["obj_Z"].append(zo)
        res["person_H"].append(float(np.linalg.norm(to_3d(ph[0], zp, Kinv) - to_3d(ph[1], zp, Kinv))))
        res["obj_W"].append(float(np.linalg.norm(to_3d(ow[0], zo, Kinv) - to_3d(ow[1], zo, Kinv))))
        res["obj_H"].append(float(np.linalg.norm(to_3d(oh[0], zo, Kinv) - to_3d(oh[1], zo, Kinv))))
        print(f"  frame {k}: Zorang={zp:.0f} Zobjek={zo:.0f} cm | tinggi={res['person_H'][-1]:.1f} "
              f"lebar={res['obj_W'][-1]:.1f} tinggi_obj={res['obj_H'][-1]:.1f} cm")

    summary = {}
    for key, v in res.items():
        if v:
            summary[key] = {"median": float(np.median(v)), "mean": float(np.mean(v)),
                            "std": float(np.std(v)), "n": len(v)}
    if not summary:
        raise SystemExit("Semua frame gagal. Pindahkan ROI ke area yang punya disparity valid.")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # --- gambar hasil ---
    vis = ref.copy()
    for (p, q), col in ((ph, (0, 255, 0)), (ow, (0, 165, 255)), (oh, (0, 165, 255))):
        cv2.line(vis, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), col, 2)
        for t in (p, q):
            cv2.circle(vis, (int(t[0]), int(t[1])), 5, (0, 0, 255), -1)
    for r, col in ((roi_p, (255, 0, 0)), (roi_o, (255, 0, 0))):
        cv2.rectangle(vis, (r[0], r[1]), (r[0] + r[2], r[1] + r[3]), col, 1)
    lines = [f"Tinggi orang: {summary['person_H']['median']:.1f} cm  (Z={summary['person_Z']['median']:.0f} cm)",
             f"Objek lebar: {summary['obj_W']['median']:.1f} cm  tinggi: {summary['obj_H']['median']:.1f} cm"
             f"  (Z={summary['obj_Z']['median']:.0f} cm)"] if "obj_W" in summary and "person_H" in summary else []
    for i, t in enumerate(lines):
        cv2.putText(vis, t, (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imwrite(os.path.join(a.out, "titik.png"), vis)

    print("\nHasil (median dari semua frame):")
    for key, v in summary.items():
        print(f"  {key:9s}: {v['median']:.2f} cm  (std {v['std']:.2f}, n={v['n']})")
    print("Disimpan:", os.path.join(a.out, "summary.json"), "dan titik.png")
    print("Lanjut: py stereo_project.py evaluate --summary", os.path.join(a.out, "summary.json"), "--gt_person_h ...")