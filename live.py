"""Mode REAL-TIME (live cam) untuk presentasi: deteksi benda biru + ukur, tiap frame.
Tombol: [p] klik kepala & kaki orang | [d] tampil/sembunyi peta disparity | [l] garis rectification
        [s] snapshot | [c] reset rata-rata | [q] selesai (menyimpan summary.json)"""
import json
import os
import threading
import time
from collections import deque

import cv2
import numpy as np

from carton import DEFAULT_HSV, disparity_panel, find_carton, measure_carton, parse_hsv
from measure import compute_disparity, make_sgbm
from measure_points import click_points, robust_depth, to_3d
from stereo_utils import StereoSource, build_rect_maps, draw_hlines, load_calib, rectify_pair


class LatestPair:
    """Thread pembaca: selalu simpan pasangan frame TERBARU (mencegah lag/antrian di kamera USB)."""

    def __init__(self, src):
        self.src, self.pair, self.n, self.stop = src, None, 0, False
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stop:
            ok, L, R = self.src.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.pair, self.n = (L, R), self.n + 1

    def get_new(self, last):
        while True:
            with self.lock:
                if self.pair is not None and self.n != last:
                    return self.pair, self.n
            time.sleep(0.002)


def put(img, text, y, color=(0, 255, 255)):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(img, (6, y - h - 6), (14 + w, y + 6), (0, 0, 0), -1)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def cmd_live(a):
    c = load_calib(a.calib)
    m1, m2, size = build_rect_maps(c)
    maps = (m1, m2)
    Q, f = c["Q"], float(c["P1"][0, 0])
    Kinv = np.linalg.inv(c["P1"][:, :3])
    sgbm = make_sgbm(size[0], max(16, int(a.num_disp * a.disp_scale)), a.block)
    hsv = parse_hsv(a.hsv) if a.hsv else DEFAULT_HSV
    os.makedirs(a.out, exist_ok=True)

    src = StereoSource(a.video, a.sbs, a.src2, a.width, a.height, a.swap)
    live = str(a.video).isdigit()
    reader = LatestPair(src) if live else None
    last_n = 0

    keys = ["person_Z", "person_H", "obj_Z", "obj_W", "obj_H"]
    hist = {k: deque(maxlen=a.smooth) for k in keys}
    allv = {k: [] for k in keys}
    ph, show_disp, show_lines = None, True, False
    fps, t_prev, n_frames = 0.0, time.time(), 0
    print(__doc__)

    while True:
        if live:
            (L, R), last_n = reader.get_new(last_n)
        else:
            ok, L, R = src.read()
            if not ok:
                break
        n_frames += 1
        Lr, Rr = rectify_pair(L, R, maps, size)
        disp = compute_disparity(Lr, Rr, sgbm, a.disp_scale)
        valid = disp > a.min_disp
        Z = np.zeros_like(disp)
        den = disp * Q[3, 2] + Q[3, 3]                      # sama dgn reprojectImageTo3D, tapi hanya 1 kanal
        Z[valid] = Q[2, 3] / den[valid]
        valid &= (Z > a.zmin) & (Z < a.zmax)

        vis = Lr.copy()
        search, zbody, excl = None, None, None
        if ph is not None and ph[1][1] - ph[0][1] > 50:
            hx = int((ph[0][0] + ph[1][0]) / 2)
            span = ph[1][1] - ph[0][1]
            ytop, ybot = int(ph[0][1] + 0.25 * span), int(ph[0][1] + 0.45 * span)
            x_a = max(0, hx - 60)
            strip = Z[ytop:ybot, x_a:hx + 60][valid[ytop:ybot, x_a:hx + 60]]
            if len(strip) > 50:
                zbody = float(np.percentile(strip, 75))
            search = (max(0, hx - a.search_w), int(ph[0][1] + 0.2 * span), 2 * a.search_w, int(0.65 * span))
            cv2.rectangle(vis, (search[0], search[1]), (search[0] + search[2], search[1] + search[3]), (255, 0, 0), 1)
            if zbody is not None and not a.no_gate:
                excl = valid & (Z > zbody - a.gap)
        mask = find_carton(Lr, hsv, a.min_area, search, excl)
        r = measure_carton(mask, Z, valid, Kinv, f) if mask is not None else None
        if r is not None:
            ex2 = valid & (np.abs(Z - r["obj_Z"]) > 12)
            if excl is not None:
                ex2 |= excl
            m2_ = find_carton(Lr, hsv, a.min_area, search, ex2)
            r2 = measure_carton(m2_, Z, valid, Kinv, f) if m2_ is not None else None
            if r2 is not None:
                mask, r = m2_, r2
        row = {}
        if r is not None:
            row.update({k: r[k] for k in ("obj_Z", "obj_W", "obj_H")})
            x0, y0, x1, y1 = r["box"]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 165, 255), 2)
            cv2.drawContours(vis, cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 255), 2)
        if ph is not None and "hx" in locals():
            vp = valid.copy()
            if mask is not None:
                vp &= ~cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
            zp = robust_depth(Z, vp, (hx - 40, ytop, 80, max(10, ybot - ytop)))
            if not np.isnan(zp):
                row["person_Z"] = zp
                row["person_H"] = float(np.linalg.norm(to_3d(ph[0], zp, Kinv) - to_3d(ph[1], zp, Kinv)))
            cv2.line(vis, tuple(int(v) for v in ph[0]), tuple(int(v) for v in ph[1]), (0, 255, 0), 2)
            for p in ph:
                cv2.circle(vis, (int(p[0]), int(p[1])), 5, (0, 0, 255), -1)

        for k, v in row.items():
            hist[k].append(v)
            allv[k].append(v)
        med = {k: float(np.median(hist[k])) for k in keys if hist[k]}

        # --- tampilan ---
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(1e-6, now - t_prev) if n_frames > 1 else 0.0
        t_prev = now
        y = 30
        if ph is None:
            put(vis, "Tekan [P]: klik kepala lalu kaki orang", y, (0, 200, 255))
        elif "person_H" in med:
            put(vis, f"Tinggi orang: {med['person_H']:.1f} cm   jarak: {med['person_Z']:.0f} cm", y, (0, 255, 0))
        y += 34
        if "obj_W" in med:
            put(vis, f"Objek: lebar {med['obj_W']:.1f} cm  tinggi {med['obj_H']:.1f} cm  jarak {med['obj_Z']:.0f} cm", y)
        else:
            put(vis, "Objek biru: tidak terdeteksi", y, (0, 0, 255))
        put(vis, f"{fps:.1f} FPS", vis.shape[0] - 14, (255, 255, 255))
        if show_disp:
            vis = np.hstack([vis, disparity_panel(disp, valid)])     # kiri: hasil ukur | kanan: disparity

        if not a.no_show:
            cv2.imshow("live", cv2.resize(vis, None, fx=a.show_scale, fy=a.show_scale))
            if show_lines:
                cv2.imshow("rectified (garis hijau = baris sama)",
                           cv2.resize(draw_hlines(np.hstack([Lr, Rr])), None, fx=0.45, fy=0.45))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("p"):
                ph = click_points(Lr, ["UJUNG ATAS KEPALA", "DASAR KAKI (lantai)"], "klik titik")
                hist = {kk: deque(maxlen=a.smooth) for kk in keys}
            elif k == ord("d"):
                show_disp = not show_disp
            elif k == ord("l"):
                show_lines = not show_lines
                if not show_lines:
                    cv2.destroyWindow("rectified (garis hijau = baris sama)")
            elif k == ord("c"):
                hist = {kk: deque(maxlen=a.smooth) for kk in keys}
                allv = {kk: [] for kk in keys}
            elif k == ord("s"):
                fn = os.path.join(a.out, f"snap_{int(time.time())}.png")
                cv2.imwrite(fn, vis)
                print("Snapshot:", fn)
        if a.max_frames and n_frames >= a.max_frames:
            break

    if reader is not None:
        reader.stop = True
    src.release()
    cv2.destroyAllWindows()
    summary = {}
    for k in keys:
        v = allv[k]
        if v:
            summary[k] = {"median": float(np.median(v)), "mean": float(np.mean(v)),
                          "std": float(np.std(v)), "n": len(v)}
    if summary:
        with open(os.path.join(a.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        print("\nHasil (median seluruh sesi):")
        for k, v in summary.items():
            print(f"  {k:9s}: {v['median']:.2f} cm (std {v['std']:.2f}, n={v['n']})")
        print("Disimpan:", os.path.join(a.out, "summary.json"))