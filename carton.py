"""Deteksi otomatis kotak susu biru (Frisian Flag) + ukur dengan stereo.
Sumber: file video ATAU kamera live (--video 0 --sbs --width 2560 --height 720)."""
import csv
import json
import os

import cv2
import numpy as np

from measure import compute_disparity, make_sgbm
from measure_points import click_points, robust_depth, to_3d
from stereo_utils import StereoSource, build_rect_maps, load_calib, rectify_pair

DEFAULT_HSV = (90, 40, 90, 125, 255, 255)   # biru muda s.d. biru (H skala OpenCV 0-179)


def parse_hsv(s):
    v = tuple(int(x) for x in s.split(","))
    if len(v) != 6:
        raise SystemExit("--hsv harus 6 angka: hmin,smin,vmin,hmax,smax,vmax")
    return v


def blue_mask(img, hsv):
    h = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(h, np.array(hsv[:3]), np.array(hsv[3:]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return m


def find_carton(img, hsv, min_area=600, search=None, exclude=None):
    """Kotak susu hanya SEBAGIAN biru (sisi, tutup, logo), sisanya putih.
    Jadi: gabungkan serpihan biru yang berdekatan (closing besar), pilih gugus terbaik,
    lalu kembalikan convex hull-nya sebagai mask seluruh kotak."""
    m = blue_mask(img, hsv)
    if exclude is not None:
        m[exclude] = 0          # buang piksel yang sejajar/di belakang badan (jeans, latar biru)
    if search is not None:
        x, y, w, h = search
        keep = np.zeros_like(m)
        keep[y:y + h, x:x + w] = 255
        m = cv2.bitwise_and(m, keep)
    grp = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
    best, best_score = None, 0
    for i in range(1, n):
        x, y, w, h, area = st[i]
        blue = int(((lab == i) & (m > 0)).sum())
        if blue < min_area * 0.3 or w < 12 or h < 20:
            continue
        score = blue * min(1.0, (h / float(w)) / 1.5)       # kotak berdiri: tinggi > lebar
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    pts = cv2.findNonZero(((lab == best) & (m > 0)).astype(np.uint8))
    hull = cv2.convexHull(pts)
    out = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(out, hull, 1)
    return out.astype(bool) if out.sum() >= min_area else None


def measure_carton(mask, Z, valid, Kinv, f):
    """Ukuran kotak (cm) dari mask + kedalaman median di dalamnya."""
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ys, xs = np.where(inner)
    if len(xs) < 50:
        return None
    sub = Z[inner & valid]
    if len(sub) < 20 or len(sub) < 0.08 * inner.sum():
        # plastik mengkilap -> disparity banyak kosong: ambil juga piksel di sekitar tepi objek
        dil = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        sub = Z[dil & valid]
        if len(sub) < 30:
            return None
    med = np.median(sub)
    sub = sub[np.abs(sub - med) < max(5.0, 3 * 1.4826 * np.median(np.abs(sub - med)))]
    zo = float(np.median(sub))
    ys, xs = np.where(mask)
    x0, x1 = np.percentile(xs, [0.5, 99.5])
    y0, y1 = np.percentile(ys, [0.5, 99.5])
    W = np.linalg.norm(to_3d((x0, (y0 + y1) / 2), zo, Kinv) - to_3d((x1, (y0 + y1) / 2), zo, Kinv))
    Hh = np.linalg.norm(to_3d(((x0 + x1) / 2, y0), zo, Kinv) - to_3d(((x0 + x1) / 2, y1), zo, Kinv))
    return {"obj_Z": zo, "obj_W": float(W), "obj_H": float(Hh),
            "box": (int(x0), int(y0), int(x1), int(y1))}


def disparity_panel(disp, valid):
    """Peta disparity berwarna (hitam = tidak valid), ukuran sama dengan frame."""
    if valid.any():
        hi = max(1.0, float(np.percentile(disp[valid], 99)))
        dm = cv2.applyColorMap(cv2.convertScaleAbs(disp, alpha=255.0 / hi), cv2.COLORMAP_JET)
        dm[~valid] = 0
    else:
        dm = np.zeros(disp.shape + (3,), np.uint8)
    cv2.putText(dm, "disparity", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return dm


def tune(a, c, maps, size):
    """Jendela slider HSV: geser sampai HANYA kotak susu yang putih di mask."""
    src = StereoSource(a.video, a.sbs, a.src2, a.width, a.height, a.swap)
    cv2.namedWindow("tune")
    names = ["Hmin", "Smin", "Vmin", "Hmax", "Smax", "Vmax"]
    hsv = parse_hsv(a.hsv) if a.hsv else DEFAULT_HSV
    for n, v, mx in zip(names, hsv, (179, 255, 255, 179, 255, 255)):
        cv2.createTrackbar(n, "tune", v, mx, lambda _: None)
    print("Geser slider. Tekan [q] untuk selesai; nilai ditampilkan untuk dipakai di --hsv.")
    cur = hsv
    while True:
        ok, L, R = src.read()
        if not ok:
            src.release()
            src = StereoSource(a.video, a.sbs, a.src2, a.width, a.height, a.swap)
            continue
        Lr, _ = rectify_pair(L, R, maps, size)
        cur = tuple(cv2.getTrackbarPos(n, "tune") for n in names)
        m = blue_mask(Lr, cur)
        view = np.hstack([Lr, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)])
        cv2.imshow("tune", cv2.resize(view, None, fx=a.show_scale, fy=a.show_scale))
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    src.release()
    cv2.destroyAllWindows()
    print("Pakai:  --hsv", ",".join(str(v) for v in cur))


def cmd_carton(a):
    c = load_calib(a.calib)
    m1, m2, size = build_rect_maps(c)
    maps = (m1, m2)
    if a.tune:
        return tune(a, c, maps, size)
    hsv = parse_hsv(a.hsv) if a.hsv else DEFAULT_HSV
    Q, f = c["Q"], float(c["P1"][0, 0])
    Kinv = np.linalg.inv(c["P1"][:, :3])
    sgbm = make_sgbm(size[0], a.num_disp, a.block)
    os.makedirs(a.out, exist_ok=True)
    src = StereoSource(a.video, a.sbs, a.src2, a.width, a.height, a.swap)
    live = str(a.video).isdigit()

    ph = None                    # titik kepala & kaki (diklik sekali)
    idx_dbg = [0]
    n_mask = n_nodepth = n_proc = 0
    if not live:
        print(f"Video: {int(src.cap.get(cv2.CAP_PROP_FRAME_COUNT))} frame, {src.cap.get(cv2.CAP_PROP_FPS):.1f} fps (--start {a.start})")
    rows, idx, best = [], 0, None
    writer = None
    print("Tombol: [p] klik kepala & kaki orang | [s] simpan snapshot | [q] selesai")
    while True:
        ok, L, R = src.read()
        if not ok:
            break
        idx += 1
        if not live and (idx <= a.start or (idx - a.start - 1) % a.step):
            continue
        n_proc += 1
        Lr, Rr = rectify_pair(L, R, maps, size)
        vis = Lr.copy()
        if ph is None and not live:                         # video: klik di frame pertama yang dipakai
            ph = click_points(Lr, ["UJUNG ATAS KEPALA", "DASAR KAKI (lantai)"])
        disp = compute_disparity(Lr, Rr, sgbm, a.disp_scale)
        valid = (disp > a.min_disp)
        Z = cv2.reprojectImageTo3D(disp, Q, handleMissingValues=False)[:, :, 2]
        valid &= (Z > a.zmin) & (Z < a.zmax)

        search, zbody = None, None
        if ph is not None:
            # area pencarian = sekitar badan orang; kedalaman badan = persentil-75 strip dada
            hx = int((ph[0][0] + ph[1][0]) / 2)
            span = ph[1][1] - ph[0][1]
            ytop, ybot = int(ph[0][1] + 0.25 * span), int(ph[0][1] + 0.45 * span)
            strip = Z[ytop:ybot, max(0, hx - 60):hx + 60][valid[ytop:ybot, max(0, hx - 60):hx + 60]]
            if len(strip) > 50:
                zbody = float(np.percentile(strip, 75))
            sy = int(ph[0][1] + 0.2 * span)
            search = (max(0, hx - a.search_w), sy, 2 * a.search_w, int(0.65 * span))
            cv2.rectangle(vis, (search[0], search[1]), (search[0] + search[2], search[1] + search[3]), (255, 0, 0), 1)
        excl = (valid & (Z > zbody - a.gap)) if (zbody is not None and not a.no_gate) else None
        mask = find_carton(Lr, hsv, a.min_area, search, excl)
        if a.debug or (mask is None and idx_dbg[0] < 5):
            idx_dbg[0] += 1
            bm = blue_mask(Lr, hsv) > 0
            n_all = int(bm.sum())
            n_srch = n_all if search is None else int(bm[search[1]:search[1] + search[3], search[0]:search[0] + search[2]].sum())
            n_gate = int((bm & ~excl).sum()) if excl is not None else n_all
            print(f"  [debug frame {idx}] biru total={n_all} | dalam area cari={n_srch} | lolos filter kedalaman={n_gate} "
                  f"| zbody={'-' if zbody is None else format(zbody, '.0f')} cm | terdeteksi={'ya' if mask is not None else 'TIDAK'}")
        info = []
        row = {"frame": idx}
        r = measure_carton(mask, Z, valid, Kinv, f) if mask is not None else None
        if mask is not None:
            n_mask += 1
            if r is None:
                n_nodepth += 1
        if r is not None:
            # putaran ke-2: buang biru yang kedalamannya beda dari kotak, lalu ukur ulang
            ex2 = valid & (np.abs(Z - r["obj_Z"]) > 12)
            if excl is not None:
                ex2 |= excl
            mask2 = find_carton(Lr, hsv, a.min_area, search, ex2)
            r2 = measure_carton(mask2, Z, valid, Kinv, f) if mask2 is not None else None
            if r2 is not None:
                mask, r = mask2, r2
        if r is not None:
            row.update({k: r[k] for k in ("obj_Z", "obj_W", "obj_H")})
            x0, y0, x1, y1 = r["box"]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 165, 255), 2)
            cv2.drawContours(vis, cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 255), 2)
            info.append(f"Susu: W={r['obj_W']:.1f} H={r['obj_H']:.1f} cm  Z={r['obj_Z']:.0f}")
        else:
            info.append("Susu: tidak terdeteksi")
        if ph is not None:
            valid_p = valid.copy()
            if mask is not None:
                valid_p &= ~cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
            zp = robust_depth(Z, valid_p, (hx - 40, ytop, 80, ybot - ytop))
            if not np.isnan(zp):
                row["person_Z"] = zp
                row["person_H"] = float(np.linalg.norm(to_3d(ph[0], zp, Kinv) - to_3d(ph[1], zp, Kinv)))
                info.append(f"Orang: H={row['person_H']:.1f} cm  Z={zp:.0f}")
            for p in ph:
                cv2.circle(vis, (int(p[0]), int(p[1])), 5, (0, 0, 255), -1)
            cv2.line(vis, tuple(int(v) for v in ph[0]), tuple(int(v) for v in ph[1]), (0, 255, 0), 2)
        for i, t in enumerate(info):
            cv2.putText(vis, t, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        vis = np.hstack([vis, disparity_panel(disp, valid)])      # kiri: hasil ukur | kanan: disparity
        if "obj_W" in row:
            rows.append(row)
            best = vis.copy() if best is None else best
        if writer is None and not live:
            writer = cv2.VideoWriter(os.path.join(a.out, "hasil_susu.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     max(1.0, 30 / a.step), (size[0] * 2, size[1]))
        if writer is not None:
            writer.write(vis)
        if not a.no_show:
            cv2.imshow("susu", cv2.resize(vis, None, fx=a.show_scale, fy=a.show_scale))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q") or k == 27:
                break
            if k == ord("p"):
                ph = click_points(Lr, ["UJUNG ATAS KEPALA", "DASAR KAKI (lantai)"])
            if k == ord("s"):
                cv2.imwrite(os.path.join(a.out, f"snap_{idx}.png"), vis)
        if not live and len(rows) >= a.frames:
            break
    src.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    if n_proc == 0:
        raise SystemExit(f"Tidak ada frame yang diproses: video hanya punya {idx} frame, sedangkan --start {a.start}. Pakai --start 0.")
    if not rows:
        if n_mask == 0:
            raise SystemExit("Objek biru tidak ditemukan di frame mana pun. Coba: --debug, --search_w 500, --no_gate, "
                             "atau ganti --start. (Cek juga klik kepala & kaki, dan --hsv dari --tune.)")
        raise SystemExit(f"Objek biru ditemukan di {n_mask} frame, tapi jaraknya (disparity) tidak valid di {n_nodepth} frame. "
                         "Coba: --num_disp 192, --block 7, atau pegang objek lebih diam / kurangi pantulan cahaya.")
    keys = ["person_Z", "person_H", "obj_Z", "obj_W", "obj_H"]
    summary = {}
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if v:
            summary[k] = {"median": float(np.median(v)), "mean": float(np.mean(v)),
                          "std": float(np.std(v)), "n": len(v)}
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["frame"] + keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    if best is not None:
        cv2.imwrite(os.path.join(a.out, "titik_susu.png"), best)
    print("\nHasil (median):")
    for k, v in summary.items():
        print(f"  {k:9s}: {v['median']:.2f} cm (std {v['std']:.2f}, n={v['n']})")
    print("Lanjut: py stereo_project.py evaluate --summary", os.path.join(a.out, "summary.json"),
          "--gt_person_h ... --gt_obj_w ... --gt_obj_h ...")