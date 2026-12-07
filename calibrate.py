import glob
import os

import cv2
import numpy as np

from stereo_utils import parse_pattern


def cmd_calibrate(a):
    pattern = parse_pattern(a.pattern)
    lf = sorted(glob.glob(os.path.join(a.images, "left_*.png")))
    rf = sorted(glob.glob(os.path.join(a.images, "right_*.png")))
    if a.swap:                      # kamera "kiri" di file sebenarnya ada di kanan
        lf, rf = rf, lf
    assert len(lf) == len(rf) and len(lf) > 0, "Pasangan gambar kiri/kanan tidak cocok / kosong."

    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * a.square
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

    names, p1, p2, size = [], [], [], None
    for fl, fr in zip(lf, rf):
        L, R = cv2.imread(fl), cv2.imread(fr)
        gl, gr = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
        size = gl.shape[::-1]
        okl, cl = cv2.findChessboardCorners(gl, pattern, flags)
        okr, cr = cv2.findChessboardCorners(gr, pattern, flags)
        if not (okl and okr):
            print("  dilewati (corner tidak ketemu):", os.path.basename(fl))
            continue
        p1.append(cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1), crit))
        p2.append(cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1), crit))
        names.append(os.path.basename(fl))
    print(f"Pasangan valid: {len(names)} / {len(lf)}")

    cflags = cv2.CALIB_FIX_K3 if a.fix_k3 else 0
    keep = list(range(len(names)))
    # --- buang pasangan dengan error besar (maks 3 putaran), sisakan minimal --min_pairs ---
    for _ in range(3):
        ob = [objp] * len(keep)
        ip1 = [p1[i] for i in keep]
        ip2 = [p2[i] for i in keep]
        # calibrateCameraExtended -> error RMS (px) per gambar ada di elemen terakhir
        o1 = cv2.calibrateCameraExtended(ob, ip1, size, None, None, flags=cflags)
        o2 = cv2.calibrateCameraExtended(ob, ip2, size, None, None, flags=cflags)
        r1, K1, D1 = o1[0], o1[1], o1[2]
        r2, K2, D2 = o2[0], o2[1], o2[2]
        e1 = np.ravel(o1[-1])
        e2 = np.ravel(o2[-1])
        worst = np.maximum(e1, e2)
        bad = [k for k in range(len(keep)) if worst[k] > a.max_err]
        if not bad or len(keep) - len(bad) < a.min_pairs:
            break
        for k in bad:
            print(f"  dibuang {names[keep[k]]}: error kiri={e1[k]:.2f} kanan={e2[k]:.2f} px")
        keep = [keep[k] for k in range(len(keep)) if k not in bad]

    print(f"Pasangan dipakai: {len(keep)}")
    print("Error per pasangan (kiri | kanan):")
    for k, i in enumerate(keep):
        print(f"  {names[i]}: {e1[k]:.2f} | {e2[k]:.2f} px")
    print(f"RMS reprojection kamera kiri : {r1:.4f} px")
    print(f"RMS reprojection kamera kanan: {r2:.4f} px")

    rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        ob, ip1, ip2, K1, D1, K2, D2, size,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-6),
        flags=cv2.CALIB_FIX_INTRINSIC)
    print(f"RMS stereo calibration       : {rms:.4f} px")
    print(f"Baseline (|T|)               : {np.linalg.norm(T):.3f} cm")

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=a.alpha)

    if P2[0, 3] > 0:
        print("\n!! PERINGATAN: kamera kiri/kanan TERTUKAR (disparity negatif).")
        print("   Ulangi kalibrasi dengan --swap, dan pakai --swap juga di rectify/measure.\n")
    else:
        print("Arah disparity: positif (kiri/kanan benar).")

    # --- cek: titik chessboard yang sama harus berada di baris yang sama setelah rectify ---
    ve = []
    for cl, cr in zip(ip1, ip2):
        rl = cv2.undistortPoints(cl, K1, D1, R=R1, P=P1)
        rr = cv2.undistortPoints(cr, K2, D2, R=R2, P=P2)
        ve.extend(np.abs(rl[:, 0, 1] - rr[:, 0, 1]))
    print(f"Vertical error setelah rectify: mean={np.mean(ve):.3f} px, max={np.max(ve):.3f} px")

    np.savez(a.out, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, size=np.array(size),
             rms=np.array([r1, r2, rms]))
    print("Hasil kalibrasi disimpan ke", a.out)
    print("K1=\n", K1, "\nD1=", D1.ravel(), "\nK2=\n", K2, "\nD2=", D2.ravel())
