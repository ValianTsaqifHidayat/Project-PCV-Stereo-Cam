"""Cek urutan kiri/kanan video: py cek_urutan.py rekaman_susu/video_stereo.avi [calib.npz]
Mencoba tanpa dan dengan --swap; yang benar punya banyak titik cocok dengan baris sama
(selisih y kecil) DAN disparity positif (xKiri > xKanan)."""
import sys

import cv2
import numpy as np

from stereo_utils import StereoSource, build_rect_maps, load_calib, rectify_pair

video = sys.argv[1]
calib = sys.argv[2] if len(sys.argv) > 2 else "calib.npz"
c = load_calib(calib)
m1, m2, size = build_rect_maps(c)
orb = cv2.ORB_create(4000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)

res = {}
for swap in (False, True):
    good = neg = 0
    dys, ndet = [], 0
    src = StereoSource(video, True, None, swap=swap)
    n = 0
    while True:
        ok, L, R = src.read()
        if not ok:
            break
        n += 1
        if n % 5:
            continue
        Lr, Rr = rectify_pair(L, R, (m1, m2), size)
        k1, d1 = orb.detectAndCompute(cv2.cvtColor(Lr, cv2.COLOR_BGR2GRAY), None)
        k2, d2 = orb.detectAndCompute(cv2.cvtColor(Rr, cv2.COLOR_BGR2GRAY), None)
        if d1 is None or d2 is None:
            continue
        for pr in bf.knnMatch(d1, d2, k=2):
            if len(pr) < 2 or pr[0].distance >= 0.75 * pr[1].distance:
                continue
            p1, p2 = k1[pr[0].queryIdx].pt, k2[pr[0].trainIdx].pt
            if abs(p1[1] - p2[1]) < 3:
                dx = p1[0] - p2[0]
                if 0 < dx < 400:
                    good += 1
                    dys.append(abs(p1[1] - p2[1]))
                elif -400 < dx < 0:
                    neg += 1
    src.release()
    res[swap] = (good, neg, float(np.median(dys)) if dys else float("nan"))
    print(f"{'DENGAN --swap ' if swap else 'TANPA  --swap '}: titik cocok baris-sama & disparity POSITIF = {good:5d} | "
          f"disparity NEGATIF = {neg:5d} | median selisih y = {res[swap][2]:.2f} px")

best = max(res, key=lambda k: res[k][0] - res[k][1])
print("\n>>> Pakai", "--swap" if best else "TANPA --swap", "untuk video ini.")
if abs(res[True][0] - res[True][1]) < 50 and abs(res[False][0] - res[False][1]) < 50:
    print("(Hasil keduanya lemah: kalibrasi / sinkronisasi kamera mungkin bermasalah; lihat catatan di balasan.)")