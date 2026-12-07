import sys

import cv2
import numpy as np

from stereo_utils import StereoSource, build_rect_maps, draw_hlines, load_calib, rectify_pair

def vertical_error(L, R, nfeat=4000, ratio=0.75, max_disp=400):
    """Cocokkan fitur ORB kiri-kanan (ratio test + disparity masuk akal),
    kembalikan |y_kiri - y_kanan| (px) untuk tiap pasangan titik yang cocok."""
    orb = cv2.ORB_create(nfeat)
    gl, gr = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
    k1, d1 = orb.detectAndCompute(gl, None)
    k2, d2 = orb.detectAndCompute(gr, None)
    if d1 is None or d2 is None:
        return np.array([])
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    out = []
    for pr in bf.knnMatch(d1, d2, k=2):
        if len(pr) < 2:
            continue
        m, n = pr
        if m.distance < ratio * n.distance:
            p1, p2 = k1[m.queryIdx].pt, k2[m.trainIdx].pt
            if 0 < p1[0] - p2[0] < max_disp:      # disparity positif & wajar
                out.append(abs(p1[1] - p2[1]))
    return np.array(out)


def cmd_rectify(a):
    c = load_calib(a.calib)
    maps1, maps2, size = build_rect_maps(c)
    maps = (maps1, maps2)
    src = StereoSource(a.video, a.sbs, a.src2, swap=a.swap)
    idx = 0
    while True:
        ok, L, R = src.read()
        if not ok:
            sys.exit("Frame tidak ditemukan.")
        if idx >= a.frame:
            break
        idx += 1
    if (L.shape[1], L.shape[0]) != size:
        L, R = cv2.resize(L, size), cv2.resize(R, size)
    Lr, Rr = rectify_pair(L, R, maps, size)

    before = draw_hlines(np.hstack([L, R]))
    after = draw_hlines(np.hstack([Lr, Rr]))
    cv2.imwrite("rect_sebelum.png", before)
    cv2.imwrite("rect_sesudah.png", after)

    e0, e1 = vertical_error(L, R), vertical_error(Lr, Rr)
    if len(e0) and len(e1):
        for nama, e in (("sebelum", e0), ("sesudah", e1)):
            print(f"Selisih baris |yL - yR| {nama:8s}: median={np.median(e):.2f} px, "
                  f"persentil-90={np.percentile(e, 90):.2f} px, "
                  f"{100 * (e < 2).mean():.0f}% titik selisih < 2 px  (n={len(e)})")
        print("Catatan: lokasi fitur ORB sendiri tidak presisi (+-1-2 px); pakai MEDIAN, bukan mean.")
    print("Gambar disimpan: rect_sebelum.png, rect_sesudah.png (garis hijau = baris yang sama)")
    cv2.imshow("sebelum", cv2.resize(before, None, fx=a.show_scale, fy=a.show_scale))
    cv2.imshow("sesudah", cv2.resize(after, None, fx=a.show_scale, fy=a.show_scale))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ----------------------------------------------------------------------------