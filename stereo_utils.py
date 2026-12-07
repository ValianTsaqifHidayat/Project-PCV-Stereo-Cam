import sys

import cv2
import numpy as np


def _open(src):
    """Kamera (angka): di Windows pakai DirectShow (MSMF sering memberi frame hitam). File: biasa."""
    if str(src).isdigit():
        i = int(src)
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
        return cv2.VideoCapture(i)
    return cv2.VideoCapture(src)


class StereoSource:
    """Sumber stereo: satu stream side-by-side (--sbs) atau dua sumber terpisah (--src2)."""

    def __init__(self, src, sbs=True, src2=None, width=None, height=None, swap=False):
        self.sbs = sbs
        self.swap = swap
        self.cap = _open(src)
        self.cap2 = None
        if src2 is not None:
            self.cap2 = _open(src2)
            self.sbs = False
        if width and height:
            if str(src).isdigit():
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # perlu utk 2560x720
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if self.cap2 is not None:
                if str(src2).isdigit():
                    self.cap2.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.cap2.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap2.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            sys.exit(f"Gagal membuka sumber: {src}")
        if str(src).isdigit():                       # buang beberapa frame awal (sering hitam)
            for _ in range(15):
                self.cap.read()
                if self.cap2 is not None:
                    self.cap2.read()
            if self.cap2 is not None:
                print("Kamera 2:", int(self.cap2.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
                      int(self.cap2.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            print("Resolusi kamera:", int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
                  int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self):
        if self.cap2 is not None:
            # dua kamera terpisah: grab() keduanya dulu agar selisih waktu sekecil mungkin
            if not (self.cap.grab() and self.cap2.grab()):
                return False, None, None
            ok1, f1 = self.cap.retrieve()
            ok2, f2 = self.cap2.retrieve()
            if not (ok1 and ok2):
                return False, None, None
            return (True, f2, f1) if self.swap else (True, f1, f2)
        ok, f = self.cap.read()
        if not ok:
            return False, None, None
        if self.sbs:
            w = f.shape[1] // 2
            L, R = f[:, :w], f[:, w:]
            return (True, R, L) if self.swap else (True, L, R)
        sys.exit("Gunakan --sbs atau --src2.")

    def release(self):
        self.cap.release()
        if self.cap2 is not None:
            self.cap2.release()


def parse_pattern(s):
    c, r = s.lower().split("x")
    return int(c), int(r)


def load_calib(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def build_rect_maps(c):
    size = tuple(int(v) for v in c["size"])  # (w, h)
    m1 = cv2.initUndistortRectifyMap(c["K1"], c["D1"], c["R1"], c["P1"], size, cv2.CV_16SC2)
    m2 = cv2.initUndistortRectifyMap(c["K2"], c["D2"], c["R2"], c["P2"], size, cv2.CV_16SC2)
    return m1, m2, size


def rectify_pair(L, R, maps, size):
    if (L.shape[1], L.shape[0]) != size:
        L = cv2.resize(L, size)
        R = cv2.resize(R, size)
    Lr = cv2.remap(L, maps[0][0], maps[0][1], cv2.INTER_LINEAR)
    Rr = cv2.remap(R, maps[1][0], maps[1][1], cv2.INTER_LINEAR)
    return Lr, Rr


def draw_hlines(img, step=40):
    out = img.copy()
    for y in range(0, out.shape[0], step):
        cv2.line(out, (0, y), (out.shape[1] - 1, y), (0, 255, 0), 1)
    return out


# ----------------------------------------------------------------------------