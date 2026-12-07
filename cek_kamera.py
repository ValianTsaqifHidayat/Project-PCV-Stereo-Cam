"""Cek kamera mana yang aktif: py cek_kamera.py"""
import sys
import cv2

for i in range(5):
    for name, be in (("DSHOW", cv2.CAP_DSHOW), ("default", cv2.CAP_ANY)):
        if name == "DSHOW" and not sys.platform.startswith("win"):
            continue
        cap = cv2.VideoCapture(i, be)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        for _ in range(20):
            ok, f = cap.read()
        if ok:
            print(f"kamera {i} [{name}]: {f.shape[1]}x{f.shape[0]}, kecerahan rata-rata={f.mean():.0f} "
                  f"{'(HITAM!)' if f.mean() < 5 else '(ada gambar)'}")
        cap.release()