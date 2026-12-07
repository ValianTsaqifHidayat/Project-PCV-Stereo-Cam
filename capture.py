import glob
import os

import cv2
import numpy as np

from stereo_utils import StereoSource, parse_pattern

def cmd_capture(a):
    os.makedirs(a.out, exist_ok=True)
    src = StereoSource(a.source, a.sbs, a.src2, a.width, a.height, a.swap)
    pattern = parse_pattern(a.pattern)
    n = len(glob.glob(os.path.join(a.out, "left_*.png")))
    writer, recording = None, False
    print("Tombol: [s] simpan pasangan chessboard | [r] mulai/stop rekam video | [q] keluar")
    while True:
        ok, L, R = src.read()
        if not ok:
            break
        gl = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
        fl, _ = cv2.findChessboardCorners(gl, pattern, cv2.CALIB_CB_FAST_CHECK)
        fr, _ = cv2.findChessboardCorners(gr, pattern, cv2.CALIB_CB_FAST_CHECK)
        both = fl and fr
        vis = np.hstack([L, R])
        cv2.putText(vis, f"pasangan: {n}  chessboard {'OK' if both else '-'}  {'REC' if recording else ''}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if both else (0, 0, 255), 2)
        show = cv2.resize(vis, None, fx=a.show_scale, fy=a.show_scale)
        cv2.imshow("capture", show)
        if recording:
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(os.path.join(a.out, "video_stereo.avi"),
                                         cv2.VideoWriter_fourcc(*"MJPG"), a.fps, (w, h))
            writer.write(np.hstack([L, R]))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("s"):
            if both:
                cv2.imwrite(os.path.join(a.out, f"left_{n:02d}.png"), L)
                cv2.imwrite(os.path.join(a.out, f"right_{n:02d}.png"), R)
                n += 1
                print("tersimpan pasangan", n)
            else:
                print("Chessboard belum terdeteksi di kedua kamera.")
        elif k == ord("r"):
            recording = not recording
            if not recording and writer is not None:
                writer.release()
                writer = None
                print("Video tersimpan di", os.path.join(a.out, "video_stereo.avi"))
        elif k == ord("q"):
            break
    if writer is not None:
        writer.release()
    src.release()
    cv2.destroyAllWindows()


# ----------------------------------------------------------------------------
