import csv
import json

import numpy as np

def cmd_evaluate(a):
    with open(a.summary) as f:
        s = json.load(f)
    gt = {
        "person_H": a.gt_person_h, "person_Z": a.gt_person_z,
        "obj_W": a.gt_obj_w, "obj_H": a.gt_obj_h, "obj_D": a.gt_obj_d, "obj_Z": a.gt_obj_z,
    }
    label = {"person_H": "Tinggi orang", "person_Z": "Jarak orang", "obj_W": "Objek lebar",
             "obj_H": "Objek tinggi", "obj_D": "Objek kedalaman", "obj_Z": "Jarak objek"}
    print(f"{'Besaran':18s}{'Program(cm)':>13s}{'Asli(cm)':>11s}{'Selisih':>10s}{'Error %':>10s}{'Std':>8s}")
    errs, rows = [], []
    for k, g in gt.items():
        if g is None or k not in s:
            continue
        m = s[k]["median"]
        e, p = m - g, abs(m - g) / g * 100
        errs.append(p)
        print(f"{label[k]:18s}{m:13.2f}{g:11.2f}{e:10.2f}{p:10.2f}{s[k]['std']:8.2f}")
        rows.append([label[k], m, g, e, p, s[k]["std"]])
    if errs:
        print(f"\nRata-rata error relatif: {np.mean(errs):.2f} %")
    with open(a.csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["besaran", "program_cm", "asli_cm", "selisih_cm", "error_persen", "std"])
        wr.writerows(rows)
    print("Tabel evaluasi disimpan:", a.csv)


# ----------------------------------------------------------------------------
