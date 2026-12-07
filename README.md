# Project-PCV-Stereo-Cam
Project PCV Stereo Cam Valian Tsaqif Hidayat
# Pengukuran Subjek dan Objek dengan Stereo Camera

**Mata Kuliah:** Pengolahan Citra dan Video
**Nama:** Valian Tsaqif Hidayat
**NRP:** 5024241070

**NOTE:** Ada beberapa file yang memakai nama "susu" dikarenakan sebelumnya objek yang saya ingin gunakan adalah carton susu namun tidak terdeteksi dengan baik, kemudian saya bingung mau ganti filenya apa aja tanpa merusak alur kode nya, oleh karena itu namanya susu. Mohon maaf atas kebingungannya

Program ini mengukur **tinggi orang** dan **lebar/tinggi objek yang dipegangnya** dalam satuan **sentimeter**, menggunakan video dari stereo camera (dua kamera USB) yang **dikalibrasi sendiri** dengan chessboard. Program hanya memakai **OpenCV dan NumPy**, dan inputnya adalah **video** (bukan foto).

Video rekaman dan video hasil tidak disertakan di repository karena ukurannya besar: https://drive.google.com/drive/folders/1LqEwmPJw1hJZpfPgd0AOqF0LMiP_PZfL?usp=drive_link

---

## 1. Alat dan Teknologi yang Digunakan

### Perangkat keras
| Perangkat | Keterangan |
|---|---|
| Stereo camera | Dua kamera USB, masing-masing 1280 × 720 piksel, jarak antar kamera (baseline) ± 10,53 cm |
| Chessboard | Pola 9 × 6 sudut dalam, dipakai untuk kalibrasi |
| Objek yang diukur | Kemasan plastik berwarna biru (dipegang di depan badan) |
| Penggaris / meteran | Untuk mengukur ukuran asli sebagai pembanding |

### Perangkat lunak
| Perangkat lunak | Kegunaan |
|---|---|
| Python 3 | Bahasa pemrograman |
| OpenCV (`cv2`) | Kalibrasi, rectification, disparity, segmentasi warna, tampilan |
| NumPy | Perhitungan array dan statistik |

### Fungsi OpenCV utama
| Tahap | Fungsi |
|---|---|
| Kalibrasi | `findChessboardCorners`, `cornerSubPix`, `calibrateCamera`, `stereoCalibrate` |
| Rectification | `stereoRectify`, `initUndistortRectifyMap`, `remap` |
| Bukti rectification | `ORB_create`, `BFMatcher` (mencocokkan titik kiri–kanan) |
| Disparity | `StereoSGBM_create` |
| Deteksi objek biru | `cvtColor` (HSV), `inRange`, `morphologyEx`, `connectedComponentsWithStats`, `convexHull` |

---

## 2. Struktur Proyek

| File / folder | Fungsi |
|---|---|
| `stereo_project.py` | Program utama; semua perintah dijalankan lewat sini |
| `stereo_utils.py` | Fungsi bersama (membuka kamera/video, memuat kalibrasi, peta rectification) |
| `capture.py` | Mengambil gambar chessboard dan merekam video stereo |
| `calibrate.py` | Kalibrasi tiap kamera dan kalibrasi stereo, menghasilkan `calib.npz` |
| `rectify.py` | Rectification dan bukti titik yang sama berada di baris yang sama |
| `measure.py` | Perhitungan disparity (StereoSGBM) |
| `measure_points.py` | Pengukuran dengan klik titik (kepala, kaki, tepi objek) |
| `carton.py` | Deteksi otomatis objek biru, pengukuran, video hasil, dan tabel evaluasi |
| `live.py` | Mode real-time dari kamera langsung (tambahan) |
| `evaluate.py` | Membandingkan hasil program dengan ukuran asli |
| `cek_urutan.py`, `cek_kamera.py` | Alat bantu: memeriksa urutan kiri/kanan dan kamera yang aktif |
| `calib.npz` | Hasil kalibrasi |
| `calib_images/` | 50 gambar chessboard (25 pasang kiri–kanan) |
| `rect_sebelum.png`, `rect_sesudah.png` | Bukti rectification |
| `hasil_titik/` | Hasil pengukuran dengan klik titik (percobaan pertama) |
| `hasil_susu/` | Hasil pengukuran otomatis objek biru (hasil akhir) |

---

## 3. Cara Kerja

Alur program:

```
Chessboard  ->  Kalibrasi  ->  Rectification  ->  Disparity  ->  Jarak (Z)  ->  Ukuran (cm)  ->  Evaluasi
```

1. **Kalibrasi.** Gambar chessboard diambil dari berbagai posisi dan sudut pada kedua kamera. Dari sudut-sudut kotaknya dihitung parameter tiap kamera (panjang fokus, titik pusat, distorsi), lalu posisi relatif kamera kanan terhadap kiri (rotasi `R` dan translasi `T`).
2. **Rectification.** Dengan `R` dan `T`, gambar kiri dan kanan diluruskan sehingga titik yang sama berada di **baris piksel yang sama**. Ini membuat pencarian pasangan titik cukup dilakukan ke arah horizontal.
3. **Disparity.** `StereoSGBM` mencari pergeseran horizontal (disparity `d`, dalam piksel) tiap piksel antara gambar kiri dan kanan.
4. **Jarak.** Dari disparity dihitung jarak ke kamera:

   ```
   Z = f × B / d
   ```
   `f` = panjang fokus setelah rectification (± 1166,6 piksel), `B` = baseline (± 10,53 cm), `d` = disparity.
5. **Ukuran sebenarnya.** Panjang di gambar (piksel) diubah menjadi sentimeter pada jarak `Z`:

   ```
   ukuran (cm) = ukuran (piksel) × Z / f
   ```
6. **Tinggi orang.** Ujung atas kepala dan dasar kaki diklik satu kali; jaraknya dihitung dalam 3D pada kedalaman badan (median kedalaman area dada).
7. **Objek biru.** Objek dideteksi otomatis dengan segmentasi warna HSV di sekitar badan. Serpihan biru digabung dan dibungkus (convex hull) menjadi satu bentuk objek. Piksel yang sejajar atau di belakang badan dibuang, sehingga hanya benda yang **lebih dekat ke kamera** daripada badan yang dihitung. Lebar dan tinggi objek diambil dari kotak yang membungkus bentuk itu.
8. **Evaluasi.** Nilai yang dipakai adalah **median** dari semua frame, lalu dibandingkan dengan ukuran asli: `error (%) = |program − asli| / asli × 100`.

---

## 4. Dokumentasi

### 4.1 Kalibrasi

- Kalibrasi memakai **25 pasang gambar** chessboard (pola 9 × 6, ukuran satu kotak: _(isi, cm)_) yang diambil dari berbagai posisi dan sudut. Gambarnya ada di folder `calib_images/`.
- Hasil tersimpan di `calib.npz`.

| Parameter | Kamera kiri | Kamera kanan |
|---|---|---|
| Panjang fokus fx, fy (piksel) | 1028,2 ; 1026,7 | 1037,6 ; 1034,3 |
| Titik pusat cx, cy (piksel) | 682,1 ; 376,6 | 680,4 ; 383,5 |
| Koefisien distorsi (k1, k2, p1, p2, k3) | 0,0973 ; −0,1781 ; 0,0003 ; 0,0090 ; 0 | 0,0596 ; −0,0691 ; −0,0003 ; 0,0123 ; 0 |
| **RMS reprojection error** | **0,370 px** | **0,357 px** |

| Parameter stereo | Nilai |
|---|---|
| RMS kalibrasi stereo | **0,493 px** |
| Translasi T (cm) | (−10,53 ; −0,20 ; 0,35), baseline ± 10,53 cm |
| Rotasi antar kamera | kecil, sekitar 1° |
| Panjang fokus setelah rectification | 1166,6 px |
| Ukuran gambar | 1280 × 720 |

Nilai RMS di bawah 1 piksel menunjukkan kalibrasi yang baik.

### 4.2 Rectification

Bukti bahwa titik yang sama berada pada baris yang sama dihitung dengan mencocokkan titik fitur (ORB) antara gambar kiri dan kanan, lalu mengukur selisih baris `|y_kiri − y_kanan|`. Pengukuran pada frame ke-40 video `rekaman_susu`:

| | Jumlah pasangan titik | Median selisih baris | Persentil 90 |
|---|---|---|---|
| **Sebelum rectification** | 1142 | **21,60 px** | 33,09 px |
| **Sesudah rectification** | 1111 | **1,00 px** | 2,49 px |

Selisih baris turun dari sekitar 22 piksel menjadi sekitar 1 piksel. Garis hijau mendatar di gambar di bawah menunjukkan baris yang sama di kedua gambar.

| Sebelum | Sesudah |
|---|---|
| ![Sebelum rectification](rect_sebelum.png) | ![Sesudah rectification](rect_sesudah.png) |

### 4.3 Hasil Titik (`hasil_titik/`) – percobaan pertama

Pada percobaan pertama, video `rekaman/video_stereo.avi` (591 frame) memakai **papan chessboard sebagai objek**. Ujung kepala, dasar kaki, dan tepi objek diklik secara manual (`measure_points.py`), lalu dihitung pada 15 frame.

![Hasil titik](hasil_titik/titik.png)

| Besaran | Program (cm) | Asli (cm) | Selisih (cm) | Error (%) | Std |
|---|---|---|---|---|---|
| Tinggi orang | 178,98 | 174,0 | +4,98 | **2,86** | 0,64 |
| Lebar objek | 33,04 | 30,0 | +3,04 | 10,13 | 3,13 |
| Tinggi objek | 36,27 | 21,0 | +15,27 | **72,73** | 3,44 |

Rata-rata error relatif: 28,58 %.

**Catatan.**
- Tinggi orang sudah akurat (error 2,86 %) dan sangat stabil (std 0,64 cm; jarak orang 302,5 cm dengan std 1,09 cm). Ini menunjukkan kalibrasi dan perhitungan jarak bekerja dengan baik.
- Ukuran objek kurang baik. Jarak objek tidak stabil antar frame (247 cm di awal, lalu sekitar 315 cm, std 29,9 cm), padahal ukuran objek ikut berubah bersama jarak. Kemungkinan besar area yang diklik untuk mengukur kedalaman objek mengenai tepi atau latar belakang, dan titik tepi atas/bawah objek ikut terkena tangan atau bayangan.
- Karena itu pengukuran objek diganti dengan **deteksi otomatis berbasis warna** pada objek biru (bagian 4.4).

### 4.4 Hasil Objek Biru (`hasil_susu/`) – hasil akhir

Video `rekaman_susu/video_stereo.avi` (77 frame, 30 fps, 2560 × 720 untuk pasangan kiri–kanan) memperlihatkan saya berdiri sekitar 3 m dari kamera sambil memegang kemasan plastik biru di depan dada. Program mendeteksi objek biru secara otomatis di setiap frame, mengukurnya, dan menghitung nilai median dari 40 frame yang valid.

![Hasil objek biru](hasil_susu/titik_susu.png)

Gambar kiri: gambar rectified dengan hasil ukur (kotak oranye dan garis kuning = objek, garis hijau = tinggi orang, kotak biru = area pencarian). Gambar kanan: peta disparity berwarna (hitam = tidak ada nilai valid).

**Tabel evaluasi** (nilai program = median dari 40 frame):

| Besaran | Program (cm) | Asli (cm) | Selisih (cm) | Error (%) | Std (cm) |
|---|---|---|---|---|---|
| Tinggi orang | 179,17 | 174,0 | +5,17 | **2,97** | 8,21 |
| Lebar objek | 18,79 | 19,0 | −0,21 | **1,13** | 1,21 |
| Tinggi objek | 27,94 | 29,0 | −1,06 | **3,66** | 5,45 |

**Rata-rata error: 2,59 %.**

Jarak yang dihitung program (median): orang ± 343,7 cm (std 15,7) dan objek ± 307,2 cm (std 8,1). Objek berada sekitar 36 cm di depan badan. Jarak asli tidak diukur dengan meteran, sehingga jarak tidak dievaluasi.

**Catatan.**
- Ukuran objek akurat: error lebar 1,13 % dan tinggi 3,66 %, jauh lebih baik dibanding percobaan pertama.
- Tinggi orang bervariasi antar frame (159,9–183,0 cm, std 8,2 cm). Jarak orang yang terhitung berubah dari ± 307 cm menjadi ± 351 cm selama video, sementara titik kepala dan kaki hanya diklik satu kali. Kemungkinan karena itu hasilnya bergeser; nilai median (179,17 cm) yang dilaporkan. Merekam lebih lama dengan posisi berdiri yang diam akan menurunkan variasi ini.
- Tinggi objek memiliki std lebih besar daripada lebarnya (5,45 cm) karena kemasan plastik berubah bentuk dan miring di tangan.
- Video hasil (`hasil_susu.mp4`) menampilkan hasil ukur dan peta disparity berdampingan untuk setiap frame, dan di akhir video muncul tabel evaluasi. Video yang ada saat ini dibuat dengan versi program sebelumnya; jalankan ulang perintah di bagian 5 untuk membuat video dengan tampilan terbaru.

### 4.5 Percobaan lain

| Folder | Isi |
|---|---|
| `hasil/` | Percobaan awal dengan segmentasi kedalaman otomatis pada video pertama. Hasilnya tidak akurat (tinggi orang 191,8 cm, lebar objek 53,6 cm, tinggi objek 129,0 cm) karena segmentasi menangkap latar belakang. Tidak dipakai sebagai hasil akhir. |
| `hasil_live/` | Uji coba singkat mode real-time dari kamera langsung (6 frame). Hanya untuk mencoba fitur. |

---

## 5. Cara Menjalankan

Syarat: Python 3, `opencv-python`, dan `numpy`.

```
pip install opencv-python numpy
```

1. **Ambil gambar kalibrasi** (tekan tombol untuk menyimpan pasangan gambar chessboard):
   ```
   py stereo_project.py capture --source 1 --src2 2 --width 1280 --height 720
   ```
2. **Kalibrasi** (isi `--square` dengan ukuran satu kotak chessboard dalam cm):
   ```
   py stereo_project.py calibrate --images calib_images --pattern 9x6 --square <ukuran_cm>
   ```
3. **Rekam video** (tekan `r` untuk mulai dan berhenti merekam):
   ```
   py stereo_project.py capture --source 1 --src2 2 --width 1280 --height 720 --out rekaman_susu
   ```
4. **Periksa urutan kiri/kanan video**:
   ```
   py cek_urutan.py rekaman_susu/video_stereo.avi
   ```
5. **Rectification** (menyimpan `rect_sebelum.png` dan `rect_sesudah.png`):
   ```
   py stereo_project.py rectify --video rekaman_susu/video_stereo.avi --sbs --frame 40
   ```
6. **Atur warna objek** (geser slider sampai hanya objek biru yang putih, tekan `q`, lalu catat nilai `--hsv`):
   ```
   py stereo_project.py carton --video rekaman_susu/video_stereo.avi --sbs --tune
   ```
7. **Pengukuran, video hasil, dan tabel evaluasi** (klik ujung kepala lalu dasar kaki saat diminta):
   ```
   py stereo_project.py carton --video rekaman_susu/video_stereo.avi --sbs --start 0 --step 1 --hsv 90,71,190,125,255,255 --search_w 500 --gt_person_h 174 --gt_obj_w 19 --gt_obj_h 29
   ```
   Hasil tersimpan di folder `hasil_susu/` (`summary.json`, `per_frame.csv`, `titik_susu.png`, `evaluasi_tabel.png`, `evaluasi.csv`, `hasil_susu.mp4`).
8. **Evaluasi terpisah** (opsional):
   ```
   py stereo_project.py evaluate --summary hasil_susu/summary.json --gt_person_h 174 --gt_obj_w 19 --gt_obj_h 29
   ```

Opsi `--swap` ditambahkan hanya jika `cek_urutan.py` menyarankannya (video pertama memerlukannya, video kedua tidak).

---

## 6. Keterbatasan

- Tinggi orang bergantung pada klik kepala dan kaki yang dilakukan sekali, sehingga orang sebaiknya berdiri diam selama pengukuran.
- Deteksi objek memakai warna biru, sehingga pakaian atau latar berwarna biru dapat mengganggu; pencahayaan yang berubah mengharuskan pengaturan ulang nilai HSV.
- Benda plastik mengilap dapat membuat disparity di sebagian permukaannya kosong.
- Yang terukur hanya sisi objek yang menghadap kamera (lebar dan tinggi); kedalaman/panjang objek tidak diukur.
- Jarak ke kamera tidak diukur dengan meteran, sehingga akurasi jarak tidak dievaluasi secara langsung.
