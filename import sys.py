import sys
import cv2
import numpy as np
import base64
import datetime
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton, 
                             QVBoxLayout, QHBoxLayout, QWidget, QFileDialog, 
                             QTextEdit, QGroupBox, QGridLayout, QMessageBox)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt

class VegetableQualityApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sistem Klasifikasi Mutu Sayuran + Export HTML")
        self.setGeometry(100, 100, 1150, 850) 
        self.initUI()
        self.image = None           # Gambar asli (OpenCV)
        self.image_processed = None # Gambar hasil (OpenCV)
        self.analysis_data = {}     # Menyimpan data hasil analisis untuk report
        
    def initUI(self):
        # --- Main Layout ---
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)

        # --- Header ---
        header_label = QLabel("Sistem Cerdas Klasifikasi Mutu Sayuran\n(Analisis Citra & Export Laporan)")
        header_label.setAlignment(Qt.AlignCenter)
        header_label.setFont(QFont('Arial', 16, QFont.Bold))
        header_label.setStyleSheet("color: #1B5E20; margin-bottom: 10px;")
        main_layout.addWidget(header_label)

        # --- Image Display Area ---
        image_layout = QGridLayout()
        
        # 1. Citra Asli
        gb_orig = QGroupBox("1. Citra Asli")
        layout_orig = QVBoxLayout()
        self.lbl_original = QLabel("Muat gambar...")
        self.lbl_original.setAlignment(Qt.AlignCenter)
        self.lbl_original.setStyleSheet("background-color: #DDDDDD; border: 2px solid #666;")
        self.lbl_original.setMinimumSize(400, 400) # Ukuran Tetap
        layout_orig.addWidget(self.lbl_original)
        gb_orig.setLayout(layout_orig)
        
        # 2. Hasil Visualisasi
        gb_proc = QGroupBox("2. Visualisasi Deteksi")
        layout_proc = QVBoxLayout()
        self.lbl_processed = QLabel("Hasil visualisasi...")
        self.lbl_processed.setAlignment(Qt.AlignCenter)
        self.lbl_processed.setStyleSheet("background-color: #000000; border: 2px solid #666;")
        self.lbl_processed.setMinimumSize(400, 400) # Ukuran Tetap
        layout_proc.addWidget(self.lbl_processed)
        gb_proc.setLayout(layout_proc)

        image_layout.addWidget(gb_orig, 0, 0)
        image_layout.addWidget(gb_proc, 0, 1)
        main_layout.addLayout(image_layout)

        # --- Controls ---
        btn_layout = QHBoxLayout()
        
        self.btn_load = QPushButton("📂 Muat Gambar")
        self.btn_load.setFont(QFont('Arial', 10))
        self.btn_load.setMinimumHeight(45)
        self.btn_load.clicked.connect(self.loadImage)
        
        self.btn_analyze = QPushButton("🔍 Analisis (Cek Mutu)")
        self.btn_analyze.setFont(QFont('Arial', 10, QFont.Bold))
        self.btn_analyze.setMinimumHeight(45)
        self.btn_analyze.setStyleSheet("background-color: #2E7D32; color: white;") 
        self.btn_analyze.clicked.connect(self.processImage)
        self.btn_analyze.setEnabled(False) 
        
        # TOMBOL BARU: SAVE HTML
        self.btn_save = QPushButton("📄 Simpan Laporan HTML")
        self.btn_save.setFont(QFont('Arial', 10, QFont.Bold))
        self.btn_save.setMinimumHeight(45)
        self.btn_save.setStyleSheet("background-color: #0277BD; color: white;")
        self.btn_save.clicked.connect(self.saveHtmlReport)
        self.btn_save.setEnabled(False) # Aktif hanya setelah analisis selesai

        btn_layout.addWidget(self.btn_load)
        btn_layout.addWidget(self.btn_analyze)
        btn_layout.addWidget(self.btn_save)
        main_layout.addLayout(btn_layout)

        # --- Report Preview Area ---
        report_group = QGroupBox("Preview Diagnosa Singkat")
        report_layout = QVBoxLayout()
        self.txt_report = QTextEdit()
        self.txt_report.setReadOnly(True)
        self.txt_report.setFont(QFont('Consolas', 11)) 
        report_layout.addWidget(self.txt_report)
        report_group.setLayout(report_layout)
        main_layout.addWidget(report_group)

    def loadImage(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Pilih Gambar Sayuran", "", 
                                                   "Image Files (*.jpg *.png *.jpeg *.bmp)", options=options)
        if file_path:
            self.image = cv2.imread(file_path)
            # Display Original
            rgb_img = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
            self.displayImage(rgb_img, self.lbl_original)
            
            self.btn_analyze.setEnabled(True)
            self.btn_save.setEnabled(False) # Reset tombol save
            self.lbl_processed.setText("Klik Analisis...")
            self.txt_report.clear()

    def processImage(self):
        if self.image is None:
            return

        # Resize logic (proporsional)
        h_orig, w_orig = self.image.shape[:2]
        aspect_ratio = w_orig / h_orig
        new_w = 500
        new_h = int(new_w / aspect_ratio)
        
        img_resized = cv2.resize(self.image, (new_w, new_h))
        img_blur = cv2.GaussianBlur(img_resized, (5, 5), 0)
        hsv_img = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)

        # --- LOGIKA DETEKSI ---
        # 1. Masker Hijau
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        mask_green = cv2.inRange(hsv_img, lower_green, upper_green)

        # 2. Masker Penyakit (Kuning/Coklat)
        lower_disease = np.array([10, 50, 50])
        upper_disease = np.array([30, 255, 255])
        mask_disease = cv2.inRange(hsv_img, lower_disease, upper_disease)
        
        lower_brown = np.array([0, 60, 40])
        upper_brown = np.array([10, 255, 200])
        mask_brown = cv2.inRange(hsv_img, lower_brown, upper_brown)
        
        mask_sickness_total = cv2.bitwise_or(mask_disease, mask_brown)

        # 3. Visualisasi
        self.image_processed = img_resized.copy()
        mask_body = cv2.bitwise_or(mask_green, mask_sickness_total)
        self.image_processed = cv2.bitwise_and(self.image_processed, self.image_processed, mask=mask_body)
        self.image_processed[mask_sickness_total > 0] = [0, 0, 255] # Merah

        # 4. Hitungan
        contours, _ = cv2.findContours(mask_body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            area_veg = cv2.contourArea(largest_contour)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            cv2.rectangle(self.image_processed, (x, y), (x+w, y+h), (0, 255, 255), 2)

            roi_disease = mask_sickness_total[y:y+h, x:x+w]
            roi_green = mask_green[y:y+h, x:x+w]
            
            count_disease = cv2.countNonZero(roi_disease)
            count_green = cv2.countNonZero(roi_green)
            total_detected = count_green + count_disease
            
            disease_ratio = 0
            green_ratio = 0
            if total_detected > 0:
                disease_ratio = (count_disease / total_detected) * 100
                green_ratio = (count_green / total_detected) * 100

            # --- KEPUTUSAN ---
            status = "SEHAT"
            grade = "REJECT"
            color_code = "red" # Untuk HTML

            if disease_ratio > 5.0:
                status = "TERINDIKASI PENYAKIT"
                grade = "REJECT"
                color_code = "red"
            else:
                status = "SEHAT / SEGAR"
                color_code = "green"
                if area_veg > 40000:
                    grade = "GRADE A (Super)"
                elif area_veg > 20000:
                    grade = "GRADE B (Standar)"
                else:
                    grade = "GRADE C (Kecil)"

            # SIMPAN DATA UNTUK REPORT HTML
            self.analysis_data = {
                "grade": grade,
                "status": status,
                "disease_pct": round(disease_ratio, 2),
                "green_pct": round(green_ratio, 2),
                "area": int(area_veg),
                "dims": f"{w} x {h}",
                "color_code": color_code,
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }

            # Preview Text UI
            report_text = f"KEPUTUSAN: {grade}\n"
            report_text += f"Status: {status}\n"
            report_text += f"Penyakit: {disease_ratio:.2f}% | Hijau: {green_ratio:.2f}%"
            self.txt_report.setText(report_text)
            
            # Tampilkan Gambar
            rgb_result = cv2.cvtColor(self.image_processed, cv2.COLOR_BGR2RGB)
            self.displayImage(rgb_result, self.lbl_processed)
            
            # Aktifkan Tombol Save HTML
            self.btn_save.setEnabled(True)
            
        else:
            self.txt_report.setText("Objek tidak terdeteksi.")
            self.btn_save.setEnabled(False)

    def displayImage(self, rgb_img, label):
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        scaled_pixmap = pixmap.scaled(400, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled_pixmap)

    # --- FUNGSI BARU: MEMBUAT LAPORAN HTML ---
    def saveHtmlReport(self):
        if not self.analysis_data:
            return

        # 1. Konversi Gambar ke Base64 (Agar menempel di HTML)
        # Resize dulu biar file html ga kegedean
        img_h, img_w = self.image.shape[:2]
        ratio = 300 / img_w
        dim = (300, int(img_h * ratio))
        
        # Original Image
        res_orig = cv2.resize(self.image, dim)
        _, buffer_orig = cv2.imencode('.jpg', res_orig)
        b64_orig = base64.b64encode(buffer_orig).decode('utf-8')
        
        # Processed Image
        res_proc = cv2.resize(self.image_processed, dim)
        _, buffer_proc = cv2.imencode('.jpg', res_proc)
        b64_proc = base64.b64encode(buffer_proc).decode('utf-8')

        # 2. Template HTML
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Laporan Analisis Mutu Sayuran</title>
            <style>
                body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f4f4f9; padding: 20px; }}
                .container {{ max-width: 800px; margin: auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
                h1 {{ color: #2E7D32; text-align: center; border-bottom: 2px solid #eee; padding-bottom: 10px; }}
                .meta {{ text-align: center; color: #777; font-size: 0.9em; margin-bottom: 30px; }}
                .result-box {{ background-color: { "#e8f5e9" if self.analysis_data['color_code'] == "green" else "#ffebee" }; 
                               padding: 20px; border-radius: 8px; text-align: center; margin-bottom: 30px; border: 1px solid #ccc; }}
                .grade {{ font-size: 2.5em; font-weight: bold; color: {self.analysis_data['color_code']}; margin: 0; }}
                .status {{ font-size: 1.2em; color: #555; }}
                .images {{ display: flex; justify-content: center; gap: 20px; margin-bottom: 30px; }}
                .img-card {{ text-align: center; }}
                .img-card img {{ border: 1px solid #ddd; border-radius: 5px; max-width: 100%; }}
                table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
                th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
                th {{ background-color: #f8f9fa; }}
                .footer {{ margin-top: 40px; text-align: center; font-size: 0.8em; color: #aaa; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Laporan Klasifikasi Mutu Sayuran</h1>
                <div class="meta">Tanggal Analisis: {self.analysis_data['timestamp']}</div>

                <div class="result-box">
                    <p class="status">Hasil Keputusan Sistem:</p>
                    <p class="grade">{self.analysis_data['grade']}</p>
                    <p>Status Kesehatan: <strong>{self.analysis_data['status']}</strong></p>
                </div>

                <div class="images">
                    <div class="img-card">
                        <p><strong>Citra Asli</strong></p>
                        <img src="data:image/jpeg;base64,{b64_orig}" alt="Original">
                    </div>
                    <div class="img-card">
                        <p><strong>Hasil Analisis</strong></p>
                        <img src="data:image/jpeg;base64,{b64_proc}" alt="Processed">
                    </div>
                </div>

                <h3>Rincian Data Analisis</h3>
                <table>
                    <tr>
                        <th>Parameter</th>
                        <th>Nilai</th>
                        <th>Keterangan</th>
                    </tr>
                    <tr>
                        <td>Persentase Penyakit</td>
                        <td style="color: {'red' if self.analysis_data['disease_pct'] > 5 else 'green'}">
                            {self.analysis_data['disease_pct']}%
                        </td>
                        <td>Ambang Batas Maksimal: 5%</td>
                    </tr>
                    <tr>
                        <td>Persentase Hijau (Klorofil)</td>
                        <td>{self.analysis_data['green_pct']}%</td>
                        <td>Indikator kesegaran daun</td>
                    </tr>
                    <tr>
                        <td>Luas Area (Morfologi)</td>
                        <td>{self.analysis_data['area']} px</td>
                        <td>Menentukan Grade Ukuran (A/B/C)</td>
                    </tr>
                    <tr>
                        <td>Dimensi Objek</td>
                        <td>{self.analysis_data['dims']}</td>
                        <td>Lebar x Tinggi (Bounding Box)</td>
                    </tr>
                </table>

                <div class="footer">
                    Dicetak secara otomatis oleh Sistem Python Computer Vision
                </div>
            </div>
        </body>
        </html>
        """

        # 3. Dialog Simpan File
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "Simpan Laporan", f"Laporan_{self.analysis_data['timestamp'].replace(':','-')}.html", "HTML Files (*.html)", options=options)
        
        if file_path:
            try:
                with open(file_path, 'w') as f:
                    f.write(html_content)
                QMessageBox.information(self, "Sukses", f"Laporan berhasil disimpan di:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Gagal menyimpan file: {str(e)}")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = VegetableQualityApp()
    ex.show()
    sys.exit(app.exec_())