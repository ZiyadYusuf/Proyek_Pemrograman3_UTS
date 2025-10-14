from flask import Flask, render_template, request, send_file, redirect, url_for, flash
import os
import subprocess
import sys
import shutil

app = Flask(__name__)
app.secret_key = "matrix-secret-key"

# === Path absolut relatif terhadap proyek utama ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATRIX_DIR = os.path.join(BASE_DIR, "proyek_matriks")
VIS_SCRIPT = os.path.join(BASE_DIR, "visualisasi", "visualizer.py")

# Folder hasil visualisasi
SRC_VIS_DIR = os.path.join(BASE_DIR, "visualisasi", "outputs", "plots")
VIS_DIR = os.path.join(BASE_DIR, "web_app", "static", "plots")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Upload file CSV dan jalankan pipeline proyek_matriks + visualisasi"""
    if 'file' not in request.files:
        flash('❌ Tidak ada file yang diupload')
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        flash('❌ Tidak ada file yang dipilih')
        return redirect(url_for('index'))

    # Simpan file upload jadi data_input.csv
    save_path = os.path.join(MATRIX_DIR, 'data_input.csv')
    file.save(save_path)
    flash('✅ File berhasil diupload dan disimpan sebagai data_input.csv')

    try:
        python_exec = sys.executable

        # Jalankan proyek utama (regresi)
        subprocess.run([python_exec, os.path.join(MATRIX_DIR, "main.py")], check=True)
        flash('📘 Perhitungan regresi selesai.')

        # Jalankan visualisasi (menghasilkan plot dan CSV)
        subprocess.run([python_exec, VIS_SCRIPT], check=True)
        flash('📊 Visualisasi berhasil dibuat.')

        # Pindahkan hasil visualisasi ke folder static agar bisa ditampilkan web
        os.makedirs(VIS_DIR, exist_ok=True)
        if os.path.exists(SRC_VIS_DIR):
            for f in os.listdir(SRC_VIS_DIR):
                src = os.path.join(SRC_VIS_DIR, f)
                dest = os.path.join(VIS_DIR, f)
                if os.path.isfile(src):
                    shutil.copy2(src, dest)

    except subprocess.CalledProcessError as e:
        flash(f'⚠️ Terjadi kesalahan saat menjalankan perhitungan: {e}')
        return redirect(url_for('index'))
    except Exception as e:
        flash(f'⚠️ Terjadi kesalahan umum: {e}')
        return redirect(url_for('index'))

    # Setelah selesai, tampilkan halaman hasil
    return redirect(url_for('result'))

@app.route('/result')
def result():
    """Tampilkan hasil visualisasi dan tombol download CSV"""
    pred_path = os.path.join(VIS_DIR, 'data_prediksi.csv')

    plots = []
    if os.path.exists(VIS_DIR):
        for file in os.listdir(VIS_DIR):
            if file.endswith(".html") or file.endswith(".png"):
                plots.append(file)

    return render_template('result.html', plots=plots, pred_available=os.path.exists(pred_path))

@app.route('/download')
def download():
    """Download file hasil prediksi"""
    pred_path = os.path.join(VIS_DIR, 'data_prediksi.csv')
    if os.path.exists(pred_path):
        return send_file(pred_path, as_attachment=True)
    else:
        flash("⚠️ File data_prediksi.csv belum tersedia.")
        return redirect(url_for('result'))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
