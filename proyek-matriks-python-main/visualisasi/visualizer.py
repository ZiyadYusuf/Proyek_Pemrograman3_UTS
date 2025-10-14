import json
import os
import numpy as np
import pandas as pd
from metrics import compute_metrics
from plotter.plot_2d import plot_regression_2d
from plotter.plot_3d import plot_regression_3d
from plotter.plot_heatmap import plot_regression_heatmap
import matplotlib.pyplot as plt
import plotly.express as px
import shutil

# --- Path dasar proyek ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..", "proyek_matriks")
WEB_STATIC_DIR = os.path.join(BASE_DIR, "..", "web_app", "static", "plots")

INPUT_FILE = os.path.join(PROJECT_DIR, "regression_output.json")
DATA_FILE = os.path.join(PROJECT_DIR, "data_input.csv")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "plots")
METRIC_FILE = os.path.join(BASE_DIR, "outputs", "metrics_summary.json")

def main():
    print(">>> Menjalankan Modul Visualisasi Regresi")

    # --- Validasi file ---
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"File hasil regresi '{INPUT_FILE}' tidak ditemukan.")
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"File data input '{DATA_FILE}' tidak ditemukan.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Baca hasil regresi ---
    with open(INPUT_FILE, "r") as f:
        data = json.load(f)

    beta = np.array(data["beta"])
    y_pred = np.array(data["y_pred"])

    # --- Baca data input ---
    df = pd.read_csv(DATA_FILE, header=None)
    X = df.iloc[:, :-1].values
    Y = df.iloc[:, -1].values.reshape(-1, 1)

    dim = X.shape[1]
    print(f"Dimensi data input: {dim}")

    # --- Pastikan panjang sama ---
    n_data = len(Y)
    n_pred = len(y_pred)
    if n_pred != n_data:
        print(f"⚠️ Panjang data prediksi ({n_pred}) != data asli ({n_data}), menyesuaikan otomatis...")
        min_len = min(n_pred, n_data)
        X = X[:min_len]
        Y = Y[:min_len]
        y_pred = y_pred[:min_len]

    # --- Simpan data gabungan ---
    df_pred = pd.DataFrame({
        **{f"X{i+1}": X[:, i] for i in range(X.shape[1])},
        "Y_Actual": Y.flatten(),
        "Y_Predicted": y_pred.flatten()
    })
    pred_csv = os.path.join(OUTPUT_DIR, "data_prediksi.csv")
    df_pred.to_csv(pred_csv, index=False)
    print(f"📊 Data prediksi tersimpan di: {pred_csv}")

    # --- Plot otomatis sesuai dimensi ---
    try:
        if dim == 1:
            plot_regression_2d(X, Y, y_pred, OUTPUT_DIR)
        elif dim == 2:
            plot_regression_3d(X, Y, y_pred, OUTPUT_DIR)
        else:
            plot_regression_heatmap(X, Y, y_pred, OUTPUT_DIR)
    except Exception as e:
        print(f"⚠️ Gagal membuat plot utama: {e}")

    # --- Tambahan: selalu buat heatmap korelasi ---
    try:
        df_corr = pd.DataFrame(np.hstack((X, Y)), columns=[f"X{i+1}" for i in range(X.shape[1])] + ["Y"])
        corr = df_corr.corr()

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(corr, cmap="coolwarm", interpolation="nearest")
        plt.colorbar(im, ax=ax)
        plt.title("Correlation Heatmap")
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
        plt.yticks(range(len(corr.columns)), corr.columns)
        heatmap_path = os.path.join(OUTPUT_DIR, "regression_heatmap.png")
        plt.tight_layout()
        plt.savefig(heatmap_path)
        plt.close()
        print(f"✅ Heatmap korelasi tersimpan di {heatmap_path}")
    except Exception as e:
        print(f"⚠️ Gagal membuat heatmap korelasi: {e}")

    # --- Tambahan: selalu buat HTML interaktif (Plotly) ---
    # Pilih fitur utama untuk scatter interaktif (X1 vs Y_Actual)
    try:
        fig_html = px.scatter(
            df_pred,
            x="X1",
            y="Y_Actual",
            color="Y_Predicted",
            size_max=8,
            color_continuous_scale="Viridis",
            title="Visualisasi Interaktif: Hubungan X1 dan Y"
        )
        html_path = os.path.join(OUTPUT_DIR, "interactive_matrix.html")
        fig_html.write_html(html_path, include_plotlyjs='cdn')
        print(f"🌐 Scatter interaktif tersimpan di {html_path}")
    except Exception as e:
        print(f"⚠️ Gagal membuat scatter interaktif: {e}")


    # --- Hitung metrik dan simpan ---
    metrics = compute_metrics(Y, y_pred)
    os.makedirs(os.path.dirname(METRIC_FILE), exist_ok=True)
    with open(METRIC_FILE, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"✅ Semua visualisasi dan metrik tersimpan di folder '{OUTPUT_DIR}'.")

    # --- Salin hasil ke web_app/static/plots ---
    try:
        os.makedirs(WEB_STATIC_DIR, exist_ok=True)
        for file in os.listdir(OUTPUT_DIR):
            if file.endswith((".png", ".html", ".csv")):
                src = os.path.join(OUTPUT_DIR, file)
                dst = os.path.join(WEB_STATIC_DIR, file)
                shutil.copy(src, dst)
        print(f"📂 Semua hasil visualisasi disalin ke folder web_app/static/plots/")
    except Exception as e:
        print(f"⚠️ Gagal menyalin hasil ke web_app/static/plots: {e}")

if __name__ == "__main__":
    main()
