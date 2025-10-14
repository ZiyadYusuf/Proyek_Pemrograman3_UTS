import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def plot_regression_heatmap(X, Y, Y_pred, output_dir):
    # Pastikan semua berbentuk array 1D dengan panjang yang sama
    n_rows = X.shape[0]
    y_actual = Y.flatten()
    y_pred = Y_pred.flatten()

    # Jika panjang tidak cocok, sesuaikan (ambil yang minimal)
    min_len = min(len(y_actual), len(y_pred), n_rows)
    X = X[:min_len, :]
    y_actual = y_actual[:min_len]
    y_pred = y_pred[:min_len]

    # Bangun DataFrame
    df = pd.DataFrame(X, columns=[f"X{i+1}" for i in range(X.shape[1])])
    df["Y_actual"] = y_actual
    df["Y_pred"] = y_pred

    # Buat heatmap korelasi
    plt.figure(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Heatmap Korelasi Variabel dan Hasil Regresi")

    # Simpan hasilnya
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "regression_heatmap.png")
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()

    print(f"✅ Heatmap korelasi tersimpan di {output_path}")
