# proyek_matriks/operations/regression.py
import csv
import json
import os
from matrix import Matrix
from operations.transpose import transpose
from operations.multiplier import multiply_matrices
from operations.invers import invers

def linear_regression(X: Matrix, Y: Matrix) -> Matrix:
    """
    Menghitung koefisien regresi linear dengan rumus:
        β = (X^T X)^(-1) X^T Y
    """
    if X.rows != Y.rows:
        raise ValueError("Jumlah baris X dan Y harus sama.")

    X_T = transpose(X)
    XTX = multiply_matrices(X_T, X)
    XTX_inv = invers(XTX)
    XTY = multiply_matrices(X_T, Y)
    beta = multiply_matrices(XTX_inv, XTY)

    return beta

def predict(X: Matrix, beta: Matrix) -> Matrix:
    """Menghitung Y_pred = X * β"""
    return multiply_matrices(X, beta)

def load_csv_as_matrices(file_path: str):
    """
    Membaca CSV dan memisahkan X dan Y:
    - Kolom terakhir diasumsikan sebagai Y (target)
    - Kolom sebelumnya sebagai X
    - Menambahkan kolom 1 (intercept) di awal X
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File '{file_path}' tidak ditemukan.")

    with open(file_path, "r") as f:
        reader = csv.reader(f)
        data = [list(map(float, row)) for row in reader if row]

    # Pisahkan X dan Y
    X_data = [([1.0] + row[:-1]) for row in data]
    Y_data = [[row[-1]] for row in data]

    X = Matrix(X_data)
    Y = Matrix(Y_data)
    return X, Y

def save_regression_result(beta: Matrix, Y_pred: Matrix, output_file="regression_output.json"):
    """Menyimpan hasil regresi ke file JSON agar bisa divisualisasikan"""
    result = {
        "beta": beta.data,
        "y_pred": Y_pred.data
    }
    with open(output_file, "w") as f:
        json.dump(result, f, indent=4)
    print(f"Hasil regresi disimpan ke '{output_file}'.")

# Demo langsung jika file dijalankan
if __name__ == "__main__":
    print(">>> Demo Regresi Linear dari data_input.csv\n")

    try:
        X, Y = load_csv_as_matrices("data_input.csv")

        print("Matriks X (dengan kolom 1 sebagai intercept):")
        print(X)
        print("\nMatriks Y (target):")
        print(Y)

        beta = linear_regression(X, Y)
        print("\nKoefisien Regresi (β):")
        print(beta)

        Y_pred = predict(X, beta)
        print("\nHasil Prediksi (Y_pred):")
        print(Y_pred)

        save_regression_result(beta, Y_pred)

    except Exception as e:
        print(f"Terjadi error: {e}")
