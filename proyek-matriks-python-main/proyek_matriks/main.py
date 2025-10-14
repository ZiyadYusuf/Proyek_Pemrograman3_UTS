# proyek_matriks/main.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from matrix import Matrix
from importers.csv_importer import import_from_csv
from operations.adder import add_matrices
from operations.multiplier import multiply_matrices
from operations.transpose import transpose
from operations.invers import invers
from operations.regression import linear_regression
from utilities import print_matrix, same_shape, can_multiply, make_compatible_matrix_like
from operations.regression import predict, save_regression_result

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)  # ubah working directory ke folder proyek_matriks

print("Working directory:", os.getcwd())
if __name__ == "__main__":
    print("====== DEMO LENGKAP LIBRARY MATRIKS ======")

    try:
        # === 1. Impor Matriks Utama dari CSV ===
        matriks_utama = import_from_csv("data_input.csv")
        print("\nMatriks Utama (dari data_input.csv):")
        print_matrix(matriks_utama)

        # === 2. Buat Matriks Kedua Otomatis ===
        rows, cols = matriks_utama.rows, matriks_utama.cols
        data_kedua = [[(i + j + 1) for j in range(cols)] for i in range(rows)]
        matriks_kedua = Matrix(data_kedua)
        print("\nMatriks Kedua (dibuat di kode):")
        print_matrix(matriks_kedua)

        # === 3. Penjumlahan Matriks ===
        if not same_shape(matriks_utama, matriks_kedua):
            print("\n[!] Ukuran tidak cocok untuk penjumlahan. Matriks kedua disesuaikan otomatis.")
            matriks_kedua = make_compatible_matrix_like(matriks_utama)

        print("\n>>> Hasil Penjumlahan (Utama + Kedua):")
        hasil_jumlah = add_matrices(matriks_utama, matriks_kedua)
        print_matrix(hasil_jumlah)

        # === 4. Perkalian Matriks ===
        if not can_multiply(matriks_utama, matriks_kedua):
            print("\n[!] Ukuran tidak cocok untuk perkalian. Matriks kedua disesuaikan otomatis.")
            matriks_kedua = make_compatible_matrix_like(
                Matrix([[1] * matriks_utama.rows for _ in range(matriks_utama.cols)])
            )

        print("\n>>> Hasil Perkalian (Utama * Kedua):")
        hasil_kali = multiply_matrices(matriks_utama, matriks_kedua)
        print_matrix(hasil_kali)

        # === 5. Transpose ===
        print("\n>>> Hasil Transpose (dari Matriks Utama):")
        hasil_transpose = transpose(matriks_utama)
        print_matrix(hasil_transpose)

        # === 6. Invers (jika persegi) ===
        if matriks_utama.rows == matriks_utama.cols:
            print("\n>>> Hasil Invers (dari Matriks Utama):")
            hasil_invers = invers(matriks_utama)
            print_matrix(hasil_invers)
        else:
            print("\n[!] Matriks tidak persegi, tidak dapat dihitung inversnya.")

        # === 7. Regresi Linear (Demo) ===
        print("\n>>> Demo Regresi Linear:")
        # Misal data kecil untuk uji
        X = Matrix([
            [1, 1.2, 3.4],
            [1, 2.0, 2.8],
            [1, 3.5, 4.2],
            [1, 4.0, 5.0]
        ])
        Y = Matrix([[10.1], [8.5], [12.3], [13.0]])
        print("\nMatriks X (dengan kolom 1 sebagai intercept):")
        print_matrix(X)
        print("Matriks Y (target):")
        print_matrix(Y)

        beta = linear_regression(X, Y)
        print("\nKoefisien Regresi (β):")
        print_matrix(beta)

        # Prediksi dan simpan hasil regresi
        Y_pred = predict(X, beta)
        save_regression_result(beta, Y_pred)

    except FileNotFoundError:
        print("\nError: File 'data_input.csv' tidak ditemukan. Pastikan file sudah ada.")
    except ValueError as e:
        print(f"\nError Operasi Matriks: {e}")
    except Exception as e:
        print(f"\nTerjadi error yang tidak terduga: {e}")
