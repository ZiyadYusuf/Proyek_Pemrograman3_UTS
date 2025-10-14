# proyek_matriks/operations/invers.py
from matrix import Matrix

def invers(matrix: Matrix) -> Matrix:
    """Menghitung invers matriks bujur sangkar menggunakan metode Gauss–Jordan untuk semua ukuran n×n."""
    if matrix.rows != matrix.cols:
        raise ValueError("Matriks harus bujur sangkar untuk dihitung inversnya.")

    n = matrix.rows
    A = [[float(val) for val in row] for row in matrix.data]
    I = [[float(1 if i == j else 0) for j in range(n)] for i in range(n)]
    eps = 1e-12  # toleransi untuk pivot mendekati nol

    for i in range(n):
        # Cari pivot terbesar untuk stabilitas numerik
        pivot_row = max(range(i, n), key=lambda r: abs(A[r][i]))
        if abs(A[pivot_row][i]) < eps:
            raise ValueError("Matriks singular atau hampir singular, tidak dapat di-invers.")

        # Tukar baris jika perlu
        if pivot_row != i:
            A[i], A[pivot_row] = A[pivot_row], A[i]
            I[i], I[pivot_row] = I[pivot_row], I[i]

        # Normalisasi baris pivot
        pivot = A[i][i]
        A[i] = [a / pivot for a in A[i]]
        I[i] = [a / pivot for a in I[i]]

        # Eliminasi kolom lain
        for j in range(n):
            if j != i:
                factor = A[j][i]
                A[j] = [a - factor * b for a, b in zip(A[j], A[i])]
                I[j] = [a - factor * b for a, b in zip(I[j], I[i])]

    return Matrix(I)
