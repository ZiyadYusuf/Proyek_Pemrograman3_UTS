# proyek_matriks/operations/determinant.py
from matrix import Matrix

def find_determinant(matrix: Matrix) -> float:
    """Menghitung determinan matriks bujur sangkar untuk semua ukuran n×n."""
    if matrix.rows != matrix.cols:
        raise ValueError("Hanya matriks bujur sangkar yang memiliki determinan.")

    data = matrix.data
    n = matrix.rows

    # Basis 1x1
    if n == 1:
        return float(data[0][0])
    
    # Basis 2x2
    if n == 2:
        a, b = data[0]
        c, d = data[1]
        return float(a * d - b * c)

    # Rekursif untuk n>2
    det = 0
    for c in range(n):
        # buat minor dengan menghapus baris ke-0 dan kolom ke-c
        minor = [row[:c] + row[c+1:] for row in data[1:]]
        sign = (-1) ** c
        det += sign * data[0][c] * find_determinant(Matrix(minor))

    return float(det)
