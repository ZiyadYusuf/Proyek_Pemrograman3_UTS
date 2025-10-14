# importers/csv_importer.py
import csv
from matrix import Matrix

def import_from_csv(filename):
    """Membaca data dari file CSV dan mengembalikannya sebagai objek Matriks."""
    data = []
    with open(filename, 'r') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            # Mengubah setiap item dari string menjadi integer
            numeric_row = [int(item) for item in row]
            data.append(numeric_row)

    print(f"Data berhasil diimpor dari {filename}")
    return Matrix(data)
