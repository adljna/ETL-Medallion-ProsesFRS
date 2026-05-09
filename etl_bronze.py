"""
=============================================================================
ETL BRONZE LAYER - Data Lakehouse FRS ITS
=============================================================================
Arsitektur Medallion: Bronze Layer
Deskripsi : Mengekstrak data RAW dari database OLTP (MySQL) ke dalam
            file CSV sebagai raw ingestion layer tanpa transformasi apapun.
Sumber    : Database OLTP (ProsesFRS)
Target    : Folder "Data Bronze/" dalam format CSV
Proses Bisnis:
    1. Pengambilan Kelas Mata Kuliah
    2. Drop Kelas Mata Kuliah
    3. Persetujuan Rencana Studi
    4. Akses FRS Periode Sebelumnya
=============================================================================
"""

import pandas as pd
import os
import psutil
from sqlalchemy import create_engine
from datetime import datetime

# ─────────────────────────────────────────────
# KONFIGURASI DATABASE
# ─────────────────────────────────────────────
DB_CONNECTION = "mysql+pymysql"
DB_HOST       = "127.0.0.1"
DB_PORT       = "3306"
SOURCE_DB     = "prosesfrs"        # Nama database OLTP
DB_USERNAME   = "root"
DB_PASSWORD   = ""

# ─────────────────────────────────────────────
# TABEL-TABEL SUMBER DARI OLTP
# ─────────────────────────────────────────────
# Mencakup seluruh tabel yang diperlukan untuk keempat proses bisnis
SOURCE_TABLES = [
    "mahasiswa",       # Data master mahasiswa
    "dosenwali",       # Data master dosen wali
    "matakuliah",      # Katalog mata kuliah
    "kelas",           # Daftar kelas per mata kuliah
    "frs",             # Formulir Rencana Studi per semester
    "kelas_frs",       # Kelas yang diambil/di-drop dalam FRS
    "logaksesfrs",     # Log akses FRS periode sebelumnya
]

BRONZE_DIR = "#1 Data Bronze"

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
def create_db_connection(db_name: str):
    """Membuat koneksi ke database MySQL via SQLAlchemy."""
    engine = create_engine(
        f"{DB_CONNECTION}://{DB_USERNAME}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{db_name}",
        echo=False
    )
    return engine


def extract_table(engine, table_name: str, bronze_dir: str) -> int:
    """
    Mengekstrak satu tabel dari OLTP dan menyimpannya sebagai CSV (raw).
    Tidak ada transformasi - data disimpan apa adanya (as-is).
    Return: jumlah baris yang diekstrak
    """
    df = pd.read_sql(f"SELECT * FROM `{table_name}`", engine)
    filepath = os.path.join(bronze_dir, f"{table_name}.csv")
    df.to_csv(filepath, index=False, encoding="utf-8")
    print(f"  [Bronze] {table_name:<20} -> {len(df):>6} baris  ->  {filepath}")
    return len(df)

# ─────────────────────────────────────────────
# MAIN ETL BRONZE FUNCTION
# ─────────────────────────────────────────────
def extract_to_bronze():
    """
    Bronze Layer: Raw Ingestion
    - Ekstrak semua tabel dari database OLTP
    - Simpan sebagai CSV tanpa modifikasi
    - Catat metadata: durasi, memori, jumlah baris
    """
    print("=" * 60)
    print("  ETL BRONZE LAYER - FRS ITS Data Lakehouse")
    print("=" * 60)
    print(f"  Waktu Mulai : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Sumber DB   : {SOURCE_DB}")
    print(f"  Target Dir  : {BRONZE_DIR}/")
    print("-" * 60)

    # Buat direktori bronze jika belum ada
    os.makedirs(BRONZE_DIR, exist_ok=True)

    # Inisialisasi monitoring
    start_time   = datetime.now()
    process      = psutil.Process(os.getpid())
    mem_before   = process.memory_info().rss
    total_rows   = 0

    # Koneksi ke OLTP
    engine = create_db_connection(SOURCE_DB)

    # Ekstrak tiap tabel
    for table in SOURCE_TABLES:
        try:
            rows = extract_table(engine, table, BRONZE_DIR)
            total_rows += rows
        except Exception as e:
            print(f"  [ERROR] Tabel '{table}': {e}")

    engine.dispose()

    # Hitung durasi & memori
    end_time  = datetime.now()
    duration  = (end_time - start_time).total_seconds()
    mem_after = process.memory_info().rss
    mem_used  = (mem_after - mem_before) / (1024 * 1024)

    print("-" * 60)
    print(f"  Total Baris Diekstrak : {total_rows}")
    print(f"  Durasi ETL            : {duration:.2f} detik")
    print(f"  Memori Digunakan      : {mem_used:.2f} MB")
    print("  STATUS: Bronze Layer SELESAI ✓")
    print("=" * 60)


if __name__ == "__main__":
    extract_to_bronze()
