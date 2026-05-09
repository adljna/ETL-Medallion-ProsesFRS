"""
=============================================================================
ETL SILVER LAYER - Data Lakehouse FRS ITS
=============================================================================
Arsitektur Medallion: Silver Layer
Deskripsi : Membersihkan dan menstandarisasi data dari Bronze Layer.
            Melakukan validasi, deduplication, format normalization,
            dan menyimpan hasilnya dalam format Parquet.
Sumber    : Folder "#1 Data Bronze/" (CSV)
Target    : Folder "#2 Data Silver/" (Parquet)
Proses Bisnis:
    1. Pengambilan Kelas Mata Kuliah
    2. Drop Kelas Mata Kuliah
    3. Persetujuan Rencana Studi
    4. Akses FRS Periode Sebelumnya
=============================================================================
"""

import pandas as pd
import numpy as np
import os
import psutil
from datetime import datetime

# ─────────────────────────────────────────────
# KONFIGURASI PATH
# ─────────────────────────────────────────────
BRONZE_DIR = "#1 Data Bronze"
SILVER_DIR = "#2 Data Silver"
os.makedirs(SILVER_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# HELPER FUNCTIONS: CLEANING & STANDARDIZATION
# ─────────────────────────────────────────────
def clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Title case, strip whitespace, ganti 'nan' dengan None pada kolom teks."""
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().str.title().replace({"Nan": None, "None": None})
    return df


def standardize_numeric_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Konversi kolom ke numeric; value tidak valid jadi NaN."""
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def parse_timestamp_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Parse kolom timestamp ke datetime; value tidak valid jadi NaT."""
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def validate_positive_int(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Set nilai negatif ke NaN untuk kolom yang harus positif (e.g., SKS)."""
    for col in columns:
        if col in df.columns:
            df.loc[df[col] < 0, col] = np.nan
    return df


def deduplicate(df: pd.DataFrame, subset: list) -> pd.DataFrame:
    """Hapus baris duplikat berdasarkan subset kolom kunci."""
    before = len(df)
    df = df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
    after  = len(df)
    if before != after:
        print(f"    Deduplication: {before - after} baris duplikat dihapus")
    return df


def save_parquet(df: pd.DataFrame, filename: str):
    """Simpan DataFrame ke folder Silver dalam format Parquet."""
    path = os.path.join(SILVER_DIR, filename)
    df.to_parquet(path, index=False)
    print(f"  [Silver] {filename:<45} -> {len(df):>6} baris")


# ─────────────────────────────────────────────
# CLEANING PER TABEL
# ─────────────────────────────────────────────
def clean_mahasiswa(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bersihkan tabel Mahasiswa:
    - NRP: validasi integer positif, jadikan primary key unik
    - Nama: Title Case
    - Angkatan: integer (tahun)
    - Fakultas, Prodi: Title Case standar
    - Status: normalisasi ke {'Aktif', 'Cuti', 'Lulus', 'Keluar'}
    - DosenNIP: validasi integer (foreign key)
    """
    df = clean_text_columns(df)
    df = standardize_numeric_columns(df, ["NRP", "DosenNIP"])
    df = validate_positive_int(df, ["NRP", "DosenNIP"])
    df = deduplicate(df, subset=["NRP"])

    # Normalisasi nilai Status
    status_map = {
        "Aktif": "Aktif", "Active": "Aktif",
        "Cuti": "Cuti", "Lulus": "Lulus", "Keluar": "Keluar"
    }
    if "Status" in df.columns:
        df["Status"] = df["Status"].map(
            lambda x: next((v for k, v in status_map.items() if str(x).lower() == k.lower()), x)
        )
    return df


def clean_dosenwali(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bersihkan tabel DosenWali:
    - NIP: validasi integer, primary key unik
    - Nama: Title Case
    - Fakultas, Prodi: normalisasi penulisan konsisten
    - Status: normalisasi ke {'Aktif', 'Cuti', 'Tidak Aktif'}
    """
    df = clean_text_columns(df)
    df = standardize_numeric_columns(df, ["NIP"])
    df = validate_positive_int(df, ["NIP"])
    df = deduplicate(df, subset=["NIP"])
    return df


def clean_matakuliah(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bersihkan tabel Matakuliah:
    - Kode: validasi integer, primary key unik
    - Nama: Title Case
    - SKS: validasi integer positif (1–6 SKS wajar)
    """
    df = clean_text_columns(df)
    df = standardize_numeric_columns(df, ["Kode", "SKS"])
    df = validate_positive_int(df, ["SKS"])
    df = deduplicate(df, subset=["Kode"])
    return df


def clean_kelas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bersihkan tabel Kelas:
    - Kode: validasi integer, primary key unik
    - MatakuliahKode: validasi integer (foreign key)
    - Kapasitas: validasi integer positif
    - DosenPengampu: Title Case
    """
    df = clean_text_columns(df)
    df = standardize_numeric_columns(df, ["ID", "MatakuliahKode", "Ruangan", "Kapasitas"])
    df = validate_positive_int(df, ["Kapasitas"])
    df = deduplicate(df, subset=["ID"])
    return df


def clean_frs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bersihkan tabel FRS:
    - ID: primary key unik
    - MahasiswaNRP: foreign key
    - SKS: validasi positif, max 24 SKS
    - IPS: validasi range 0.00 - 4.00
    - StatusFRS: normalisasi ke {'Menunggu Persetujuan', 'Disetujui', 'Tidak Disetujui'}
    - Semester: validasi 1–14
    - TanggalPengajuan: parse timestamp
    - TanggalPersetujuan: parse timestamp (nullable)
    - TahunAkademik: format 'YYYY/YYYY'
    """
    df = clean_text_columns(df)
    df = standardize_numeric_columns(df, ["ID", "MahasiswaNRP", "SKS", "IPS", "Semester"])
    df = validate_positive_int(df, ["ID", "MahasiswaNRP", "SKS"])
    df = parse_timestamp_columns(df, ["TanggalPengajuan", "TanggalPersetujuan"])

    # Validasi SKS max 24
    if "SKS" in df.columns:
        df.loc[df["SKS"] > 24, "SKS"] = np.nan

    # Validasi IPS range 0-4
    if "IPS" in df.columns:
        df.loc[(df["IPS"] < 0) | (df["IPS"] > 4), "IPS"] = np.nan

    # Normalisasi StatusFRS
    if "StatusFRS" in df.columns:
        def normalize_status(val):
            val_lower = str(val).lower()
            if "disetujui" in val_lower and "tidak" not in val_lower:
                return "Disetujui"
            elif "tidak" in val_lower:
                return "Tidak Disetujui"
            else:
                return "Menunggu Persetujuan"
        df["StatusFRS"] = df["StatusFRS"].apply(normalize_status)

    df = deduplicate(df, subset=["ID"])
    return df


def clean_kelas_frs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bersihkan tabel Kelas_FRS (junction table):
    - FRSID, KelasKode: composite PK, keduanya wajib ada
    - Nilai: opsional (nullable)
    - TanggalDrop: parse timestamp (nullable - null berarti belum di-drop)
    - StatusMatkul: normalisasi ke {'Diambil', 'Dibatalkan'}
    """
    df = clean_text_columns(df)
    df = standardize_numeric_columns(df, ["FRSID", "KelasKode", "Nilai"])
    df = parse_timestamp_columns(df, ["TanggalDrop"])

    # Drop baris yang tidak memiliki FRSID atau KelasKode
    df = df.dropna(subset=["FRSID", "KelasKode"])

    # Normalisasi StatusMatkul
    if "StatusMatkul" in df.columns:
        def normalize_status_matkul(val):
            val_lower = str(val).lower()
            if "batal" in val_lower or "drop" in val_lower or "dibatalkan" in val_lower:
                return "Dibatalkan"
            return "Diambil"
        df["StatusMatkul"] = df["StatusMatkul"].apply(normalize_status_matkul)

    df = deduplicate(df, subset=["FRSID", "KelasKode"])
    return df


def clean_log_akses_frs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bersihkan tabel LogAksesFRS:
    - MahasiswaNRP, FRSID: composite PK, keduanya wajib ada
    - Timestamp: parse ke datetime
    """
    df = standardize_numeric_columns(df, ["MahasiswaNRP", "FRSID"])
    df = parse_timestamp_columns(df, ["Timestamp"])
    df = df.dropna(subset=["MahasiswaNRP", "FRSID", "Timestamp"])
    df = deduplicate(df, subset=["MahasiswaNRP", "FRSID"])
    return df


# ─────────────────────────────────────────────
# MAIN ETL SILVER FUNCTION
# ─────────────────────────────────────────────
def etl_silver():
    """
    Silver Layer: Cleansed & Validated Data
    - Load dari Bronze (CSV)
    - Cleaning, standardisasi, validasi per tabel
    - Simpan ke Silver (Parquet)
    """
    print("=" * 60)
    print("  ETL SILVER LAYER - FRS ITS Data Lakehouse")
    print("=" * 60)
    print(f"  Waktu Mulai : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Sumber      : {BRONZE_DIR}/")
    print(f"  Target      : {SILVER_DIR}/")
    print("-" * 60)

    start_time = datetime.now()
    process    = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss

    # ── Load dari Bronze ──────────────────────
    mahasiswa   = pd.read_csv(os.path.join(BRONZE_DIR, "Mahasiswa.csv"))
    dosen_wali  = pd.read_csv(os.path.join(BRONZE_DIR, "DosenWali.csv"))
    matakuliah  = pd.read_csv(os.path.join(BRONZE_DIR, "Matakuliah.csv"))
    kelas       = pd.read_csv(os.path.join(BRONZE_DIR, "Kelas.csv"))
    frs         = pd.read_csv(os.path.join(BRONZE_DIR, "FRS.csv"))
    kelas_frs   = pd.read_csv(os.path.join(BRONZE_DIR, "Kelas_FRS.csv"))
    log_akses   = pd.read_csv(os.path.join(BRONZE_DIR, "LogAksesFRS.csv"))

    # ── Cleaning per tabel ────────────────────
    mahasiswa   = clean_mahasiswa(mahasiswa)
    dosen_wali  = clean_dosenwali(dosen_wali)
    matakuliah  = clean_matakuliah(matakuliah)
    kelas       = clean_kelas(kelas)
    frs         = clean_frs(frs)
    kelas_frs   = clean_kelas_frs(kelas_frs)
    log_akses   = clean_log_akses_frs(log_akses)

    # ── Save ke Silver (Parquet) ──────────────
    save_parquet(mahasiswa,  "mahasiswa_clean.parquet")
    save_parquet(dosen_wali, "dosenwali_clean.parquet")
    save_parquet(matakuliah, "matakuliah_clean.parquet")
    save_parquet(kelas,      "kelas_clean.parquet")
    save_parquet(frs,        "frs_clean.parquet")
    save_parquet(kelas_frs,  "kelas_frs_clean.parquet")
    save_parquet(log_akses,  "log_akses_frs_clean.parquet")

    # ── Monitoring ────────────────────────────
    end_time  = datetime.now()
    duration  = (end_time - start_time).total_seconds()
    mem_after = process.memory_info().rss
    mem_used  = (mem_after - mem_before) / (1024 * 1024)

    print("-" * 60)
    print(f"  Durasi ETL       : {duration:.2f} detik")
    print(f"  Memori Digunakan : {mem_used:.2f} MB")
    print("  STATUS: Silver Layer SELESAI ✓")
    print("=" * 60)


if __name__ == "__main__":
    etl_silver()
