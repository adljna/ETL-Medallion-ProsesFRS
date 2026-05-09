"""
=============================================================================
ETL GOLD LAYER - Data Lakehouse FRS ITS
=============================================================================
Arsitektur Medallion: Gold Layer
Deskripsi : Membangun star schema Data Warehouse dari Silver Layer.
            Menghasilkan tabel dimensi dan fakta siap analisis.
            Menerapkan SCD (Slowly Changing Dimension) sesuai desain.
Sumber    : Folder "Data Silver/" (Parquet)
Target    : Folder "Data Gold/" (Parquet)

STAR SCHEMA:
  Proses 1: fact_pengambilan_kelas
  Proses 2: fact_drop_kelas
  Proses 3: fact_rencana_studi
  Proses 4: fact_akses_frs

DIMENSI BERSAMA:
  dim_mahasiswa, dim_kelas, dim_semester, dim_waktu,
  dim_doswal, dim_frs,
  dim_statusPengambilan, dim_statusDrop, dim_statusPersetujuan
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
SILVER_DIR = "#2 Data Silver"
GOLD_DIR   = "#3 Data Gold"
os.makedirs(GOLD_DIR, exist_ok=True)

TODAY = pd.to_datetime(datetime.today().date())


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
def load_parquet(filename: str) -> pd.DataFrame:
    """Load file Parquet dari Silver layer."""
    return pd.read_parquet(os.path.join(SILVER_DIR, filename))


def save_parquet(df: pd.DataFrame, filename: str):
    """Simpan DataFrame ke Gold layer sebagai Parquet."""
    path = os.path.join(GOLD_DIR, filename)
    df.to_parquet(path, index=False)
    print(f"  [Gold] {filename:<50} -> {len(df):>6} baris")


def load_existing_gold(filename: str) -> pd.DataFrame:
    """Load tabel Gold yang sudah ada (untuk SCD). Return empty DF jika belum ada."""
    path = os.path.join(GOLD_DIR, filename)
    try:
        return pd.read_parquet(path)
    except FileNotFoundError:
        return pd.DataFrame()


# ─────────────────────────────────────────────
# SCD TYPE 2 HANDLER
# ─────────────────────────────────────────────
def apply_scd_type2(new_df: pd.DataFrame, old_df: pd.DataFrame,
                    natural_key: str, tracked_cols: list,
                    surrogate_key: str) -> pd.DataFrame:
    """
    Generik SCD Type 2:
    - Jika record baru (natural_key tidak ada di old): tambah baris baru
    - Jika ada perubahan pada tracked_cols: tutup record lama, tambah baru
    - Jika tidak ada perubahan: biarkan
    Kolom tambahan: surrogate_key, valid_from, valid_to, is_current
    """
    if old_df.empty:
        result = new_df.copy().reset_index(drop=True)
        result[surrogate_key] = range(1, len(result) + 1)
        result["valid_from"]  = TODAY
        result["valid_to"]    = pd.NaT
        result["is_current"]  = True
        return result

    last_key = int(old_df[surrogate_key].max())
    new_rows = []

    for _, row in new_df.iterrows():
        match = old_df[(old_df[natural_key] == row[natural_key]) & (old_df["is_current"] == True)]

        if match.empty:
            # Record baru
            last_key += 1
            d = row.to_dict()
            d.update({surrogate_key: last_key, "valid_from": TODAY, "valid_to": pd.NaT, "is_current": True})
            new_rows.append(d)
        else:
            existing = match.iloc[0]
            changed  = any(existing.get(c) != row.get(c) for c in tracked_cols if c in row)
            if changed:
                # Tutup record lama
                old_df.loc[match.index, "valid_to"]    = TODAY
                old_df.loc[match.index, "is_current"]  = False
                # Tambah record baru
                last_key += 1
                d = row.to_dict()
                d.update({surrogate_key: last_key, "valid_from": TODAY, "valid_to": pd.NaT, "is_current": True})
                new_rows.append(d)

    if new_rows:
        combined = pd.concat([old_df, pd.DataFrame(new_rows)], ignore_index=True)
    else:
        combined = old_df.copy()

    return combined


# ─────────────────────────────────────────────
# DIMENSI BUILDERS
# ─────────────────────────────────────────────

def build_dim_mahasiswa(mahasiswa: pd.DataFrame) -> pd.DataFrame:
    """
    dim_mahasiswa - SCD Type 2 pada kolom 'Status'
    Kolom: nrp, nama, angkatan, fakultas, prodi, status
    """
    df = mahasiswa.rename(columns={
        "NRP": "nrp", "Nama": "nama", "Angkatan": "angkatan",
        "Fakultas": "fakultas", "Prodi": "prodi", "Status": "status"
    })[["nrp", "nama", "angkatan", "fakultas", "prodi", "status"]]

    old_df = load_existing_gold("dim_mahasiswa.parquet")
    result = apply_scd_type2(df, old_df, natural_key="nrp",
                             tracked_cols=["status"], surrogate_key="mahasiswa_key")
    return result


def build_dim_doswal(dosen_wali: pd.DataFrame) -> pd.DataFrame:
    """
    dim_doswal - SCD Type 3 disimulasikan sebagai Type 2:
    Mencatat perubahan pada fakultas, prodi, status dosen wali.
    Kolom: nip, nama, fakultas, prodi, status
    """
    df = dosen_wali.rename(columns={
        "NIP": "nip", "Nama": "nama",
        "Fakultas": "fakultas", "Prodi": "prodi", "Status": "status"
    })[["nip", "nama", "fakultas", "prodi", "status"]]

    old_df = load_existing_gold("dim_doswal.parquet")
    result = apply_scd_type2(df, old_df, natural_key="nip",
                             tracked_cols=["fakultas", "prodi", "status"],
                             surrogate_key="doswal_key")
    return result


def build_dim_kelas(kelas: pd.DataFrame, matakuliah: pd.DataFrame) -> pd.DataFrame:
    """
    dim_kelas - SCD Campuran:
      kapasitas  : SCD Type 1 (overwrite)
      sks        : SCD Type 2 (historis)
      dosenPengampu : SCD Type 2 (historis)
    Kolom: kelasID, matakuliah, kapasitas, sks, dosenPengampu
    """
    merged = kelas.merge(matakuliah, left_on="MataKuliahKode", right_on="Kode", how="left")
    df = pd.DataFrame({
        "kelasID"       : merged["ID"],
        "matakuliah"    : merged["Nama"],
        "kapasitas"     : merged["Kapasitas"],
        "sks"           : merged["SKS"],
        "dosenPengampu" : merged["DosenPengampu"]
    })

    old_df = load_existing_gold("dim_kelas.parquet")

    # SCD Type 1 (kapasitas): overwrite langsung
    if not old_df.empty and "kapasitas" in old_df.columns:
        for idx, row in df.iterrows():
            mask = (old_df["kelasID"] == row["kelasID"]) & (old_df["is_current"] == True)
            if mask.any():
                old_df.loc[mask, "kapasitas"] = row["kapasitas"]

    # SCD Type 2 (sks, dosenPengampu)
    result = apply_scd_type2(df, old_df, natural_key="kelasID",
                             tracked_cols=["sks", "dosenPengampu"],
                             surrogate_key="kelas_key")
    return result


def build_dim_frs(frs: pd.DataFrame) -> pd.DataFrame:
    """
    dim_frs - digunakan oleh Proses 4 (Akses FRS Periode Sebelumnya)
    SCD Type 1 pada status, SCD Type 2 pada totalSks
    Kolom: frsID, statusFRS, totalSks
    """
    df = frs.rename(columns={
        "ID": "frsID", "StatusFRS": "statusFRS", "SKS": "totalSks"
    })[["frsID", "statusFRS", "totalSks"]]

    old_df = load_existing_gold("dim_frs.parquet")

    # SCD Type 1 (statusFRS): overwrite jika berubah
    if not old_df.empty and "statusFRS" in old_df.columns:
        for idx, row in df.iterrows():
            mask = (old_df["frsID"] == row["frsID"]) & (old_df["is_current"] == True)
            if mask.any():
                old_df.loc[mask, "statusFRS"] = row["statusFRS"]

    # SCD Type 2 (totalSks): historis
    result = apply_scd_type2(df, old_df, natural_key="frsID",
                             tracked_cols=["totalSks"],
                             surrogate_key="frs_key")
    return result


def build_dim_semester(frs: pd.DataFrame) -> pd.DataFrame:
    """
    dim_semester - SCD Type 0 (tidak berubah)
    Kolom: semestID, thnAkademik, semester
    """
    df = frs[["TahunAkademik", "Semester"]].drop_duplicates().reset_index(drop=True)
    df = df.rename(columns={"TahunAkademik": "thnAkademik", "Semester": "semester"})
    df["semestID"] = df.index + 1
    return df[["semestID", "thnAkademik", "semester"]]


def build_dim_waktu(frs: pd.DataFrame, kelas_frs: pd.DataFrame,
                    log_akses: pd.DataFrame) -> pd.DataFrame:
    """
    dim_waktu - SCD Type 0
    Mengumpulkan semua timestamp dari FRS, Kelas_FRS, dan LogAksesFRS.
    Kolom: date, time
    """
    dates = []
    for col in ["TanggalPengajuan", "TanggalPersetujuan"]:
        if col in frs.columns:
            dates.append(frs[col].dropna())

    if "TanggalDrop" in kelas_frs.columns:
        dates.append(kelas_frs["TanggalDrop"].dropna())

    if "Timestamp" in log_akses.columns:
        dates.append(log_akses["Timestamp"].dropna())

    all_timestamps = pd.concat(dates, ignore_index=True)
    all_timestamps = pd.to_datetime(all_timestamps, errors="coerce").dropna()

    dim_waktu = pd.DataFrame({
        "date": all_timestamps.dt.date,
        "time": all_timestamps.dt.time
    }).drop_duplicates().reset_index(drop=True)

    dim_waktu["date"] = pd.to_datetime(dim_waktu["date"])
    return dim_waktu


def build_dim_status_pengambilan(kelas_frs: pd.DataFrame) -> pd.DataFrame:
    """
    dim_statusPengambilan - SCD Type 1
    Nilai: 'Diambil', 'Dibatalkan'
    Kolom: statID, statusPengambilan
    """
    values = kelas_frs["StatusMatkul"].dropna().unique().tolist()
    # Pastikan selalu ada kedua nilai standar
    for v in ["Diambil", "Dibatalkan"]:
        if v not in values:
            values.append(v)

    df = pd.DataFrame({
        "statID"            : range(1, len(values) + 1),
        "statusPengambilan" : values
    })
    return df


def build_dim_status_drop(kelas_frs: pd.DataFrame) -> pd.DataFrame:
    """
    dim_statusDrop - SCD Type 1
    Logic: TanggalDrop not null = 'Dropped', else = 'Not Dropped'
    Kolom: statID, statusDrop
    """
    df = pd.DataFrame({
        "statID"    : [1, 2],
        "statusDrop": ["Dropped", "Not Dropped"]
    })
    return df


def build_dim_status_persetujuan(frs: pd.DataFrame) -> pd.DataFrame:
    """
    dim_statusPersetujuan - SCD Type 1
    Nilai: 'Disetujui', 'Menunggu Persetujuan', 'Tidak Disetujui'
    Kolom: statID, statusPersetujuan
    """
    values = frs["StatusFRS"].dropna().unique().tolist()
    df = pd.DataFrame({
        "statID"           : range(1, len(values) + 1),
        "statusPersetujuan": values
    })
    return df


# ─────────────────────────────────────────────
# FACT TABLE BUILDERS
# ─────────────────────────────────────────────

def build_fact_pengambilan_kelas(kelas_frs: pd.DataFrame, frs: pd.DataFrame,
                                  dim_mahasiswa: pd.DataFrame, dim_kelas: pd.DataFrame,
                                  dim_semester: pd.DataFrame, dim_waktu: pd.DataFrame,
                                  dim_status_pengambilan: pd.DataFrame,
                                  matakuliah: pd.DataFrame) -> pd.DataFrame:
    """
    Proses Bisnis 1: Pengambilan Kelas Mata Kuliah
    Grain: Satu baris per mahasiswa per kelas yang DIAMBIL per semester
    Facts: totalSks (additive), jumlahMatkul (additive)
    """
    # Filter hanya kelas yang diambil (bukan di-drop)
    ambil = kelas_frs[kelas_frs["StatusMatkul"] == "Diambil"].copy()

    # Join dengan FRS untuk mendapatkan mahasiswa dan semester
    df = ambil.merge(frs[["ID", "MahasiswaNRP", "TahunAkademik", "Semester", "TanggalPengajuan"]],
                     left_on="FRSID", right_on="ID", how="left")

    # Join semester
    sem_lookup = dim_semester.rename(columns={"thnAkademik": "TahunAkademik", "semester": "Semester"})
    df = df.merge(sem_lookup[["TahunAkademik", "Semester", "semestID"]], on=["TahunAkademik", "Semester"], how="left")

    # Join kelas + matakuliah untuk SKS
    kelas_mk = dim_kelas[dim_kelas["is_current"] == True][["kelasID", "sks"]].rename(
        columns={"kelasID": "KelasKode"})
    df = df.merge(kelas_mk, on="KelasKode", how="left")

    # Join status pengambilan
    stat_map = dim_status_pengambilan.set_index("statusPengambilan")["statID"]
    df["statusPengambilan_statID"] = df["StatusMatkul"].map(stat_map)

    # Waktu dari TanggalPengajuan
    df["waktu_date"] = pd.to_datetime(df["TanggalPengajuan"], errors="coerce").dt.date
    df["waktu_date"] = pd.to_datetime(df["waktu_date"])

    # Hitung facts per mahasiswa per semester
    fact = df.groupby(["MahasiswaNRP", "KelasKode", "semestID",
                        "statusPengambilan_statID", "waktu_date"]).agg(
        totalSks    = ("sks", "sum"),
        jumlahMatkul= ("KelasKode", "count")
    ).reset_index()

    fact = fact.rename(columns={
        "MahasiswaNRP"            : "dim_mahasiswa_nrp",
        "KelasKode"               : "dim_kelas_kelasID",
        "semestID"                : "dim_semester_semestID",
        "statusPengambilan_statID": "dim_statusPengambilan_statID",
        "waktu_date"              : "dim_waktu_date"
    })

    fact = fact.dropna(subset=["dim_mahasiswa_nrp", "dim_kelas_kelasID"]).reset_index(drop=True)
    fact.insert(0, "fact_id", fact.index + 1)
    return fact


def build_fact_drop_kelas(kelas_frs: pd.DataFrame, frs: pd.DataFrame,
                           dim_kelas: pd.DataFrame, dim_semester: pd.DataFrame,
                           dim_status_drop: pd.DataFrame) -> pd.DataFrame:
    """
    Proses Bisnis 2: Drop Kelas Mata Kuliah
    Grain: Satu baris per mahasiswa per kelas yang DI-DROP per semester
    Facts: totalSksDrop (additive), jumlahMatkulDrop (additive)
    """
    # Filter hanya kelas yang di-drop (TanggalDrop tidak null)
    dropped = kelas_frs[kelas_frs["TanggalDrop"].notna()].copy()

    # Join dengan FRS
    df = dropped.merge(frs[["ID", "MahasiswaNRP", "TahunAkademik", "Semester"]],
                       left_on="FRSID", right_on="ID", how="left")

    # Join semester
    sem_lookup = dim_semester.rename(columns={"thnAkademik": "TahunAkademik", "semester": "Semester"})
    df = df.merge(sem_lookup[["TahunAkademik", "Semester", "semestID"]], on=["TahunAkademik", "Semester"], how="left")

    # Join SKS dari dim_kelas
    kelas_sks = dim_kelas[dim_kelas["is_current"] == True][["kelasID", "sks"]].rename(
        columns={"kelasID": "KelasKode"})
    df = df.merge(kelas_sks, on="KelasKode", how="left")

    # Status drop: semua di sini adalah 'Dropped'
    df["statusDrop_statID"] = 1  # ID 1 = 'Dropped'

    # Waktu drop
    df["waktu_date"] = pd.to_datetime(df["TanggalDrop"], errors="coerce").dt.date
    df["waktu_date"] = pd.to_datetime(df["waktu_date"])

    # Hitung facts
    fact = df.groupby(["MahasiswaNRP", "KelasKode", "semestID",
                        "statusDrop_statID", "waktu_date"]).agg(
        totalSksDrop    = ("sks", "sum"),
        jumlahMatkulDrop= ("KelasKode", "count")
    ).reset_index()

    fact = fact.rename(columns={
        "MahasiswaNRP"      : "dim_mahasiswa_nrp",
        "KelasKode"         : "dim_kelas_kelasID",
        "semestID"          : "dim_semester_semestID",
        "statusDrop_statID" : "dim_statusDrop_statID",
        "waktu_date"        : "dim_waktu_date"
    })

    fact = fact.dropna(subset=["dim_mahasiswa_nrp", "dim_kelas_kelasID"]).reset_index(drop=True)
    fact.insert(0, "fact_id", fact.index + 1)
    return fact


def build_fact_rencana_studi(frs: pd.DataFrame, kelas_frs: pd.DataFrame,
                              dim_mahasiswa: pd.DataFrame, dim_kelas: pd.DataFrame,
                              dim_doswal: pd.DataFrame, dim_semester: pd.DataFrame,
                              dim_waktu: pd.DataFrame,
                              dim_status_persetujuan: pd.DataFrame,
                              mahasiswa: pd.DataFrame) -> pd.DataFrame:
    """
    Proses Bisnis 3: Persetujuan Rencana Studi
    Grain: Satu baris per rencana studi yang disetujui per mahasiswa per semester
    Facts: totalSKS (additive), jumlahMatkul (additive), IPS (non-additive)
    Degenerate Dim: frsID
    """
    # Join FRS dengan Mahasiswa untuk mendapat DosenNIP
    df = frs.merge(mahasiswa[["NRP", "DosenNIP"]], left_on="MahasiswaNRP", right_on="NRP", how="left")

    # Join semester
    sem_lookup = dim_semester.rename(columns={"thnAkademik": "TahunAkademik", "semester": "Semester"})
    df = df.merge(sem_lookup[["TahunAkademik", "Semester", "semestID"]], on=["TahunAkademik", "Semester"], how="left")

    # Hitung jumlahMatkul dari Kelas_FRS (status Diambil)
    matkul_count = kelas_frs[kelas_frs["StatusMatkul"] == "Diambil"].groupby("FRSID").size().reset_index()
    matkul_count.columns = ["ID", "jumlahMatkul"]
    df = df.merge(matkul_count, on="ID", how="left")
    df["jumlahMatkul"] = df["jumlahMatkul"].fillna(0).astype(int)

    # Waktu persetujuan
    df["waktu_date"] = pd.to_datetime(df["TanggalPersetujuan"], errors="coerce").dt.date
    df["waktu_date"] = pd.to_datetime(df["waktu_date"])

    # Status persetujuan
    stat_map = dim_status_persetujuan.set_index("statusPersetujuan")["statID"]
    df["statusPersetujuan_statID"] = df["StatusFRS"].map(stat_map)

    fact = df.rename(columns={
        "MahasiswaNRP"            : "dim_mahasiswa_nrp",
        "DosenNIP"                : "dim_doswal_nip",
        "semestID"                : "dim_semester_semestID",
        "waktu_date"              : "dim_waktu_date",
        "statusPersetujuan_statID": "dim_statusPersetujuan_statID",
        "SKS"                     : "totalSks",
        "IPS"                     : "ips",
        "ID"                      : "frsID"
    })[[
        "dim_mahasiswa_nrp", "dim_doswal_nip", "dim_semester_semestID",
        "dim_waktu_date", "dim_statusPersetujuan_statID",
        "totalSks", "jumlahMatkul", "ips", "frsID"
    ]]

    fact = fact.dropna(subset=["dim_mahasiswa_nrp"]).reset_index(drop=True)
    fact.insert(0, "fact_id", fact.index + 1)
    return fact


def build_fact_akses_frs(log_akses: pd.DataFrame, frs: pd.DataFrame,
                          dim_semester: pd.DataFrame) -> pd.DataFrame:
    """
    Proses Bisnis 4: Akses FRS Periode Sebelumnya
    Grain: Satu baris per aksi akses FRS periode sebelumnya per mahasiswa
    Type: FACTLESS FACT TABLE (tidak ada measures numerik)
    Kolom: dim_mahasiswa_nrp, dim_waktu_date, dim_semester_semestID, dim_frs_frsID
    """
    df = log_akses.merge(frs[["ID", "TahunAkademik", "Semester"]],
                         left_on="FRSID", right_on="ID", how="left")

    sem_lookup = dim_semester.rename(columns={"thnAkademik": "TahunAkademik", "semester": "Semester"})
    df = df.merge(sem_lookup[["TahunAkademik", "Semester", "semestID"]], on=["TahunAkademik", "Semester"], how="left")

    df["waktu_date"] = pd.to_datetime(df["Timestamp"], errors="coerce").dt.date
    df["waktu_date"] = pd.to_datetime(df["waktu_date"])

    fact = df.rename(columns={
        "MahasiswaNRP": "dim_mahasiswa_nrp",
        "FRSID"       : "dim_frs_frsID",
        "semestID"    : "dim_semester_semestID",
        "waktu_date"  : "dim_waktu_date"
    })[[
        "dim_mahasiswa_nrp", "dim_waktu_date",
        "dim_semester_semestID", "dim_frs_frsID"
    ]]

    fact = fact.dropna(subset=["dim_mahasiswa_nrp", "dim_frs_frsID"]).reset_index(drop=True)
    fact.insert(0, "fact_id", fact.index + 1)
    return fact


# ─────────────────────────────────────────────
# MAIN ETL GOLD FUNCTION
# ─────────────────────────────────────────────
def etl_gold():
    """
    Gold Layer: Analytics-Ready Star Schema
    - Load data bersih dari Silver
    - Bangun semua dimensi (dengan SCD)
    - Bangun semua tabel fakta
    - Simpan ke Gold layer
    """
    print("=" * 60)
    print("  ETL GOLD LAYER - FRS ITS Data Lakehouse")
    print("=" * 60)
    print(f"  Waktu Mulai : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Sumber      : {SILVER_DIR}/")
    print(f"  Target      : {GOLD_DIR}/")
    print("-" * 60)

    start_time = datetime.now()
    process    = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss

    # ── Load dari Silver ──────────────────────
    print("  [1/3] Loading Silver data...")
    mahasiswa  = load_parquet("mahasiswa_clean.parquet")
    dosen_wali = load_parquet("dosenwali_clean.parquet")
    matakuliah = load_parquet("matakuliah_clean.parquet")
    kelas      = load_parquet("kelas_clean.parquet")
    frs        = load_parquet("frs_clean.parquet")
    kelas_frs  = load_parquet("kelas_frs_clean.parquet")
    log_akses  = load_parquet("log_akses_frs_clean.parquet")

    # ── Build Dimensi ─────────────────────────
    print("\n  [2/3] Building Dimensions...")
    dim_mahasiswa          = build_dim_mahasiswa(mahasiswa)
    dim_doswal             = build_dim_doswal(dosen_wali)
    dim_kelas              = build_dim_kelas(kelas, matakuliah)
    dim_frs                = build_dim_frs(frs)
    dim_semester           = build_dim_semester(frs)
    dim_waktu              = build_dim_waktu(frs, kelas_frs, log_akses)
    dim_status_pengambilan = build_dim_status_pengambilan(kelas_frs)
    dim_status_drop        = build_dim_status_drop(kelas_frs)
    dim_status_persetujuan = build_dim_status_persetujuan(frs)

    # Save dimensi
    save_parquet(dim_mahasiswa,          "dim_mahasiswa.parquet")
    save_parquet(dim_doswal,             "dim_doswal.parquet")
    save_parquet(dim_kelas,              "dim_kelas.parquet")
    save_parquet(dim_frs,               "dim_frs.parquet")
    save_parquet(dim_semester,           "dim_semester.parquet")
    save_parquet(dim_waktu,              "dim_waktu.parquet")
    save_parquet(dim_status_pengambilan, "dim_statusPengambilan.parquet")
    save_parquet(dim_status_drop,        "dim_statusDrop.parquet")
    save_parquet(dim_status_persetujuan, "dim_statusPersetujuan.parquet")

    # ── Build Fact Tables ─────────────────────
    print("\n  [3/3] Building Fact Tables...")
    fact_pengambilan = build_fact_pengambilan_kelas(
        kelas_frs, frs, dim_mahasiswa, dim_kelas,
        dim_semester, dim_waktu, dim_status_pengambilan, matakuliah)

    fact_drop = build_fact_drop_kelas(
        kelas_frs, frs, dim_kelas, dim_semester, dim_status_drop)

    fact_rencana_studi = build_fact_rencana_studi(
        frs, kelas_frs, dim_mahasiswa, dim_kelas, dim_doswal,
        dim_semester, dim_waktu, dim_status_persetujuan, mahasiswa)

    fact_akses = build_fact_akses_frs(log_akses, frs, dim_semester)

    # Save fact tables
    save_parquet(fact_pengambilan,    "fact_pengambilan_kelas.parquet")
    save_parquet(fact_drop,           "fact_drop_kelas.parquet")
    save_parquet(fact_rencana_studi,  "fact_rencana_studi.parquet")
    save_parquet(fact_akses,          "fact_akses_frs.parquet")

    # ── Summary ───────────────────────────────
    end_time  = datetime.now()
    duration  = (end_time - start_time).total_seconds()
    mem_after = process.memory_info().rss
    mem_used  = (mem_after - mem_before) / (1024 * 1024)

    print("\n" + "-" * 60)
    print("  RINGKASAN GOLD LAYER:")
    print(f"    Dimensi    : {9} tabel")
    print(f"    Fakta      : {4} tabel")
    print(f"    Durasi ETL : {duration:.2f} detik")
    print(f"    Memori     : {mem_used:.2f} MB")
    print("  STATUS: Gold Layer SELESAI ✓")
    print("=" * 60)


if __name__ == "__main__":
    etl_gold()
