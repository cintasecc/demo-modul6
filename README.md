# Interactive AI Testing & Demo Lab — Modul 6

Dashboard Streamlit berisi 3 model:
- **Citra** — ResNet101 (rock / paper / scissors)
- **Teks** — BERT (negative / neutral / positive)
- **Tabular** — TabNet (Adult Income: <=50K / >50K)

## Cara menjalankan (di laptop Anda)

> Catatan: TensorFlow belum mendukung Python 3.12+, jadi pakai **Python 3.11**.
> Kalau `pdm` sudah dikenali global, awalan `python -m` boleh dihapus.

```powershell
# 1. Masuk ke folder ini
cd demo-modul6

# 2. Siapkan Python 3.11 (lewati kalau sudah ada)
python -m pdm python install 3.11
python -m pdm use 3.11

# 3. Install SEMUA dependency sekaligus (baca dari pyproject.toml)
python -m pdm install

# 4. Letakkan file model ke src/models/  (lihat src/models/LETAKKAN_MODEL_DI_SINI.txt)

# 5. Jalankan
python -m pdm run streamlit run src/app.py
```

Browser akan terbuka di http://localhost:8501

## Catatan
- Dependency besar (TensorFlow + PyTorch), total ~1.5–2 GB. Di-install sekali saja oleh `pdm install`.
- Tanpa file model, halaman tetap terbuka tapi menampilkan peringatan (app tidak crash),
  jadi Anda bisa cek tampilannya dulu sebelum model siap.
