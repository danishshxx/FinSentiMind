# FinSentiMind MVP 001 — Runbook Terminal Riset Lokal

Dokumen ini menjelaskan cara menjalankan, memakai, dan memverifikasi terminal
FinSentiMind MVP 001. Terminal ini adalah aplikasi **read-only** di atas dataset
riset lokal hasil pipeline TASK 102–106.

Prinsip utama:

- Tidak ada data pasar live.
- Tidak ada prediksi, rekomendasi trading, atau target harga.
- Tidak ada sentimen atau indikator yang dikarang.
- Watchlist disimpan di browser, bukan di server.

---

## 1. Ringkasan Produk

| Bagian | Status | Keterangan |
|---|---|---|
| Market Overview | Ada | Snapshot sesi terakhir, breadth, top gainers/losers, most active |
| Market Monitor | Ada | Equal-weight index, volume, market intelligence, regime, sector |
| Instrument metadata | Ada | Master IDX30 auditabel; field hilang tetap null |
| Quant features | Ada | Fitur v1 deterministik dan leakage-safe |
| Market intelligence | Ada | Breadth, cross-section, volatility, regime, macro adapter |
| ML research | Research only | Walk-forward, baseline, status NOT_VALIDATED |
| Stock Explorer | Ada | 30 ticker, pencarian, sorting, sector, watchlist |
| Historical OHLCV Chart | Ada | Candlestick + volume, rentang 1M/3M/6M/1Y/All |
| Watchlist | Ada | Disimpan di `localStorage` browser |
| Data Health | Ada | Memakai ulang validator TASK 106 + panel Data Readiness (TASK 123) |
| Safe dataset refresh | Ada | Staging, validasi, generation berversi, rollback |
| Local EOD acquisition | Ada | `python -m ml.acquisition.generation` (tanpa Supabase) |
| Read-only API | Ada | FastAPI di bawah `/api` |
| Frontend/backend integration | Ada | Frontend statis disajikan oleh FastAPI |

Dataset saat ini:

- 30 ticker (universe IDX30 pada dataset riset).
- 14.405 baris OHLCV + fitur sentimen.
- 482 sesi trading di dataset.
- Periode data: `2024-10-07` sampai `2026-10-09`.
- 8 baris memiliki berita tertaut (`news_count > 0`).
- `ml/data/` di-ignore oleh Git; artefak harus dibuat oleh pipeline lokal.

---

## 2. Keputusan Teknis (Bahasa Sederhana)

1. **Backend membaca Parquet lokal, bukan database live.**
   Tujuannya agar terminal menampilkan angka yang benar-benar ada di dataset
   riset, tanpa mengarang data baru. API hanya membaca file, tidak menulis.

2. **Satu server untuk API dan frontend.**
   FastAPI menyajikan endpoint `/api` dan file frontend dari folder `frontend/`.
   Tidak perlu Node.js, build step, atau server frontend terpisah.

3. **Frontend memakai HTML, CSS, dan JavaScript biasa.**
   Tidak ada framework berat. Chart dibuat dengan SVG sendiri agar tetap
   berjalan offline dan tidak menarik library dari CDN.

4. **Validator TASK 106 dipakai ulang.**
   Data Health tidak membuat aturan validasi baru. Endpoint memanggil
   `ml/validation/validate_dataset.py`, lalu merapikan hasilnya menjadi JSON.

5. **Watchlist disimpan di browser.**
   Backend tetap read-only. Watchlist tidak masuk server dan tidak perlu login.
   Konsekuensinya, watchlist hanya ada di browser yang dipakai.

6. **Sentimen kosong tetap NULL.**
   Hari tanpa berita tidak diisi nilai nol. Ini mengikuti prinsip pipeline:
   "no-news is not neutral sentiment". Karena itu cakupan sentimen terlihat
   sangat rendah dan ditampilkan sebagai WARN, bukan disamarkan.

7. **Tidak ada indikator teknikal tambahan di MVP.**
   Chart hanya menampilkan OHLCV dan volume aktual. SMA/RSI/EMA tidak dihitung
   karena belum ada di dataset dan tidak boleh difabrikasi.

8. **High/low memakai 252 sesi, bukan label "52 minggu" yang longgar.**
   UI menulis "High 252 sesi" dan "Low 252 sesi" agar sesuai dengan jumlah baris
   historis yang benar-benar dihitung.

---

## 3. Prasyarat

- Windows PowerShell (contoh di dokumen ini).
- Python 3.12 (sesuai environment proyek).
- File dataset lokal:
  - `ml/data/base_dataset.parquet`
  - `ml/data/prices_clean.parquet`
  - `ml/data/daily_sentiment.parquet`
  - `ml/data/trading_calendar.parquet`
- `.env` **tidak diperlukan** untuk menjalankan terminal. `.env` hanya dipakai
  oleh pipeline/scraper yang membutuhkan Supabase atau sumber berita.

---

## 4. Instalasi

Dari root repository:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Jika PowerShell menolak aktivasi virtual environment:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Alternatif tanpa aktivasi:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 5. Menjalankan Aplikasi

```powershell
python -m uvicorn app.main:app --reload --port 8000
```

Buka:

- Terminal: <http://127.0.0.1:8000>
- Dokumentasi API: <http://127.0.0.1:8000/docs>
- Liveness: <http://127.0.0.1:8000/api/health>

Frontend dan backend berjalan di port yang sama, jadi tidak ada konfigurasi CORS
atau URL API terpisah.

### Memakai dataset dari folder lain

```powershell
$env:FINSENTIMIND_DATA_DIR = "D:\path\ke\dataset"
python -m uvicorn app.main:app --port 8000
```

Jika dataset tidak ditemukan, terminal menampilkan pesan error dan endpoint data
mengembalikan HTTP 503.

---

## 6. Halaman Terminal

### Market Overview

- Snapshot tanggal terakhir.
- Jumlah ticker dan sesi.
- Rata-rata return 1D equal-weight (bukan IHSG).
- Jumlah naik/turun/stagnan.
- Top gainers (hanya return positif) dan top losers (hanya return negatif).
- Most active berdasarkan volume.
- Cakupan sentimen dan peringatan bahwa NULL bukan netral.
- Banner dan pill umur dataset agar snapshot historis terlihat jelas.

### Market Monitor ? Market Intelligence

- Regime dengan metodologi percentile historis.
- Cross-section median/P10/P90 dan breadth.
- Volatility 20 sesi annualized dan volume activity.
- Sector performance dari metadata TASK 108.
- Macro context: default unavailable; tidak ada dummy value.

### Market Monitor

- Equal-weight index universe, bukan IHSG.
- Volume total universe per sesi.
- Rentang 1M/3M/6M/1Y/All.
- Tabel performa seluruh ticker untuk rentang terpilih.
- Index dan return dihitung dari endpoint OHLCV yang sudah ada; tidak ada
  endpoint backend baru dan tidak ada data live.

### Command Palette

- Tekan `Ctrl+K` (atau klik kolom search di command bar).
- Cari ticker atau lompat ke lima halaman terminal.
- Navigasi dengan panah atas/bawah, pilih dengan Enter, tutup dengan Escape.

### Stock Explorer

- Pencarian ticker.
- Sorting berdasarkan ticker, close, return 1D, volume, news, sentimen, sesi.
- Kolom Sector dari metadata terverifikasi.
- Tombol Watch per ticker.
- Klik ticker untuk membuka detail.

### Detail Saham

- Close, return 1D, volume, jumlah berita.
- High/low 252 sesi, average volume 20 sesi.
- Perubahan 5 dan 20 sesi.
- Coverage sesi terhadap trading calendar.
- Chart candlestick + volume dengan rentang 1M/3M/6M/1Y/All.
- Riwayat sentimen hanya untuk hari yang punya berita.
- Metadata company/sector/subsector/listing dengan status completeness.
- Quant Features v1 yang sudah divalidasi secara numerik.
- Lima sesi terakhir.

Deep link untuk membuka detail langsung:

```text
http://127.0.0.1:8000/?ticker=BBCA#explorer
```

### Watchlist

- Tambah/hapus ticker dari Explorer atau detail.
- Disimpan di `localStorage` dengan key `fsm.watchlist.v1`.
- Tombol "Clear all" menghapus semua ticker di browser tersebut.
- Ringkasan watchlist (jumlah, rata-rata return, breadth, berita) dihitung dari
  snapshot API, bukan data tambahan.
- Tidak ada request tulis ke backend.

### Data Health

- Status struktural dari validator TASK 106.
- Jumlah PASS/WARN/INFO/FAIL.
- Umur dataset dan threshold freshness.
- Daftar file sumber, ukuran, dan waktu modifikasi.
- Tabel seluruh check, bisa difilter per severity.

---

## 7. Read-only API

Semua endpoint berada di `/api`.

| Method | Path | Fungsi |
|---|---|---|
| GET | `/api/health` | Liveness API + ketersediaan dataset |
| GET | `/api/meta` | Metadata, provenance, jumlah baris/ticker |
| GET | `/api/market/overview` | Snapshot sesi terakhir |
| GET | `/api/stocks` | Daftar saham; filter `search`, `tickers`, `sort`, `order` |
| GET | `/api/stocks/{ticker}` | Detail saham + statistik + kualitas data |
| GET | `/api/stocks/{ticker}/ohlcv` | OHLCV historis; filter `start`, `end`, `limit` |
| GET | `/api/instruments` | Master metadata instrumen + provenance |
| GET | `/api/instruments/{ticker}` | Metadata satu instrumen |
| GET | `/api/market/intelligence` | Breadth, regime, sector, macro context |
| GET | `/api/research/latest` | Report riset ML; research-only |
| GET | `/api/research/notes/{ticker}` | Catatan riset owner |
| GET | `/api/data/health` | Laporan validator; filter `freshness_days` |
| GET | `/api/capabilities` | Status modul/provider |
| GET | `/api/fundamentals/{ticker}` | Metrik fundamental + optional DCF |
| GET | `/api/capital-flow/market` | Flow pasar |
| GET | `/api/capital-flow/{ticker}` | Flow per saham |
| GET | `/api/portfolio` | Daftar portfolio personal/model |
| GET | `/api/portfolio/{id}` | Holdings + TWR/XIRR |
| GET | `/api/risk/lab` | Optimasi + risiko + Monte Carlo |
| GET | `/api/macro` | Cross-asset context |

Contoh:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/api/market/overview"
Invoke-RestMethod "http://127.0.0.1:8000/api/stocks?sort=return_1d&order=desc"
Invoke-RestMethod "http://127.0.0.1:8000/api/stocks/BBCA"
Invoke-RestMethod "http://127.0.0.1:8000/api/stocks/BBCA/ohlcv?limit=120"
Invoke-RestMethod "http://127.0.0.1:8000/api/data/health"
```

Tidak ada endpoint POST/PUT/PATCH/DELETE untuk data pasar. Upaya menulis ke
endpoint data akan menghasilkan HTTP 405.

---

## 8. Refresh Dataset yang Aman

Workflow produksi TASK 107 memakai staging dan generation berversi. Detail
lengkap ada di `docs/refresh-workflow.md`.

```powershell
# Full refresh + publish (butuh kredensial Supabase dan provider)
python -m ml.preprocessing.refresh_pipeline

# Validasi mode tanpa menulis provider / tanpa publish
python -m ml.preprocessing.refresh_pipeline --dry-run

# Validasi dataset aktif saja
python -m ml.preprocessing.refresh_pipeline --validate-only

# Inspeksi dan rollback generation
python -m ml.preprocessing.refresh_pipeline --list-generations
python -m ml.preprocessing.refresh_pipeline --rollback <run_id>
```

Perilaku penting:

- Dataset aktif tidak berubah sampai semua stage dan validasi TASK 106 lulus.
- Artefak ditulis ke `ml/data/staging/<run_id>/`, lalu dipindahkan ke
  `ml/data/generations/<run_id>/`.
- `ml/data/active.json` adalah pointer tunggal yang diganti secara atomik.
- Generation lama tetap tersedia untuk rollback.
- `refreshed_at` adalah waktu publish; `data_as_of` adalah tanggal pasar
  terakhir. Keduanya berbeda dan tidak boleh dicampur.
- Report mesin: `ml/reports/refresh_<run_id>.json`, `refresh_latest.json`,
  `refresh_last_success.json`.
- Exit code: `0` sukses, `1` gagal, `2` config error, `3` lock, `4` publish
  gagal.
- Restart uvicorn setelah publish agar terminal memuat generation baru.

Legacy `python -m ml.preprocessing.refresh_all` tidak lagi menjadi jalur
publishing yang aman; tetap ada hanya untuk kompatibilitas.

## 9. Menjalankan Validator Secara Manual

Validator dataset:

```powershell
python -m ml.validation.validate_dataset
```

Metadata instrumen:

```powershell
python -m ml.metadata.master
```

Quant features:

```powershell
python -m ml.features.quant
```

ML research:

```powershell
python -m ml.research.ml_pipeline
```

Fundamental manual import dan quality:

```powershell
python -m ml.fundamentals.ingestion --type statements --input statements.csv
python -m ml.fundamentals.quality
```

Capital flow manual import:

```powershell
python -m ml.capital_flow.ingestion --input flows.csv
```

Macro manual import:

```powershell
python -m ml.macro.ingestion --input macro.csv
```

Research notes dan portfolio ledger:

```powershell
python -m ml.workspace.notes --input notes.csv
```

Backup/verifikasi:

```powershell
python -m ml.ops.backup
python -m ml.ops.backup --verify D:\backups\finsentimind.zip
```

Data Health memakai validator yang sama. Laporan Markdown ditulis ke `ml/reports/dataset_validation_<timestamp>.md`.

Pilihan lain:

```powershell
python -m ml.validation.validate_dataset --no-save
python -m ml.validation.validate_dataset --freshness-threshold-days 30
```

Catatan: endpoint Data Health menghitung freshness terhadap `date.today()`.
Karena itu dataset lama akan selalu memunculkan WARN freshness, walaupun status
strukturalnya PASS.

---

## 10. Testing

Jalankan seluruh test:

```powershell
python -m pytest -q
```

Hasil verifikasi TASK 107–121:

- `501 passed`, 5 warning Pydantic lama yang sudah ada sebelumnya.
- Test mencakup refresh staging/publish/rollback, pending news, calendar audit,
  volume audit, fundamentals/valuation, capital flow, portfolio FIFO/TWR/XIRR,
  Markowitz/risk/Monte Carlo, macro, notes, backup, API, dan frontend.
- Test frontend statis memastikan `index.html`, `app.js`, dan `styles.css`
  disajikan dengan benar, termasuk Market Monitor dan command palette.

Verifikasi browser manual (Chrome headless + CDP) yang dilakukan:

- Market Overview terisi nilai aktual, bukan placeholder.
- Market Monitor memuat 30 seri OHLCV dari API yang sudah ada, index
  equal-weight dan volume tampil, rentang 1M/6M berubah.
- Command palette `Ctrl+K` bisa mencari `BBCA` dan membuka detail.
- Watchlist bisa menambah/menghapus dan bertahan setelah reload.
- Pencarian dan sorting Stock Explorer bekerja.
- Chart detail tampil, jumlah candle sesuai rentang, dan tombol 1M/3M/6M/1Y/All
  bekerja.
- Data Health menampilkan status validator dan filter WARN bekerja.
- Company Research, Capital Flow, Portfolio, Quant Risk Lab, Macro Context, dan
  Research Reports merender explicit unavailable/available state.
- Layout desktop 1600px, tablet 1024px, dan mobile 390px tidak mengalami
  horizontal overflow halaman.
- Tidak ada error JavaScript di console browser.
- Screenshot akhir: `docs/screenshots/final-product-acceptance/`.

Verifikasi TASK 107:

- `python -m ml.preprocessing.refresh_pipeline --validate-only` dijalankan pada
  dataset lokal aktif dan lulus.
- `--list-generations` mengembalikan daftar generation yang tersedia.
- Full refresh dengan provider eksternal tidak dijalankan otomatis dari test
  suite; workflow diuji dengan handler mock di temporary directory.

### Screenshot

Screenshot hasil verifikasi disimpan di `docs/screenshots/task-112/`:

1. `01-market-overview.png`
2. `02-market-monitor.png`
3. `03-stock-explorer.png`
4. `04-stock-detail.png`
5. `05-watchlist.png`
6. `06-data-health.png`
7. `07-command-palette.png`
8. `08-responsive-mobile.png`
9. `09-responsive-tablet.png`

---

## 11. Troubleshooting

| Gejala | Penyebab | Solusi |
|---|---|---|
| `ModuleNotFoundError: uvicorn` | Dependency belum terpasang | `pip install -r requirements.txt` |
| HTTP 503 di endpoint data | File Parquet tidak ada | Jalankan pipeline TASK 102–106 atau set `FINSENTIMIND_DATA_DIR` |
| Port 8000 dipakai | Proses lain berjalan | `python -m uvicorn app.main:app --port 8010` |
| Data Health WARN freshness | Dataset lebih tua dari threshold | Refresh pipeline; WARN bukan kegagalan struktur |
| Cakupan sentimen 0,0555% | Hanya 8 baris punya berita | Batasan dataset; jangan isi nol secara manual |
| Watchlist hilang | localStorage dibersihkan / browser lain | Tambahkan ulang; watchlist memang client-side |

---

## 12. Batasan MVP

- Universe hanya 30 ticker yang ada di dataset, bukan seluruh bursa.
- Data berhenti di `2026-10-09`; terminal tidak melakukan refresh live.
- Tidak ada profil perusahaan, sektor, fundamental, atau berita mentah di UI.
- Tidak ada prediksi ML, target harga, atau rekomendasi.
- Tidak ada indikator teknikal yang belum dihitung pipeline.
- Sentimen sangat sparse dan tidak boleh diinterpretasikan sebagai cakupan pasar.
- Watchlist tidak tersinkron antar browser/perangkat.
- Tidak ada autentikasi atau multi-user.
- Chart adalah visualisasi OHLCV, bukan alat backtest.

---

## 13. Catatan Git

- Fitur MVP berada di branch `feat/mvp-001-terminal`.
- Jangan merge ke `main` tanpa persetujuan project owner.
- `ml/data/` dan `.env` tidak boleh di-commit.
- Commit hanya file yang relevan dengan milestone MVP.
