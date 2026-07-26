from flask import Flask, redirect, request, render_template, url_for, session, flash, jsonify, send_from_directory
import numpy as np
import pandas as pd
import json
import pickle
import os
from functools import wraps
from datetime import datetime
import warnings

from clustering_pipeline import run_full_pipeline, K_OPTIMAL

# Mengabaikan warning agar output lebih bersih
warnings.filterwarnings('ignore')

DATASET_PATH = 'dataset.csv'

# =============================================
# INISIALISASI FLASK
# =============================================
app = Flask(__name__)
app.secret_key = "clustering-ipm-aceh-kmeans-kmedoids-2026"  # Untuk session management


@app.context_processor
def inject_current_year():
    return {'current_year': datetime.now().year}


# =============================================
# DECORATOR UNTUK LOGIN
# =============================================
def login_required(f):
    """Decorator untuk memastikan user sudah login sebelum mengakses halaman tertentu"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            flash('Silakan login untuk mengakses halaman ini', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


# =============================================
# HELPER FUNCTIONS - LOAD DATA DARI NOTEBOOK
# =============================================

def load_dataset_info():
    """Load informasi dataset IPM dari hasil notebook"""
    try:
        with open('flask_components/data/dataset_info.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_evaluasi_metode():
    """Load hasil evaluasi K-Means vs K-Medoids (Silhouette & Davies-Bouldin Index), keyed per metode"""
    try:
        with open('flask_components/results/evaluasi_metode.json', 'r', encoding='utf-8') as f:
            rows = json.load(f)
        return {row['Metode']: row for row in rows}
    except FileNotFoundError:
        return None


def load_elbow_silhouette():
    """Load hasil pencarian K optimal (elbow & silhouette, K=2..8)"""
    try:
        with open('flask_components/results/elbow_silhouette.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_evaluasi_per_tahun():
    """Load evaluasi Silhouette & Davies-Bouldin per tahun untuk K-Means & K-Medoids"""
    try:
        with open('flask_components/results/evaluasi_metode_per_tahun.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_hasil_clustering():
    """Load hasil clustering lengkap per wilayah/tahun"""
    try:
        with open('flask_components/data/hasil_clustering.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def check_data_availability():
    """Cek ketersediaan semua file hasil dari notebook"""
    required_files = {
        'dataset_info'     : 'flask_components/data/dataset_info.json',
        'hasil_clustering' : 'flask_components/data/hasil_clustering.json',
        'evaluasi_metode'  : 'flask_components/results/evaluasi_metode.json',
        'elbow_silhouette' : 'flask_components/results/elbow_silhouette.json',
        'kmeans_model'     : 'flask_components/models/kmeans_model.pkl',
        'kmedoids_medoids' : 'flask_components/models/kmedoids_medoids.pkl',
        'label_maps'       : 'flask_components/models/label_maps.pkl',
        'scaler'           : 'flask_components/models/scaler.pkl',
    }

    status = {}
    available_count = 0
    for key, path in required_files.items():
        exists = os.path.exists(path)
        status[key] = exists
        if exists:
            available_count += 1

    return {
        'files'       : status,
        'available'   : available_count,
        'total'       : len(required_files),
        'is_complete' : available_count == len(required_files),
        'percentage'  : round(available_count / len(required_files) * 100)
    }


def load_wilayah_list():
    """Daftar kabupaten/kota (kode + nama) untuk dropdown form Tambah Data"""
    try:
        df = pd.read_csv(DATASET_PATH)
        wilayah = df[['bps_kode_kabupaten_kota', 'bps_nama_kabupaten_kota']].drop_duplicates()
        wilayah = wilayah.sort_values('bps_nama_kabupaten_kota')
        return wilayah.to_dict('records')
    except FileNotFoundError:
        return []


def load_prediction_pipeline():
    """Load komponen yang dibutuhkan untuk memprediksi cluster wilayah/data baru"""
    try:
        with open('flask_components/models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('flask_components/models/kmeans_model.pkl', 'rb') as f:
            kmeans_model = pickle.load(f)
        with open('flask_components/models/kmedoids_medoids.pkl', 'rb') as f:
            kmedoids_data = pickle.load(f)
        with open('flask_components/models/label_maps.pkl', 'rb') as f:
            label_maps = pickle.load(f)
        return {
            'scaler'             : scaler,
            'kmeans_model'       : kmeans_model,
            'medoid_coords'      : kmedoids_data['medoid_coords'],
            'label_map_kmeans'   : label_maps['kmeans'],
            'label_map_kmedoids' : label_maps['kmedoids'],
        }
    except FileNotFoundError:
        return None


def cluster_aggregate(hasil_clustering, kolom_cluster):
    """Hitung jumlah anggota & rata-rata IPM komposit per label cluster (seluruh tahun)"""
    if not hasil_clustering:
        return None
    df = pd.DataFrame(hasil_clustering)
    agg = df.groupby(kolom_cluster)['ipm_komposit'].agg(['count', 'mean'])
    return {
        label: {'jumlah': int(row['count']), 'rata_rata': round(float(row['mean']), 2)}
        for label, row in agg.iterrows()
    }


def latest_cluster_summary(hasil_clustering):
    """Hitung jumlah wilayah per label cluster (K-Means & K-Medoids) untuk tahun terakhir"""
    if not hasil_clustering:
        return None
    tahun_terakhir = max(row['tahun'] for row in hasil_clustering)
    rows_tahun = [row for row in hasil_clustering if row['tahun'] == tahun_terakhir]
    summary = {'tahun': tahun_terakhir, 'kmeans': {}, 'kmedoids': {}}
    for row in rows_tahun:
        summary['kmeans'][row['cluster_kmeans']] = summary['kmeans'].get(row['cluster_kmeans'], 0) + 1
        summary['kmedoids'][row['cluster_kmedoids']] = summary['kmedoids'].get(row['cluster_kmedoids'], 0) + 1
    return summary


# =============================================
# ROUTES (HALAMAN)
# =============================================

@app.route('/')
def homepage():
    """Halaman depan publik"""
    return render_template('index.html')


@app.route('/admin/login', methods=['GET', 'POST'])
def login():
    """Halaman login admin"""
    if 'username' in session:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if username == 'admin' and password == 'admin123':
            session['username'] = username
            flash(f'Selamat datang, {username}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Username atau Password salah.', 'danger')

    return render_template('admin/login.html')


@app.route('/logout')
def logout():
    """Logout user"""
    session.clear()
    flash('Anda telah logout.', 'info')
    return redirect(url_for('homepage'))


@app.route('/dashboard')
@login_required
def dashboard():
    """Halaman utama dashboard dengan ringkasan hasil clustering"""
    try:
        dataset_info     = load_dataset_info()
        evaluasi         = load_evaluasi_metode()
        elbow_data        = load_elbow_silhouette()
        hasil_clustering  = load_hasil_clustering()
        data_status       = check_data_availability()
        cluster_summary   = latest_cluster_summary(hasil_clustering)
        tahun_list        = sorted({row['tahun'] for row in hasil_clustering}) if hasil_clustering else []

        if dataset_info is None:
            dataset_info = {'total_rows': '-', 'periode': '-', 'jumlah_wilayah': '-', 'baris_dikoreksi': '-'}

        best_method = '-'
        if evaluasi:
            best_method = max(evaluasi, key=lambda m: evaluasi[m]['Silhouette Coefficient'])

        return render_template('dashboard/index.html',
                             dataset_info=dataset_info,
                             evaluasi=evaluasi,
                             elbow_data=elbow_data,
                             cluster_summary=cluster_summary,
                             tahun_list=tahun_list,
                             best_method=best_method,
                             data_status=data_status)

    except Exception as e:
        flash(f'Error loading dashboard: {str(e)}', 'danger')
        return render_template('dashboard/index.html', data_status=check_data_availability())


@app.route('/tentang')
def tentang():
    """Halaman tentang penelitian"""
    evaluasi = load_evaluasi_metode()
    best_method = '-'
    if evaluasi:
        best_method = max(evaluasi, key=lambda m: evaluasi[m]['Silhouette Coefficient'])

    return render_template('tentang/index.html',
        dataset_info=load_dataset_info(),
        evaluasi=evaluasi,
        best_method=best_method,
    )


@app.route('/dataset')
@login_required
def dataset():
    """Halaman untuk melihat dataset IPM historis"""
    try:
        df = pd.read_csv('flask_components/data/sorted_dataset.csv')
        datasets = df.to_dict('records')
        ipm_stats = {
            'min'  : float(df['ipm_komposit'].min()),
            'max'  : float(df['ipm_komposit'].max()),
            'mean' : float(df['ipm_komposit'].mean()),
            'std'  : float(df['ipm_komposit'].std()),
        }
        rows_per_tahun = df['tahun'].value_counts().sort_index().to_dict()
        sumber_counts = df['sumber_ipm'].value_counts().to_dict()
    except Exception:
        datasets = None
        ipm_stats = None
        rows_per_tahun = None
        sumber_counts = None

    return render_template('dataset/index.html',
                         datasets=datasets,
                         dataset_info=load_dataset_info(),
                         ipm_stats=ipm_stats,
                         rows_per_tahun=rows_per_tahun,
                         sumber_counts=sumber_counts,
                         wilayah_list=load_wilayah_list())


@app.route('/dataset/tambah', methods=['POST'])
@login_required
def tambah_dataset():
    """Tambah baris data IPM baru lalu jalankan ulang seluruh pipeline clustering"""
    try:
        bps_kode    = int(request.form.get('bps_kode_kabupaten_kota'))
        bps_nama    = request.form.get('bps_nama_kabupaten_kota', '').strip()
        tahun       = int(request.form.get('tahun'))
        uhh         = float(request.form.get('uhh'))
        hls         = float(request.form.get('hls'))
        rls         = float(request.form.get('rls'))
        pengeluaran = float(request.form.get('pengeluaran_ribu_rp'))
        ipm_komposit = float(request.form.get('ipm_komposit'))
        sumber_ipm  = request.form.get('sumber_ipm') or 'Dihitung (formula tervalidasi)'
        pengeluaran_dikoreksi = request.form.get('pengeluaran_dikoreksi') == 'on'

        if not bps_nama:
            raise ValueError('Nama wilayah kosong')
    except (TypeError, ValueError):
        flash('Input tidak valid. Pastikan semua kolom terisi dengan benar (angka untuk UHH, HLS, RLS, Pengeluaran, dan IPM Komposit).', 'danger')
        return redirect(url_for('dataset'))

    df = pd.read_csv(DATASET_PATH)

    duplikat = df[(df['bps_kode_kabupaten_kota'] == bps_kode) & (df['tahun'] == tahun)]
    if not duplikat.empty:
        flash(f'Data {bps_nama} tahun {tahun} sudah ada di dataset. Hapus/ubah data lama terlebih dahulu jika ingin memperbarui.', 'warning')
        return redirect(url_for('dataset'))

    baris_baru = {
        'bps_kode_kabupaten_kota' : bps_kode,
        'bps_nama_kabupaten_kota' : bps_nama,
        'tahun'                   : tahun,
        'hls'                     : hls,
        'pengeluaran_ribu_rp'     : pengeluaran,
        'rls'                     : rls,
        'uhh'                     : uhh,
        'pengeluaran_dikoreksi'   : pengeluaran_dikoreksi,
        'ipm_komposit'            : ipm_komposit,
        'sumber_ipm'              : sumber_ipm,
    }
    df = pd.concat([df, pd.DataFrame([baris_baru])[df.columns]], ignore_index=True)
    df.to_csv(DATASET_PATH, index=False)

    try:
        run_full_pipeline(dataset_path=DATASET_PATH)
        flash(f'Data {bps_nama} tahun {tahun} berhasil ditambahkan. Clustering K-Means & K-Medoids telah diperbarui otomatis.', 'success')
    except Exception as e:
        flash(f'Data tersimpan, tetapi proses re-clustering gagal: {str(e)}', 'danger')

    return redirect(url_for('dataset'))


@app.route('/dataset/edit', methods=['POST'])
@login_required
def edit_dataset():
    """Edit baris data IPM yang sudah ada lalu jalankan ulang seluruh pipeline clustering"""
    try:
        kode_asli   = int(request.form.get('kode_asli'))
        tahun_asli  = int(request.form.get('tahun_asli'))

        bps_kode    = int(request.form.get('bps_kode_kabupaten_kota'))
        bps_nama    = request.form.get('bps_nama_kabupaten_kota', '').strip()
        tahun       = int(request.form.get('tahun'))
        uhh         = float(request.form.get('uhh'))
        hls         = float(request.form.get('hls'))
        rls         = float(request.form.get('rls'))
        pengeluaran = float(request.form.get('pengeluaran_ribu_rp'))
        ipm_komposit = float(request.form.get('ipm_komposit'))
        sumber_ipm  = request.form.get('sumber_ipm') or 'Dihitung (formula tervalidasi)'
        pengeluaran_dikoreksi = request.form.get('pengeluaran_dikoreksi') == 'on'

        if not bps_nama:
            raise ValueError('Nama wilayah kosong')
    except (TypeError, ValueError):
        flash('Input tidak valid. Pastikan semua kolom terisi dengan benar (angka untuk UHH, HLS, RLS, Pengeluaran, dan IPM Komposit).', 'danger')
        return redirect(url_for('dataset'))

    df = pd.read_csv(DATASET_PATH)
    mask_asli = (df['bps_kode_kabupaten_kota'] == kode_asli) & (df['tahun'] == tahun_asli)
    if not mask_asli.any():
        flash('Data yang ingin diedit tidak ditemukan (mungkin sudah diubah/dihapus).', 'warning')
        return redirect(url_for('dataset'))

    if (bps_kode, tahun) != (kode_asli, tahun_asli):
        duplikat = df[(df['bps_kode_kabupaten_kota'] == bps_kode) & (df['tahun'] == tahun) & ~mask_asli]
        if not duplikat.empty:
            flash(f'Data {bps_nama} tahun {tahun} sudah ada di dataset.', 'warning')
            return redirect(url_for('dataset'))

    idx = df.index[mask_asli][0]
    df.loc[idx, ['bps_kode_kabupaten_kota', 'bps_nama_kabupaten_kota', 'tahun', 'hls',
                 'pengeluaran_ribu_rp', 'rls', 'uhh', 'pengeluaran_dikoreksi', 'ipm_komposit', 'sumber_ipm']] = [
        bps_kode, bps_nama, tahun, hls, pengeluaran, rls, uhh, pengeluaran_dikoreksi, ipm_komposit, sumber_ipm
    ]
    df.to_csv(DATASET_PATH, index=False)

    try:
        run_full_pipeline(dataset_path=DATASET_PATH)
        flash(f'Data {bps_nama} tahun {tahun} berhasil diperbarui. Clustering telah diperbarui otomatis.', 'success')
    except Exception as e:
        flash(f'Data tersimpan, tetapi proses re-clustering gagal: {str(e)}', 'danger')

    return redirect(url_for('dataset'))


@app.route('/dataset/hapus', methods=['POST'])
@login_required
def hapus_dataset():
    """Hapus baris data IPM lalu jalankan ulang seluruh pipeline clustering"""
    try:
        bps_kode = int(request.form.get('bps_kode_kabupaten_kota'))
        tahun    = int(request.form.get('tahun'))
    except (TypeError, ValueError):
        flash('Data yang ingin dihapus tidak valid.', 'danger')
        return redirect(url_for('dataset'))

    df = pd.read_csv(DATASET_PATH)
    mask = (df['bps_kode_kabupaten_kota'] == bps_kode) & (df['tahun'] == tahun)
    if not mask.any():
        flash('Data yang ingin dihapus tidak ditemukan (mungkin sudah dihapus sebelumnya).', 'warning')
        return redirect(url_for('dataset'))

    if len(df) - int(mask.sum()) < K_OPTIMAL:
        flash(f'Data tidak bisa dihapus. Minimal harus tersisa {K_OPTIMAL} baris data agar clustering tetap bisa dijalankan.', 'danger')
        return redirect(url_for('dataset'))

    bps_nama = df.loc[mask, 'bps_nama_kabupaten_kota'].iloc[0]
    df = df[~mask]
    df.to_csv(DATASET_PATH, index=False)

    try:
        run_full_pipeline(dataset_path=DATASET_PATH)
        flash(f'Data {bps_nama} tahun {tahun} berhasil dihapus. Clustering telah diperbarui otomatis.', 'success')
    except Exception as e:
        flash(f'Data dihapus, tetapi proses re-clustering gagal: {str(e)}', 'danger')

    return redirect(url_for('dataset'))


@app.route('/hasil-analisis')
@login_required
def hasil_analisis():
    """Halaman hasil analisis dan evaluasi clustering"""
    hasil_clustering = load_hasil_clustering()
    tahun_list = sorted({row['tahun'] for row in hasil_clustering}) if hasil_clustering else []

    return render_template('hasil-analisis/index.html',
        dataset_info       = load_dataset_info(),
        evaluasi           = load_evaluasi_metode(),
        evaluasi_per_tahun = load_evaluasi_per_tahun(),
        elbow_data         = load_elbow_silhouette(),
        hasil_clustering   = hasil_clustering,
        tahun_list         = tahun_list,
        kmeans_agg         = cluster_aggregate(hasil_clustering, 'cluster_kmeans'),
        kmedoids_agg       = cluster_aggregate(hasil_clustering, 'cluster_kmedoids'),
        data_status        = check_data_availability(),
    )


@app.route('/prediksi-cluster', methods=['GET', 'POST'])
@login_required
def prediksi_cluster():
    """Halaman untuk memprediksi cluster IPM sebuah wilayah/data baru"""
    result = None
    error_msg = None
    form_values = {'uhh': '', 'hls': '', 'rls': '', 'pengeluaran_ribu_rp': ''}

    pipeline = load_prediction_pipeline()
    data_ready = pipeline is not None

    # Rata-rata indikator per label cluster, dipakai sebagai tombol contoh wilayah
    hasil_clustering = load_hasil_clustering()
    cluster_presets = {}
    if hasil_clustering:
        df = pd.DataFrame(hasil_clustering)
        for label, group in df.groupby('cluster_kmeans'):
            cluster_presets[label] = {
                'uhh'                 : round(float(group['uhh'].mean()), 2),
                'hls'                 : round(float(group['hls'].mean()), 2),
                'rls'                 : round(float(group['rls'].mean()), 2),
                'pengeluaran_ribu_rp' : round(float(group['pengeluaran_ribu_rp'].mean()), 0),
            }

    if request.method == 'POST':
        try:
            uhh         = float(request.form.get('uhh'))
            hls         = float(request.form.get('hls'))
            rls         = float(request.form.get('rls'))
            pengeluaran = float(request.form.get('pengeluaran_ribu_rp'))
            form_values = {'uhh': uhh, 'hls': hls, 'rls': rls, 'pengeluaran_ribu_rp': pengeluaran}

            if not data_ready:
                error_msg = 'Model belum tersedia. Jalankan notebook train.ipynb terlebih dahulu.'
            else:
                x = np.array([[uhh, hls, rls, pengeluaran]])
                x_scaled = pipeline['scaler'].transform(x)

                cl_kmeans_raw = int(pipeline['kmeans_model'].predict(x_scaled)[0])
                dist_medoid = np.linalg.norm(pipeline['medoid_coords'] - x_scaled, axis=1)
                cl_kmedoids_raw = int(np.argmin(dist_medoid))

                result = {
                    'cluster_kmeans'   : pipeline['label_map_kmeans'].get(cl_kmeans_raw, cl_kmeans_raw),
                    'cluster_kmedoids' : pipeline['label_map_kmedoids'].get(cl_kmedoids_raw, cl_kmedoids_raw),
                    'input'            : form_values,
                }

        except (TypeError, ValueError):
            error_msg = 'Input tidak valid. Pastikan semua nilai berupa angka.'
        except Exception as e:
            error_msg = f'Error saat prediksi: {str(e)}'
            print(f"Prediction Error Detail: {str(e)}")

    return render_template('prediksi/index.html',
        result=result,
        error_msg=error_msg,
        form_values=form_values,
        data_ready=data_ready,
        cluster_presets=cluster_presets,
    )


@app.route('/visualizations/<path:filename>')
@login_required
def serve_visualization(filename):
    """Serve file visualisasi Plotly/Folium (HTML)"""
    viz_dir = os.path.join(os.getcwd(), 'flask_components', 'visualizations')
    return send_from_directory(viz_dir, filename)


# =============================================
# JALANKAN APLIKASI
# =============================================
if __name__ == '__main__':
    print("=" * 65)
    print("   Clustering Wilayah Berdasarkan IPM Provinsi Aceh")
    print("   K-Means & K-Medoids Berbasis Sistem Informasi Geografis (SIG)")
    print("   Peneliti : ZULFAJRI (200170272)")
    print("=" * 65)

    status = check_data_availability()
    print(f"[Data] Notebook: {status['available']}/{status['total']} file tersedia")

    if not status['is_complete']:
        missing = [k for k, v in status['files'].items() if not v]
        print(f"[!] File yang belum ada: {missing}")
        print("    -> Jalankan notebook train.ipynb terlebih dahulu!")

    print("\n[*] Starting Flask di http://127.0.0.1:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
