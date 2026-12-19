"""
Pipeline clustering IPM Provinsi Aceh (K-Means & K-Medoids).

Modul ini adalah versi reusable dari train.ipynb, dipanggil oleh app.py
setiap kali ada data baru ditambahkan lewat halaman Dataset, supaya semua
model/hasil clustering ikut ter-update otomatis (tanpa perlu buka Jupyter).
"""
import json
import os
import pickle

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FITUR = ['uhh', 'hls', 'rls', 'pengeluaran_ribu_rp']
K_OPTIMAL = 3  # kompromi: K=2 silhouette tertinggi tapi kurang informatif; K=3 selaras Rendah/Sedang/Tinggi
WARNA_CLUSTER = {'Rendah': '#1a9850', 'Sedang': '#fee08b', 'Tinggi': '#d73027', 'Sangat Tinggi': '#a50026'}


def kmedoids_pam(X, k, random_state=42, max_iter=100):
    rng = np.random.RandomState(random_state)
    n = X.shape[0]
    medoid_idx = rng.choice(n, k, replace=False)

    def total_cost(medoid_idx):
        D = np.linalg.norm(X[:, None, :] - X[medoid_idx][None, :, :], axis=2)
        labels = np.argmin(D, axis=1)
        return D[np.arange(n), labels].sum(), labels, D

    cost, labels, D = total_cost(medoid_idx)
    for _ in range(max_iter):
        improved = False
        for mi in range(k):
            for cand in [i for i in range(n) if i not in medoid_idx]:
                new_idx = medoid_idx.copy()
                new_idx[mi] = cand
                nc, nl, nD = total_cost(new_idx)
                if nc < cost:
                    medoid_idx, cost, labels, D = new_idx, nc, nl, nD
                    improved = True
        if not improved:
            break
    return labels, medoid_idx, cost


def _safe_score(func, X, labels):
    """Skip jika cluster yang muncul di tahun itu < 2 (metrik tidak terdefinisi)."""
    if len(set(labels)) < 2:
        return None
    try:
        return float(func(X, labels))
    except Exception:
        return None


def _label_clusters(df, col_raw, n_labels):
    nama_label = ['Rendah', 'Sedang', 'Tinggi', 'Sangat Tinggi'][:n_labels]
    means = df.groupby(col_raw)['ipm_komposit'].mean().sort_values()
    return df[col_raw].map({cl: lbl for cl, lbl in zip(means.index, nama_label)})


def _buat_peta_cluster(df_tahun, kolom_cluster, judul, geo):
    lookup = df_tahun.set_index('bps_kode_kabupaten_kota').to_dict('index')
    m = folium.Map(location=[4.5, 96.7], zoom_start=8, tiles='CartoDB positron')

    def style_function(feature):
        kode = int(feature['properties']['bps_kode_kabupaten_kota'])
        row = lookup.get(kode)
        color = WARNA_CLUSTER.get(row[kolom_cluster], '#cccccc') if row else '#cccccc'
        return {'fillColor': color, 'color': 'white', 'weight': 1.2, 'fillOpacity': 0.78}

    geo_enriched = json.loads(json.dumps(geo))
    for feat in geo_enriched['features']:
        kode = int(feat['properties']['bps_kode_kabupaten_kota'])
        row = lookup.get(kode, {})
        feat['properties']['cluster'] = row.get(kolom_cluster, 'N/A')
        feat['properties']['ipm_komposit'] = round(row.get('ipm_komposit', 0), 2) if row else 'N/A'

    folium.GeoJson(
        geo_enriched, style_function=style_function,
        tooltip=folium.GeoJsonTooltip(fields=['nama_wilayah', 'cluster', 'ipm_komposit'],
            aliases=['Kabupaten/Kota:', 'Cluster:', 'IPM Komposit:'])
    ).add_to(m)

    legend_html = f'''<div style="position: fixed; bottom: 30px; left: 30px; z-index:9999; background:white;
        padding:10px; border:1px solid grey; border-radius:5px; font-size:13px;"><b>{judul}</b><br>'''
    for label, color in WARNA_CLUSTER.items():
        legend_html += f'<i style="background:{color};width:12px;height:12px;display:inline-block;margin-right:5px;"></i>{label}<br>'
    legend_html += '</div>'
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


def run_full_pipeline(dataset_path='dataset.csv', geojson_path='aceh_kabkota.geojson'):
    """Jalankan ulang seluruh pipeline clustering & tulis ulang semua file di flask_components/.

    Dipanggil setiap kali dataset.csv berubah (mis. lewat form "Tambah Data" di halaman Dataset)
    supaya model, evaluasi, dan visualisasi selalu selaras dengan data terbaru.
    """
    os.makedirs('flask_components/models', exist_ok=True)
    os.makedirs('flask_components/data', exist_ok=True)
    os.makedirs('flask_components/visualizations', exist_ok=True)
    os.makedirs('flask_components/results', exist_ok=True)

    # ── 1. Load & urutkan dataset ──
    df = pd.read_csv(dataset_path)
    df_sorted = df.sort_values(['tahun', 'bps_nama_kabupaten_kota']).reset_index(drop=True)

    dataset_info = {
        'total_rows': int(len(df_sorted)),
        'columns': list(df_sorted.columns),
        'missing_values': {k: int(v) for k, v in df_sorted.isnull().sum().to_dict().items()},
        'periode': f"{int(df_sorted['tahun'].min())}-{int(df_sorted['tahun'].max())}",
        'jumlah_wilayah': int(df_sorted['bps_nama_kabupaten_kota'].nunique()),
        'baris_dikoreksi': int(df_sorted['pengeluaran_dikoreksi'].sum()),
    }
    with open('flask_components/data/dataset_info.json', 'w', encoding='utf-8') as f:
        json.dump(dataset_info, f, indent=2, ensure_ascii=False)
    df_sorted.to_csv('flask_components/data/sorted_dataset.csv', index=False)

    # ── 2. Visualisasi eksplorasi ──
    fig_hist = px.histogram(df_sorted, x='ipm_komposit', nbins=25,
        title="Distribusi IPM Komposit Kabupaten/Kota Provinsi Aceh",
        labels={'ipm_komposit': 'IPM Komposit'}, color_discrete_sequence=['#2E8B57'])
    fig_hist.update_layout(width=900, height=500, font=dict(size=12))
    fig_hist.write_html('flask_components/visualizations/distribusi_ipm.html')

    corr = df_sorted[['uhh', 'hls', 'rls', 'pengeluaran_ribu_rp', 'ipm_komposit']].corr()
    fig_corr = px.imshow(corr, text_auto='.2f', title="Korelasi Antar Indikator IPM",
        color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
    fig_corr.update_layout(width=700, height=600)
    fig_corr.write_html('flask_components/visualizations/korelasi_indikator.html')

    # ── 3. Standarisasi fitur ──
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_sorted[FITUR].values)
    with open('flask_components/models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    # ── 4. Cari K optimal (K=2..8) untuk grafik elbow/silhouette ──
    hasil_k = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
        labels_kmed, _, _ = kmedoids_pam(X_scaled, k=k)
        hasil_k.append({
            'k': k,
            'silhouette_kmeans': silhouette_score(X_scaled, km.labels_),
            'dbi_kmeans': davies_bouldin_score(X_scaled, km.labels_),
            'silhouette_kmedoids': silhouette_score(X_scaled, labels_kmed),
            'dbi_kmedoids': davies_bouldin_score(X_scaled, labels_kmed),
        })
    elbow_df = pd.DataFrame(hasil_k)
    elbow_df.to_json('flask_components/results/elbow_silhouette.json', orient='records', indent=2)

    fig_elbow = go.Figure()
    fig_elbow.add_trace(go.Scatter(x=elbow_df['k'], y=elbow_df['silhouette_kmeans'],
        name='Silhouette K-Means', mode='lines+markers', line=dict(color='#FF6B35', width=3)))
    fig_elbow.add_trace(go.Scatter(x=elbow_df['k'], y=elbow_df['silhouette_kmedoids'],
        name='Silhouette K-Medoids', mode='lines+markers', line=dict(color='#4ECDC4', width=3)))
    fig_elbow.update_layout(title="Silhouette Score vs Jumlah Cluster (K)",
        xaxis_title="K", yaxis_title="Silhouette Score", width=800, height=500, hovermode='x unified')
    fig_elbow.write_html('flask_components/visualizations/elbow_silhouette.html')

    # ── 5. Training final K-Means & K-Medoids dengan K_OPTIMAL ──
    km_final = KMeans(n_clusters=K_OPTIMAL, random_state=42, n_init=10).fit(X_scaled)
    labels_kmed_final, medoid_idx, _ = kmedoids_pam(X_scaled, k=K_OPTIMAL)

    df_sorted['cluster_kmeans_raw'] = km_final.labels_
    df_sorted['cluster_kmedoids_raw'] = labels_kmed_final

    with open('flask_components/models/kmeans_model.pkl', 'wb') as f:
        pickle.dump(km_final, f)
    with open('flask_components/models/kmedoids_medoids.pkl', 'wb') as f:
        pickle.dump({'medoid_idx': medoid_idx, 'medoid_coords': X_scaled[medoid_idx]}, f)

    # ── 6. Evaluasi metode (global) ──
    eval_tbl = pd.DataFrame({
        'Metode': ['K-Means', 'K-Medoids'],
        'Silhouette Coefficient': [silhouette_score(X_scaled, km_final.labels_), silhouette_score(X_scaled, labels_kmed_final)],
        'Davies-Bouldin Index': [davies_bouldin_score(X_scaled, km_final.labels_), davies_bouldin_score(X_scaled, labels_kmed_final)],
    })
    eval_tbl.to_json('flask_components/results/evaluasi_metode.json', orient='records', indent=2)

    # ── 7. Evaluasi per tahun ──
    hasil_per_tahun = []
    for thn in sorted(df_sorted['tahun'].unique()):
        idx = df_sorted.index[df_sorted['tahun'] == thn].to_numpy()
        X_thn = X_scaled[idx]
        labels_km_thn = km_final.labels_[idx]
        labels_kmed_thn = labels_kmed_final[idx]
        hasil_per_tahun.append({
            'tahun': int(thn),
            'silhouette_kmeans': _safe_score(silhouette_score, X_thn, labels_km_thn),
            'dbi_kmeans': _safe_score(davies_bouldin_score, X_thn, labels_km_thn),
            'silhouette_kmedoids': _safe_score(silhouette_score, X_thn, labels_kmed_thn),
            'dbi_kmedoids': _safe_score(davies_bouldin_score, X_thn, labels_kmed_thn),
        })
    with open('flask_components/results/evaluasi_metode_per_tahun.json', 'w', encoding='utf-8') as f:
        json.dump(hasil_per_tahun, f, indent=2)

    # ── 8. Label cluster kualitatif ──
    df_sorted['cluster_kmeans'] = _label_clusters(df_sorted, 'cluster_kmeans_raw', K_OPTIMAL)
    df_sorted['cluster_kmedoids'] = _label_clusters(df_sorted, 'cluster_kmedoids_raw', K_OPTIMAL)

    # ── 9. PCA 2D untuk scatter plot ──
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df_sorted['pca_x'], df_sorted['pca_y'] = coords[:, 0], coords[:, 1]

    fig_scatter_km = px.scatter(df_sorted, x='pca_x', y='pca_y', color='cluster_kmeans',
        category_orders={'cluster_kmeans': ['Rendah', 'Sedang', 'Tinggi']},
        hover_data=['bps_nama_kabupaten_kota', 'tahun', 'uhh', 'hls', 'rls', 'pengeluaran_ribu_rp', 'ipm_komposit'],
        title="Hasil Clustering K-Means (PCA 2D)")
    fig_scatter_km.update_layout(width=900, height=600)
    fig_scatter_km.write_html('flask_components/visualizations/scatter_kmeans.html')

    fig_scatter_kmed = px.scatter(df_sorted, x='pca_x', y='pca_y', color='cluster_kmedoids',
        category_orders={'cluster_kmedoids': ['Rendah', 'Sedang', 'Tinggi']},
        hover_data=['bps_nama_kabupaten_kota', 'tahun', 'uhh', 'hls', 'rls', 'pengeluaran_ribu_rp', 'ipm_komposit'],
        title="Hasil Clustering K-Medoids (PCA 2D)")
    fig_scatter_kmed.update_layout(width=900, height=600)
    fig_scatter_kmed.write_html('flask_components/visualizations/scatter_kmedoids.html')

    # ── 10. Tren IPM per wilayah ──
    fig_trend = px.line(df_sorted.sort_values('tahun'), x='tahun', y='ipm_komposit',
        color='bps_nama_kabupaten_kota', hover_data=['cluster_kmeans', 'sumber_ipm'],
        title="Tren IPM Komposit per Kabupaten/Kota Provinsi Aceh")
    fig_trend.update_layout(width=1000, height=600, legend_title_text='Kabupaten/Kota')
    fig_trend.write_html('flask_components/visualizations/tren_ipm.html')

    # ── 11. Peta tematik SIG per tahun & metode ──
    with open(geojson_path, encoding='utf-8') as f:
        geo = json.load(f)

    tahun_list = sorted(df_sorted['tahun'].unique())
    metode_peta = {
        'kmeans': ('cluster_kmeans', 'K-Means'),
        'kmedoids': ('cluster_kmedoids', 'K-Medoids'),
    }
    for thn in tahun_list:
        df_t = df_sorted[df_sorted['tahun'] == thn].copy()
        df_t['bps_kode_kabupaten_kota'] = df_t['bps_kode_kabupaten_kota'].astype(int)

        for key, (kolom, label) in metode_peta.items():
            peta = _buat_peta_cluster(df_t, kolom, f'Cluster {label} {thn}', geo)
            peta.save(f'flask_components/visualizations/peta_cluster_{key}_{thn}.html')

    # ── 12. Label map & hasil clustering lengkap (dipakai fitur prediksi & halaman hasil analisis) ──
    label_map_kmeans = dict(zip(df_sorted['cluster_kmeans_raw'], df_sorted['cluster_kmeans']))
    label_map_kmedoids = dict(zip(df_sorted['cluster_kmedoids_raw'], df_sorted['cluster_kmedoids']))
    with open('flask_components/models/label_maps.pkl', 'wb') as f:
        pickle.dump({'kmeans': label_map_kmeans, 'kmedoids': label_map_kmedoids}, f)

    kolom_export = ['bps_kode_kabupaten_kota', 'bps_nama_kabupaten_kota', 'tahun', 'uhh', 'hls', 'rls',
        'pengeluaran_ribu_rp', 'ipm_komposit', 'sumber_ipm', 'cluster_kmeans', 'cluster_kmedoids', 'pca_x', 'pca_y']
    df_sorted[kolom_export].to_json('flask_components/data/hasil_clustering.json', orient='records', indent=2)

    return dataset_info
