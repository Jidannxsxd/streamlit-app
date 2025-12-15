import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from io import BytesIO
import datetime

# ==================== KONFIGURASI HALAMAN ====================
st.set_page_config(
    page_title="Dashboard Pendidikan SD Purwakarta",
    layout="wide",
    page_icon="🎓",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 800;
    }
    
    .cluster-card {
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        border-left: 5px solid;
    }
    
    .cluster-0 {
        background: #f0f9ff;
        border-left-color: #3b82f6;
    }
    
    .cluster-1 {
        background: #fffbeb;
        border-left-color: #f59e0b;
    }
    
    .cluster-2 {
        background: #fef2f2;
        border-left-color: #ef4444;
    }
    
    .metric-card {
        background: white;
        padding: 1.2rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #e5e7eb;
    }
</style>
""", unsafe_allow_html=True)

# ==================== JUDUL ====================
st.markdown('<h1 class="main-header">🎓 Dashboard Analisis Pendidikan SD Purwakarta</h1>', unsafe_allow_html=True)

# ==================== SIDEBAR NAVIGASI ====================
with st.sidebar:
    st.markdown("### 📊 Menu Navigasi")
    st.markdown("---")
    
    page = st.radio(
        "Pilih Halaman:",
        ["📈 Dashboard Utama", "🔍 Prediksi Cluster", "📋 Profil Cluster", "📊 Visualisasi Data", "📤 Ekspor Data"],
        index=0
    )
    
    st.markdown("---")
    st.info("Dashboard analisis clustering untuk pendidikan SD Purwakarta")

# ==================== LOAD DATA & MODEL ====================
@st.cache_resource
def load_model():
    try:
        kmeans = joblib.load("kmeans_model.pkl")
        scaler = joblib.load("scaler.pkl")
        return kmeans, scaler, True
    except:
        st.error("❌ File model tidak ditemukan!")
        return None, None, False

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("finaldata.csv")
        
        # Nama kolom asli dari CSV
        original_features = ["Penduduk", "Sekolah_SD", "Guru_SD", "Murid_SD"]
        
        # Buat versi untuk display
        df_display = df.copy()
        df_display = df_display.rename(columns={
            "Penduduk": "Jumlah Penduduk",
            "Sekolah_SD": "Jumlah Sekolah SD",
            "Guru_SD": "Jumlah Guru SD",
            "Murid_SD": "Jumlah Murid SD"
        })
        
        return df, original_features, df_display, True
    except:
        st.error("❌ File 'finaldata.csv' tidak ditemukan!")
        return pd.DataFrame(), [], pd.DataFrame(), False

# Load data dan model
kmeans, scaler, model_loaded = load_model()
df, features, df_display, data_loaded = load_data()

# Stop jika gagal load
if not model_loaded or not data_loaded:
    st.stop()

# ==================== PROSES CLUSTERING ====================
try:
    X = df[features]
    X_scaled = scaler.transform(X)
    df["Cluster"] = kmeans.predict(X_scaled)
    df_display["Cluster"] = df["Cluster"]
    
    df_display["Cluster_Label"] = df_display["Cluster"].map({
        0: "🎯 Pendidikan Baik",
        1: "⚠️ Pendidikan Sedang",
        2: "🚨 Prioritas Intervensi"
    })
    
except Exception as e:
    st.error(f"❌ Error dalam clustering: {str(e)}")
    # Fallback model
    from sklearn.cluster import KMeans
    fallback_scaler = StandardScaler()
    X_scaled_fallback = fallback_scaler.fit_transform(df[features])
    fallback_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Cluster"] = fallback_kmeans.fit_predict(X_scaled_fallback)
    df_display["Cluster"] = df["Cluster"]
    df_display["Cluster_Label"] = df_display["Cluster"].map({
        0: "🎯 Pendidikan Baik",
        1: "⚠️ Pendidikan Sedang",
        2: "🚨 Prioritas Intervensi"
    })

# ==================== HALAMAN: DASHBOARD UTAMA ====================
if page == "📈 Dashboard Utama":
    # Info box
    st.markdown("""
    <div style="background: #f0f9ff; padding: 1.5rem; border-radius: 12px; margin: 1.5rem 0; border-left: 5px solid #0000009;">
        <h4>🎯 Analisis Cluster Pendidikan SD Purwakarta</h4>
        <p>Dashboard ini mengelompokkan 17 kecamatan berdasarkan kondisi pendidikan SD menggunakan algoritma K-Means Clustering.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Metrics
    st.markdown("### 📊 Indikator Utama")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_schools = df_display["Jumlah Sekolah SD"].sum()
        st.metric("🏫 Total Sekolah", f"{total_schools:,}")
    
    with col2:
        total_teachers = df_display["Jumlah Guru SD"].sum()
        st.metric("👨‍🏫 Total Guru", f"{total_teachers:,}")
    
    with col3:
        total_students = df_display["Jumlah Murid SD"].sum()
        st.metric("👦 Total Murid", f"{total_students:,}")
    
    with col4:
        avg_ratio = total_students / total_teachers if total_teachers > 0 else 0
        st.metric("⚖️ Rasio Murid:Guru", f"{avg_ratio:.1f}:1")
    
    st.markdown("---")
    
    # Analisis Cluster
    st.markdown("## 🔍 Analisis Detail Setiap Cluster")
    
    # Hitung statistik cluster
    cluster_stats = {}
    for cluster_num in sorted(df_display['Cluster'].unique()):
        cluster_data = df_display[df_display['Cluster'] == cluster_num]
        
        if len(cluster_data) > 0:
            avg_students = cluster_data["Jumlah Murid SD"].mean()
            avg_teachers = cluster_data["Jumlah Guru SD"].mean()
            avg_schools = cluster_data["Jumlah Sekolah SD"].mean()
            
            ratio = avg_students / avg_teachers if avg_teachers > 0 else 0
            students_per_school = avg_students / avg_schools if avg_schools > 0 else 0
            
            cluster_stats[cluster_num] = {
                'Jumlah Kecamatan': len(cluster_data),
                'Rata-rata Murid': avg_students,
                'Rata-rata Guru': avg_teachers,
                'Rasio Murid:Guru': ratio,
                'Murid per Sekolah': students_per_school
            }
    
    # Tampilkan 3 kolom
    col1, col2, col3 = st.columns(3)
    
    # CLUSTER 0
    with col1:
        if 0 in cluster_stats:
            stats = cluster_stats[0]
            st.markdown(f"""
            <div class="cluster-card cluster-0">
                <h3>🎯 Cluster 0</h3>
                <p style="color: #6b7280;">Kecamatan dengan Pendidikan Baik</p>
                <p><strong>{stats['Jumlah Kecamatan']} kecamatan</strong></p>
                <div style="background: white; padding: 1rem; border-radius: 8px; margin: 1rem 0;">
                    <p style="color: #3b82f6; font-weight: bold; margin: 0;">Rasio: {stats['Rasio Murid:Guru']:.1f}:1</p>
                    <p style="color: #3b82f6; font-weight: bold; margin: 0;">Murid/Sekolah: {stats['Murid per Sekolah']:.0f}</p>
                </div>
                <p>✅ Karakteristik:</p>
                <ul>
                    <li>Rasio guru:murid optimal</li>
                    <li>Fasilitas pendidikan memadai</li>
                    <li>Manajemen efektif</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    # CLUSTER 1
    with col2:
        if 1 in cluster_stats:
            stats = cluster_stats[1]
            st.markdown(f"""
            <div class="cluster-card cluster-1">
                <h3>⚠️ Cluster 1</h3>
                <p style="color: #6b7280;">Kecamatan dengan Pendidikan Sedang</p>
                <p><strong>{stats['Jumlah Kecamatan']} kecamatan</strong></p>
                <div style="background: white; padding: 1rem; border-radius: 8px; margin: 1rem 0;">
                    <p style="color: #f59e0b; font-weight: bold; margin: 0;">Rasio: {stats['Rasio Murid:Guru']:.1f}:1</p>
                    <p style="color: #f59e0b; font-weight: bold; margin: 0;">Murid/Sekolah: {stats['Murid per Sekolah']:.0f}</p>
                </div>
                <p>⚠️ Karakteristik:</p>
                <ul>
                    <li>Rasio guru:murid sedang</li>
                    <li>Fasilitas perlu perbaikan</li>
                    <li>Potensi berkembang tinggi</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    # CLUSTER 2
    with col3:
        if 2 in cluster_stats:
            stats = cluster_stats[2]
            st.markdown(f"""
            <div class="cluster-card cluster-2">
                <h3>🚨 Cluster 2</h3>
                <p style="color: #6b7280;">Prioritas Intervensi Pendidikan</p>
                <p><strong>{stats['Jumlah Kecamatan']} kecamatan</strong></p>
                <div style="background: white; padding: 1rem; border-radius: 8px; margin: 1rem 0;">
                    <p style="color: #ef4444; font-weight: bold; margin: 0;">Rasio: {stats['Rasio Murid:Guru']:.1f}:1</p>
                    <p style="color: #ef4444; font-weight: bold; margin: 0;">Murid/Sekolah: {stats['Murid per Sekolah']:.0f}</p>
                </div>
                <p>🚨 Karakteristik:</p>
                <ul>
                    <li>Rasio guru:murid tinggi</li>
                    <li>Kekurangan fasilitas</li>
                    <li>Beban pendidikan berat</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Visualisasi
    st.markdown("## 📊 Visualisasi Data")
    
    # Pie chart distribusi cluster
    cluster_counts = df_display['Cluster'].value_counts().sort_index()
    fig_pie = px.pie(
        values=cluster_counts.values,
        names=['Cluster 0', 'Cluster 1', 'Cluster 2'],
        title='Distribusi Kecamatan per Cluster',
        color=['Cluster 0', 'Cluster 1', 'Cluster 2'],
        color_discrete_map={'Cluster 0': '#3b82f6', 'Cluster 1': '#f59e0b', 'Cluster 2': '#ef4444'}
    )
    st.plotly_chart(fig_pie, use_container_width=True)
    
    # Data table
    st.markdown("### 📋 Data Kecamatan (2024)")
    latest_data = df_display[df_display['Tahun'] == 2024] if 'Tahun' in df_display.columns else df_display
    st.dataframe(
        latest_data[['Kecamatan', 'Cluster_Label', 'Jumlah Penduduk', 'Jumlah Sekolah SD', 'Jumlah Guru SD', 'Jumlah Murid SD']],
        use_container_width=True,
        height=300
    )

# ==================== HALAMAN: PREDIKSI CLUSTER ====================
elif page == "🔍 Prediksi Cluster":
    st.markdown("## 🔮 Prediksi Cluster untuk Data Baru")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📝 Masukkan Data Kecamatan")
        penduduk = st.number_input("Jumlah Penduduk", 1000, 500000, 50000, 1000)
        sekolah = st.number_input("Jumlah Sekolah SD", 1, 100, 15, 1)
        guru = st.number_input("Jumlah Guru SD", 1, 2000, 250, 10)
        murid = st.number_input("Jumlah Murid SD", 100, 15000, 3500, 100)
    
    with col2:
        st.markdown("### 📊 Analisis Input")
        ratio_mg = murid / guru if guru > 0 else 0
        st.metric("Rasio Murid:Guru", f"{ratio_mg:.1f}:1")
    
    if st.button("🚀 Prediksi Cluster", use_container_width=True):
        input_data = pd.DataFrame([[penduduk, sekolah, guru, murid]], columns=features)
        input_scaled = scaler.transform(input_data)
        cluster = kmeans.predict(input_scaled)[0]
        
        # Tentukan label cluster
        cluster_labels = {
            0: "🎯 Pendidikan Baik",
            1: "⚠️ Pendidikan Sedang",
            2: "🚨 Prioritas Intervensi"
        }
        
        cluster_color = {
            0: "#3b82f6",
            1: "#f59e0b",
            2: "#ef4444"
        }
        
        color = cluster_color.get(cluster, "#6b7280")
        label = cluster_labels.get(cluster, "Unknown")
        
        st.markdown(f"""
        <div style="background: {color}20; padding: 2rem; border-radius: 12px; text-align: center; margin: 2rem 0; border: 2px solid {color};">
            <h2 style="color: {color};">Hasil Prediksi</h2>
            <div style="background: {color}; color: white; width: 80px; height: 80px; border-radius: 50%; 
                 display: flex; align-items: center; justify-content: center; font-size: 2.5rem; font-weight: bold; margin: 0 auto 1rem;">
                {cluster}
            </div>
            <h3 style="color: {color};">Cluster {cluster}</h3>
            <h4 style="color: #374151;">{label}</h4>
        </div>
        """, unsafe_allow_html=True)

# ==================== HALAMAN: PROFIL CLUSTER ====================
elif page == "📋 Profil Cluster":
    st.markdown("## 📋 Profil Detail Cluster")
    
    selected_cluster = st.selectbox(
        "Pilih Cluster:",
        sorted(df_display['Cluster'].unique()),
        format_func=lambda x: f"Cluster {x}"
    )
    
    cluster_data = df_display[df_display['Cluster'] == selected_cluster]
    
    if len(cluster_data) > 0:
        st.markdown(f"### 📊 Cluster {selected_cluster}")
        st.markdown(f"**Jumlah Kecamatan:** {len(cluster_data)}")
        
        # Tampilkan data
        display_cols = ['Kecamatan']
        if 'Tahun' in cluster_data.columns:
            display_cols.append('Tahun')
        display_cols.extend(['Jumlah Penduduk', 'Jumlah Sekolah SD', 'Jumlah Guru SD', 'Jumlah Murid SD'])
        
        st.dataframe(
            cluster_data[display_cols].sort_values('Kecamatan'),
            use_container_width=True,
            height=300
        )
    else:
        st.warning(f"Tidak ada data untuk Cluster {selected_cluster}")

# ==================== HALAMAN: VISUALISASI DATA ====================
elif page == "📊 Visualisasi Data":
    st.markdown("## 📊 Visualisasi Data Pendidikan")
    
    tab1, tab2 = st.tabs(["PCA 2D", "Scatter Plot"])
    
    with tab1:
        # PCA Analysis
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        pca_df = pd.DataFrame({
            'PC1': X_pca[:, 0],
            'PC2': X_pca[:, 1],
            'Cluster': df['Cluster'].astype(str),
            'Kecamatan': df['Kecamatan']
        })
        
        fig = px.scatter(
            pca_df,
            x='PC1',
            y='PC2',
            color='Cluster',
            hover_name='Kecamatan',
            title='Visualisasi 2D Cluster (PCA)',
            color_discrete_map={'0': '#3b82f6', '1': '#f59e0b', '2': '#ef4444'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        # Scatter plot sederhana
        x_feature = st.selectbox("Sumbu X:", features, index=0)
        y_feature = st.selectbox("Sumbu Y:", features, index=1)
        
        fig = px.scatter(
            df_display,
            x=df[x_feature],
            y=df[y_feature],
            color=df_display['Cluster'].astype(str),
            hover_name=df_display['Kecamatan'],
            title=f"{y_feature} vs {x_feature}",
            color_discrete_map={'0': '#3b82f6', '1': '#f59e0b', '2': '#ef4444'},
            labels={'x': x_feature, 'y': y_feature, 'color': 'Cluster'}
        )
        st.plotly_chart(fig, use_container_width=True)

# ==================== HALAMAN: EKSPOR DATA ====================
elif page == "📤 Ekspor Data":
    st.markdown("## 📤 Ekspor Data dan Laporan")
    
    # Filter options
    col1, col2 = st.columns(2)
    
    with col1:
        clusters_export = st.multiselect(
            "Pilih Cluster:",
            sorted(df_display['Cluster'].unique()),
            default=sorted(df_display['Cluster'].unique())
        )
    
    with col2:
        if 'Tahun' in df_display.columns:
            years_export = st.multiselect(
                "Pilih Tahun:",
                sorted(df_display['Tahun'].unique()),
                default=sorted(df_display['Tahun'].unique())
            )
        else:
            years_export = []
    
    # Apply filters
    filtered_export = df_display.copy()
    if clusters_export:
        filtered_export = filtered_export[filtered_export['Cluster'].isin(clusters_export)]
    if years_export and 'Tahun' in df_display.columns:
        filtered_export = filtered_export[filtered_export['Tahun'].isin(years_export)]
    
    # Stats
    total_data = len(filtered_export)
    total_clusters = len(clusters_export)
    years_display = len(years_export) if years_export else 'Semua'
    total_columns = len(filtered_export.columns)
    
    st.markdown(f"""
    <div style="background: white; padding: 1.5rem; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.05); margin: 1.5rem 0;">
        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem;">
            <div style="text-align: center;">
                <div style="font-size: 2rem; color: #4f46e5;">{total_data}</div>
                <div style="font-size: 0.9rem; color: #6b7280;">Total Data</div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 2rem; color: #f59e0b;">{total_clusters}</div>
                <div style="font-size: 0.9rem; color: #6b7280;">Cluster</div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 2rem; color: #10b981;">{years_display}</div>
                <div style="font-size: 0.9rem; color: #6b7280;">Tahun</div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 2rem; color: #ef4444;">{total_columns}</div>
                <div style="font-size: 0.9rem; color: #6b7280;">Kolom</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Preview data
    with st.expander("Preview Data"):
        st.dataframe(filtered_export, use_container_width=True, height=200)
    
    # Export options
    export_format = st.radio("Format file:", ["CSV", "Excel", "JSON"], horizontal=True)
    
    filename = st.text_input("Nama file:", "data_pendidikan_purwakarta")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if export_format == "CSV":
            csv_data = filtered_export.to_csv(index=False)
            st.download_button(
                "📥 Download CSV",
                csv_data,
                f"{filename}.csv",
                "text/csv",
                use_container_width=True
            )
    
    with col2:
        if export_format == "Excel":
            excel_buffer = BytesIO()
            with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                filtered_export.to_excel(writer, index=False)
            st.download_button(
                "📥 Download Excel",
                excel_buffer.getvalue(),
                f"{filename}.xlsx",
                "application/vnd.ms-excel",
                use_container_width=True
            )
    
    with col3:
        if export_format == "JSON":
            json_data = filtered_export.to_json(orient='records', indent=2)
            st.download_button(
                "📥 Download JSON",
                json_data,
                f"{filename}.json",
                "application/json",
                use_container_width=True
            )

# ==================== FOOTER ====================
st.markdown("---")
st.markdown(f"""
<div style="text-align: center; color: #6b7280; padding: 1rem;">
    <p style="margin: 0;">
        Dashboard Pendidikan SD Purwakarta • {datetime.datetime.now().strftime('%d %B %Y')}
    </p>
</div>
""", unsafe_allow_html=True)