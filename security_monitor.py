import streamlit as st
import pandas as pd
import json
import os
from datetime import datetime
import plotly.graph_objects as go
from collections import defaultdict
import glob

# Sayfa yapılandırması
st.set_page_config(
    page_title="Güvenlik Kamera Monitör",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Özel CSS - Smooth ve Minimal Tasarım
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * {
        font-family: 'Inter', sans-serif;
    }

    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #e9ecef 100%);
        padding: 2rem;
    }

    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #e9ecef 100%);
    }

    h1 {
        color: #2c3e50;
        font-weight: 600;
        text-align: center;
        padding: 1.5rem 0;
        letter-spacing: -0.5px;
        font-size: 2.5rem;
    }

    h2 {
        color: #34495e;
        font-weight: 500;
        font-size: 1.5rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }

    [data-testid="stMetric"] {
        background: white;
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border: 1px solid rgba(0,0,0,0.05);
        transition: all 0.3s ease;
    }

    [data-testid="stMetric"]:hover {
        box-shadow: 0 4px 20px rgba(0,0,0,0.12);
        transform: translateY(-2px);
    }

    div[data-testid="stMetricValue"] {
        color: #6366f1;
        font-size: 2rem;
        font-weight: 600;
    }

    div[data-testid="stMetricLabel"] {
        color: #64748b;
        font-size: 0.875rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .camera-card {
        background: white;
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border-left: 4px solid #10b981;
        margin: 0.5rem 0;
        transition: all 0.3s ease;
    }

    .camera-card:hover {
        box-shadow: 0 4px 20px rgba(0,0,0,0.12);
        transform: translateY(-2px);
    }

    .camera-title {
        color: #1e293b;
        font-size: 1.125rem;
        font-weight: 600;
        margin: 0 0 0.5rem 0;
    }

    .camera-count {
        color: #6366f1;
        font-size: 1.875rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }

    .camera-status {
        color: #10b981;
        font-size: 0.875rem;
        font-weight: 500;
        margin: 0;
    }

    .chart-container {
        background: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        margin: 1.5rem 0;
    }

    .stDataFrame {
        background: white;
        border-radius: 16px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        overflow: hidden;
    }

    div[data-testid="stDataFrame"] > div {
        border-radius: 16px;
    }

    .refresh-btn {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 12px;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.3s ease;
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        padding: 2rem 0;
        font-size: 0.875rem;
    }
</style>
""", unsafe_allow_html=True)

class DetectionLogAnalyzer:
    """Detection log dosyalarını analiz eden sınıf"""

    def __init__(self, log_dir="detection_logs"):
        self.log_dir = log_dir

    def read_json_logs(self, filepath):
        """JSON log dosyasını okur"""
        try:
            with open(filepath, 'r') as f:
                logs = json.load(f)
                # Normalize 'detections' field to 'counts' for consistency
                for log in logs:
                    if 'detections' in log and 'counts' not in log:
                        log['counts'] = log['detections']
                return logs
        except Exception as e:
            return []

    def read_csv_logs(self, filepath):
        """CSV log dosyasını okur"""
        try:
            df = pd.read_csv(filepath)
            return df.to_dict('records')
        except Exception as e:
            return []

    def load_all_logs(self):
        """Tüm log dosyalarını yükler"""
        all_logs = []

        # JSON dosyaları
        json_files = glob.glob(os.path.join(self.log_dir, "*.json"))
        for filepath in json_files:
            logs = self.read_json_logs(filepath)
            # Extract camera_id from filename if not present in log
            filename = os.path.basename(filepath)
            # Filename format: camera_1_rtsp_username_password_ip_port_stream_20250105_123456.json
            if filename.startswith('camera_'):
                parts = filename.split('_')
                if len(parts) >= 2:
                    camera_id = f"Camera {parts[1]}"
                    for log in logs:
                        if 'camera_id' not in log:
                            log['camera_id'] = camera_id
            all_logs.extend(logs)

        # CSV dosyaları
        csv_files = glob.glob(os.path.join(self.log_dir, "*.csv"))
        for filepath in csv_files:
            logs = self.read_csv_logs(filepath)
            # Extract camera_id from filename if not present
            filename = os.path.basename(filepath)
            if filename.startswith('camera_'):
                parts = filename.split('_')
                if len(parts) >= 2:
                    camera_id = f"Camera {parts[1]}"
            else:
                camera_id = "Unknown"

            # CSV formatını JSON formatına dönüştür
            for log in logs:
                if 'Camera ID' in log:
                    log['camera_id'] = log.pop('Camera ID')
                elif 'camera_id' not in log:
                    log['camera_id'] = camera_id

                if 'Timestamp' in log:
                    log['timestamp'] = log.pop('Timestamp')
                if 'Display Time' in log:
                    log['display_time'] = log.pop('Display Time')
                if 'Summary' in log:
                    log['summary'] = log.pop('Summary')

                # Nesne sayılarını counts dictionary'e çevir
                counts = {}
                for key, value in list(log.items()):
                    if key not in ['camera_id', 'timestamp', 'display_time', 'summary']:
                        try:
                            if pd.notna(value) and int(value) > 0:
                                counts[key] = int(value)
                        except:
                            pass
                log['counts'] = counts

            all_logs.extend(logs)

        return all_logs

    def get_statistics(self, logs):
        """Log verilerinden istatistik çıkarır"""
        stats = {
            'total_detections': 0,
            'cameras': set(),
            'object_types': defaultdict(int),
            'detections_by_camera': defaultdict(int),
            'detections_by_hour': defaultdict(int),
            'recent_logs': []
        }

        for log in logs:
            camera_id = log.get('camera_id', 'Unknown')
            stats['cameras'].add(camera_id)

            counts = log.get('counts', {})
            if counts:
                stats['total_detections'] += 1
                stats['detections_by_camera'][camera_id] += 1

                for obj_type, count in counts.items():
                    stats['object_types'][obj_type] += count

            # Saat bazında analiz
            try:
                timestamp = log.get('timestamp', '')
                if timestamp:
                    dt = pd.to_datetime(timestamp)
                    hour = dt.hour
                    stats['detections_by_hour'][hour] += 1
            except:
                pass

        # Son 20 kaydı al
        stats['recent_logs'] = sorted(
            [l for l in logs if l.get('counts')],
            key=lambda x: x.get('timestamp', ''),
            reverse=True
        )[:20]

        return stats

def create_hourly_detection_chart(stats):
    """Saatlik tespit grafiği - Smooth ve modern"""
    if not stats['detections_by_hour']:
        return None

    hours = list(range(24))
    values = [stats['detections_by_hour'].get(h, 0) for h in hours]

    # Smooth gradient renk oluştur
    colors = ['rgba(99, 102, 241, 0.7)' if v > 0 else 'rgba(148, 163, 184, 0.3)' for v in values]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=hours,
        y=values,
        marker=dict(
            color=colors,
            line=dict(width=0),
        ),
        hovertemplate='<b>Saat: %{x}:00</b><br>Tespit: %{y}<extra></extra>',
        name='Tespit Sayısı'
    ))

    # Smooth çizgi ekle
    fig.add_trace(go.Scatter(
        x=hours,
        y=values,
        mode='lines',
        line=dict(color='rgba(139, 92, 246, 0.8)', width=3, shape='spline'),
        name='Trend',
        hoverinfo='skip'
    ))

    fig.update_layout(
        title='Saatlik Tespit Aktivitesi',
        title_font_size=24,
        title_font_color='#2c3e50',
        title_x=0.5,
        xaxis=dict(
            title=dict(text='Saat', font=dict(size=14, color='#64748b')),
            tickfont=dict(size=12, color='#64748b'),
            gridcolor='rgba(0,0,0,0.05)',
            showgrid=True,
            dtick=2
        ),
        yaxis=dict(
            title=dict(text='Tespit Sayısı', font=dict(size=14, color='#64748b')),
            tickfont=dict(size=12, color='#64748b'),
            gridcolor='rgba(0,0,0,0.05)',
            showgrid=True
        ),
        plot_bgcolor='rgba(255,255,255,0)',
        paper_bgcolor='rgba(255,255,255,0)',
        showlegend=False,
        height=450,
        margin=dict(l=60, r=40, t=80, b=60)
    )

    return fig

def main():
    # Başlık
    st.markdown("<h1>🎥 Güvenlik Kamera Monitör</h1>", unsafe_allow_html=True)

    # Yenileme butonu - Üst sağ köşe
    col_space, col_btn = st.columns([6, 1])
    with col_btn:
        #if st.button("🔄 Yenile", use_container_width=True):
        if st.button("🔄 Yenile", width='stretch'):
            st.rerun()

    # Log analyzer oluştur
    analyzer = DetectionLogAnalyzer()

    # Logları yükle
    logs = analyzer.load_all_logs()

    if not logs:
        st.error("❌ Log verisi bulunamadı!")
        st.info("💡 detection_logs dizininde JSON veya CSV log dosyaları olmalı.")
        return

    stats = analyzer.get_statistics(logs)

    # Ana metrikler - Smooth kartlar
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        ("TOPLAM TESPİT", stats['total_detections'], "🎯"),
        ("AKTİF KAMERA", len(stats['cameras']), "📹"),
        ("NESNE TİPİ", len(stats['object_types']), "🔍"),
        ("TOPLAM KAYIT", len(logs), "📝")
    ]

    for col, (label, value, icon) in zip([col1, col2, col3, col4], metrics):
        with col:
            st.metric(label=f"{icon} {label}", value=value)

    # Kamera durumları
    st.markdown("<h2>📹 Kamera Durumları</h2>", unsafe_allow_html=True)

    camera_cols = st.columns(len(stats['cameras']) if len(stats['cameras']) > 0 else 1)

    for idx, camera in enumerate(sorted(stats['cameras'])):
        with camera_cols[idx]:
            detection_count = stats['detections_by_camera'].get(camera, 0)
            st.markdown(f"""
                <div class="camera-card">
                    <div class="camera-title">{camera}</div>
                    <div class="camera-count">{detection_count}</div>
                    <div class="camera-status">● Aktif</div>
                </div>
            """, unsafe_allow_html=True)

    # Saatlik tespit grafiği
    st.markdown("<h2>📊 Saatlik Tespit Analizi</h2>", unsafe_allow_html=True)

    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    hourly_chart = create_hourly_detection_chart(stats)
    if hourly_chart:
        #st.plotly_chart(hourly_chart, use_container_width=True)
        st.plotly_chart(hourly_chart, width='stretch')
    else:
        st.info("Henüz veri bulunmuyor")
    st.markdown('</div>', unsafe_allow_html=True)

    # Son tespitler tablosu
    st.markdown("<h2>🔔 Son Tespitler</h2>", unsafe_allow_html=True)

    if stats['recent_logs']:
        recent_df_data = []
        for log in stats['recent_logs'][:15]:
            recent_df_data.append({
                '🎥 Kamera': log.get('camera_id', 'N/A'),
                '🕐 Zaman': log.get('display_time', 'N/A'),
                '📝 Özet': log.get('summary', 'N/A'),
                '🔢 Nesne Sayısı': sum(log.get('counts', {}).values())
            })

        recent_df = pd.DataFrame(recent_df_data)
        st.dataframe(
            recent_df,
            #use_container_width=True,
            width="stretch",
            height=400,
            hide_index=True
        )
    else:
        st.info("Henüz tespit kaydı bulunmuyor")

    # Footer
    st.markdown("""
        <div class="footer">
            <p>Güvenlik Kamera Monitör Sistemi v2.0</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
