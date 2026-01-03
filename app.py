import streamlit as st
import pandas as pd
from mail_agent import fetch_and_analyze_emails, send_summary_email

# Sayfa Ayarları
st.set_page_config(
    page_title="Mail Task Agent",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CSS Stilleri (Premium & Temiz Görünüm) ---
# --- CSS Stilleri (Premium & Temiz Görünüm) ---
st.markdown("""
<style>
    /* Header Stili */
    .main-header {
        font-family: 'Helvetica Neue', sans-serif;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 10px;
        text-align: center;
    }
    .sub-header {
        font-family: 'Helvetica Neue', sans-serif;
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 40px;
        opacity: 0.8;
    }
    
    /* Tablo Konteyner */
    .stDataFrame {
        border-radius: 15px;
        padding: 20px;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Kontrol Paneli")
    st.markdown("---")
    
    # --- Öncelik Ayarları (Kullanıcı Kontrolü) ---
    st.subheader("🎯 Öncelik Ayarları")
    with st.expander("Kategori Önceliklerini Düzenle"):
        st.caption("Hangi kategorinin sizin için daha önemli olduğunu seçin.")
        
        # Varsayılan Değerler (mail_agent.py'dan referansla)
        defaults = {
            "FİNANS & ÖDEME": "🟡 Orta", 
            "SİSTEM & GÜVENLİK": "🟡 Orta", 
            "TOPLANTI & TAKVİM": "🔴 Yüksek",
            "İŞ & KARİYER": "🟡 Orta", 
            "SEYAHAT & BİLET": "🟡 Orta",
            "ALIŞVERİŞ & KAMPANYA": "🟢 Düşük", 
            "SOSYAL YAŞAM": "🟢 Düşük"
        }
        
        priority_options = ["🔴 Yüksek", "🟡 Orta", "🟢 Düşük"]
        priority_values = {"🔴 Yüksek": 1, "🟡 Orta": 2, "🟢 Düşük": 3}
        
        user_priorities = {}
        
        for category in defaults.keys():
            # Varsayılan indexi bul
            default_index = priority_options.index(defaults[category])
            
            selected = st.selectbox(
                category,
                priority_options,
                index=default_index,
                key=f"prio_{category}"
            )
            user_priorities[category] = priority_values[selected]
    
    st.markdown("---")
    fetch_limit = st.slider("Analiz Limiti", 10, 50, 20, help="En son kaç mailin analiz edileceğini seçin.")
    
    if st.button("🔄 Verileri Yenile", type="primary", use_container_width=True):
        st.cache_data.clear()
        st.session_state['emails_df'] = None
        st.rerun()

    st.markdown("---")
    recipient = st.text_input("Alıcı Email Adresi", placeholder="ornek@gmail.com", help="Raporun gönderileceği mail adresi")
    
    if st.button("📧 Yüksek Öncelikli Raporu Gönder", use_container_width=True):
        if 'emails_df' in st.session_state and st.session_state['emails_df'] is not None and not st.session_state['emails_df'].empty:
            # Sadece Yüksek Öncelikli (1) Olanları Filtrele
            high_prio_df = st.session_state['emails_df'][st.session_state['emails_df']['priority'] == 1]
            
            if not high_prio_df.empty:
                # DataFrame'i list of dicts formatına çevir (mail_agent bekliyor)
                high_prio_list = high_prio_df.to_dict('records')
                
                # Email Validasyonu (Basit)
                target_email = recipient if recipient else None
                
                with st.spinner(f"📧 Rapor {target_email if target_email else 'size'} gönderiliyor..."):
                    send_summary_email(high_prio_list, subject_text="🚨 Acil Durum Raporu", recipient_email=target_email)
                st.success(f"Yüksek öncelikli mailler {target_email if target_email else 'adresinize'} gönderildi!")
            else:
                st.warning("Şu an yüksek öncelikli mail bulunmuyor.")
        else:
            st.warning("Önce verileri yükleyin.")
        
    st.markdown("### ℹ️ Hakkında")
    st.info("Bu dashboard, **LinearSVC** yapay zeka modeli ile maillerinizi analiz eder.")

# --- Fonksiyonlar ---

@st.cache_data(show_spinner=False)
def load_data(limit):
    with st.spinner('🚀 Yapay zeka gelen kutunu tarıyor...'):
        data = fetch_and_analyze_emails(limit=limit)
        df = pd.DataFrame(data)
        return df

# --- Ana Ekran ---

st.markdown('<div class="main-header">Mail Task Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Gelen kutunu bir yapılacaklar listesine (To-Do List) dönüştür.</div>', unsafe_allow_html=True)

# Veri Yükleme
if 'emails_df' not in st.session_state or st.session_state['emails_df'] is None:
    st.session_state['emails_df'] = load_data(fetch_limit)

# Dataframe Kopyası Üzerinde İşlem Yap (Cache'i bozmamak için)
if not st.session_state['emails_df'].empty:
    df = st.session_state['emails_df'].copy()
    
    # 1. Kullanıcı Ayarlarına Göre Öncelikleri Güncelle
    # Eğer kategori listede yoksa varsayılan olarak 3 (Düşük) ver
    df['priority'] = df['category'].apply(lambda x: user_priorities.get(x, 3))
    
    # 2. Checkbox Sütunu (Eğer yoksa)
    if 'is_done' not in df.columns:
        df['is_done'] = False
        
    # 3. Label Oluşturma
    def priority_color(val):
        if val == 1: return "🔴 Yüksek"
        elif val == 2: return "🟡 Orta"
        else: return "🟢 Düşük"
    
    df['priority_label'] = df['priority'].apply(priority_color)

    # 4. Sıralama (Önce Öncelik [1-3], Sonra Tarih)
    df = df.sort_values(by=['priority'], ascending=True)

else:
    df = pd.DataFrame()

if df.empty:
    st.error("Gelen kutusunda mail bulunamadı veya bağlantı sağlanamadı.")
else:
    # --- Üst Bilgi Kartları ---
    col1, col2, col3, col4 = st.columns(4)
    
    # Metrikleri YENİ önceliklere göre hesapla
    high_priority = len(df[df['priority'] == 1])
    money_mails = len(df[df['money'].notnull()])
    completed_count = len(df[df['is_done'] == True])
    
    col1.metric("Toplam Analiz", f"{len(df)} Adet")
    col2.metric("🚨 Kritik / Acil", f"{high_priority} Adet")
    col3.metric("💰 Finansal Takip", f"{money_mails} Adet")
    col4.metric("✅ Tamamlanan", f"{completed_count} Adet")
    
    st.markdown("---")
    
    # --- İŞ MANTIĞI: Aktif vs Tamamlanan ---
    
    # 1. Tamamlanmamışları Filtrele (Active)
    # Burada 'is_done' sütununu data_editor'e göndermiyoruz çünkü checkbox oradan yönetilecek
    active_df = df[df['is_done'] == False].copy()
    
    # Sütun Konfigürasyonu
    column_config = {
        "is_done": st.column_config.CheckboxColumn(
            "✅",
            width="small",
            default=False
        ),
        "link": st.column_config.LinkColumn(
            "🔗 Link",
            help="Maili açmak için tıkla",
            validate="^https://mail\.google\.com",
            display_text="Maili Aç"
        ),
        "priority_label": st.column_config.TextColumn("Öncelik", width="small"),
        "category": st.column_config.TextColumn("Kategori", width="medium"),
        "subject": st.column_config.TextColumn("Konu (Görev)", width="large"),
        "mail_date": st.column_config.TextColumn("Tarih", width="medium"), # mail_date kullanılıyor
        "money": st.column_config.TextColumn("Tutar", width="small"),
        "sender": st.column_config.TextColumn("Kimden")
    }
    
    # Görüntülenecek Sütunlar
    display_cols = ["is_done", "link", "priority_label", "category", "subject", "mail_date", "money", "sender"]

    st.subheader(f"🚀 Yapılacaklar ({len(active_df)})")
    
    # EDİTÖR: Sadece Aktifleri Göster
    # key="active_editor" önemli, ID çakışmasını önler
    edited_active_df = st.data_editor(
        active_df[display_cols],
        column_config=column_config,
        use_container_width=True,
        hide_index=True,
        height=400,
        key="active_editor"
    )
    
    # --- DEĞİŞİKLİK TESPİTİ VE UPDATE ---
    # Kullanıcı bir kutucuğu işaretlerse, edited_active_df içinde 'is_done' True olur.
    # Ancak orijinal session_state'de False idi.
    
    # Değişen (yani is_done=True olmuş) satırları bul
    completed_in_editor = edited_active_df[edited_active_df['is_done'] == True]
    
    if not completed_in_editor.empty:
        # İlgili indexleri al (Dataframe indexleri korunur)
        changed_indices = completed_in_editor.index
        
        # Session State'teki ana dataframe'i güncelle
        st.session_state['emails_df'].loc[changed_indices, 'is_done'] = True
        
        # Sayfayı yenile ki aşağı listeye düşsün
        st.rerun()

    # --- TAMAMLANANLAR (Strikethrough / Çizili) ---
    
    completed_df = df[df['is_done'] == True].copy()
    
    if not completed_df.empty:
        st.markdown("---")
        st.subheader(f"✅ Tamamlananlar ({len(completed_df)})")
        
        # Styler için sadece text sütunlarını seç
        view_cols = ["link", "priority_label", "category", "subject", "mail_date", "money", "sender"]
        
        # Basit Styler Fonksiyonu
        def strike_through(s):
            return ['text-decoration: line-through; color: #9ca3af;' for v in s]
            
        try:
             # Pandas Styler kullanımı
            styled_completed = completed_df[view_cols].style.apply(strike_through, axis=1)
            
            st.dataframe(
                styled_completed,
                column_config=column_config,
                use_container_width=True,
                hide_index=True
            )
        except Exception:
            # Fallback (Styler hata verirse düz göster)
            st.dataframe(completed_df[view_cols], use_container_width=True, hide_index=True)

    # --- Footer ---
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #94a3b8; font-size: 0.8rem;'>
        
    </div>
    """, unsafe_allow_html=True)
