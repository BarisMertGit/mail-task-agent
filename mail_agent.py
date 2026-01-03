import imaplib
import smtplib
import email
from email.header import decode_header
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import os
import sys
import joblib
import time
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline

# Rich Library Imports
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.panel import Panel
from rich.text import Text
from rich import print as rprint

# =============================================================================
# AYARLAR VE SABİTLER
# =============================================================================

# KULLANICI BİLGİLERİ (Lütfen buraları kendi bilgilerinizle doldurun)
EMAIL_USER = "bugrayanlmz@gmail.com"
EMAIL_PASS = "vlgk ahsh yykl afrc"  # Gmail App Password

# IMAP ve SMTP Sunucu Ayarları
IMAP_SERVER = "imap.gmail.com"
IMAP_PORT = 993
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# Model Dosya Yolu (Versiyon 3 - Yeni Kategoriler)
MODEL_FILE = "mail_model_v3.pkl"

# Kategori -> Gmail Etiket Eşleşmesi (Referans için)
LABEL_MAPPING = {
    "FİNANS & ÖDEME": "Muhasebe",
    "İŞ & KARİYER": "Is_Kariyer",
    "ALIŞVERİŞ & KAMPANYA": "Kampanya",
    "SEYAHAT & BİLET": "Seyahat",
    "SİSTEM & GÜVENLİK": "Teknik",
    "TOPLANTI & TAKVİM": "Toplanti",
    "SOSYAL YAŞAM": "Sosyal"
}

# Öncelik Haritası (1: Yüksek, 2: Orta, 3: Düşük)
PRIORITY_MAP = {
    "FİNANS & ÖDEME": 2,
    "SİSTEM & GÜVENLİK": 2,
    "TOPLANTI & TAKVİM": 1,
    "İŞ & KARİYER": 2,
    "SEYAHAT & BİLET": 2,
    "ALIŞVERİŞ & KAMPANYA": 3,
    "SOSYAL YAŞAM": 3
}

PRIORITY_LABELS = {
    1: "🔴 YÜKSEK",
    2: "🟡 ORTA",
    3: "🟢 DÜŞÜK"
}

# Global Console
console = Console()

# =============================================================================
# ADIM 2: "BEYİN" KISMI - EĞİTİM VERİSİ VE MODEL EĞİTİMİ
# =============================================================================

def train_and_save_model():
    """
    Genişletilmiş veri seti, gelişmiş stop words ve LinearSVC ile modeli eğitir.
    """
    console.print("[bold yellow]Model eğitimi başlıyor (Geliştirilmiş V3 - Yeni Kategoriler)...[/bold yellow]")
    
    # Gelişmiş Türkçe Stop Words Lisesi
    stop_words = [
        "acaba", "ama", "aslında", "az", "bazı", "belki", "biri", "birkaç", "birşey", "biz", "bu", 
        "çok", "çünkü", "da", "daha", "de", "defa", "diye", "eğer", "en", "gibi", "hem", "hep", "hepsi", 
        "her", "hiç", "için", "ile", "ise", "kez", "ki", "kim", "mı", "mu", "mü", "nasıl", "ne", "neden", 
        "nerde", "nerede", "nereye", "niçin", "niye", "o", "sanki", "şey", "siz", "şu", "tüm", "ve", 
        "veya", "ya", "yani", "bir", "var", "yok", "ben", "sen", "kadar", "olan", "olarak"
    ]

    # GENİŞLETİLMİŞ EĞİTİM VERİSİ (V3 - YENİ İSİMLER)
    train_data = [
        # --- FİNANS & ÖDEME (Fatura, Banka, Dekont, Borç) ---
        ("Ekteki faturayı öder misiniz? Ödeme vadesi yarın doluyor.", "FİNANS & ÖDEME"),
        ("Son ödeme tarihi geçen internet faturası için hatırlatma.", "FİNANS & ÖDEME"),
        ("Aylık doğalgaz faturanız ektedir, lütfen kontrol ediniz.", "FİNANS & ÖDEME"),
        ("Sipariş numarası 12345 olan faturanız oluşturuldu.", "FİNANS & ÖDEME"),
        ("Banka hesap özeti ve aylık harcama dekontları.", "FİNANS & ÖDEME"),
        ("Kredi kartı ekstreniz hazır, asgari ödeme tutarı.", "FİNANS & ÖDEME"),
        ("Ödeme alındı makbuzu, işleminiz başarıyla gerçekleşti.", "FİNANS & ÖDEME"),
        ("Your invoice is ready for payment, please check attachment.", "FİNANS & ÖDEME"),
        ("Payment successful for your recent transaction.", "FİNANS & ÖDEME"),
        ("Elektrik faturası, su faturası, internet faturası ödeme talimatı.", "FİNANS & ÖDEME"),
        ("Vergi dairesinden gelen ödeme bildirimi.", "FİNANS & ÖDEME"),
        ("Maaş bordrosu ve hesap dökümü.", "FİNANS & ÖDEME"),
        ("EFT/Havale bilgilendirmesi: Hesabınıza para girişi oldu.", "FİNANS & ÖDEME"),
        ("Otomatik ödeme talimatınız gerçekleşti.", "FİNANS & ÖDEME"),
        ("Turkcell faturanızın son ödeme tarihi yaklaşıyor.", "FİNANS & ÖDEME"),
        ("Netflix abonelik ödemeniz başarıyla alındı.", "FİNANS & ÖDEME"),
        ("Spotify Premium makbuzu.", "FİNANS & ÖDEME"),
        ("Apple faturası: App Store satın alımı.", "FİNANS & ÖDEME"),
        ("Vergi borcu yapılandırma bilgilendirmesi.", "FİNANS & ÖDEME"),
        ("Kredi taksidi ödeme hatırlatması.", "FİNANS & ÖDEME"),
        ("Hesabınızdan 500 TL para çıkışı olmuştur.", "FİNANS & ÖDEME"),
        ("Kredi başvurunuz onaylandı, detaylar için tıklayın.", "FİNANS & ÖDEME"),
        ("Sigorta poliçeniz yenilenmiştir, ödeme planı ekte.", "FİNANS & ÖDEME"),
        ("Aidat borcunuz bulunmaktadır.", "FİNANS & ÖDEME"),
        ("BES kesintisi ve devlet katkısı bilgilendirmesi.", "FİNANS & ÖDEME"),

        # --- SİSTEM & GÜVENLİK (Güvenlik, Şifre, Doğrulama, Server) ---
        # Eski: TEKNIK_GUVENLIK -> Bu kategori hesap erişimi, kodlar ve sistem sağlığını içerir.
        ("Bilgisayarım açılmıyor, mavi ekran hatası alıyorum.", "SİSTEM & GÜVENLİK"),
        ("Server bağlantısı koptu, acil destek gerekiyor.", "SİSTEM & GÜVENLİK"),
        ("Şifremi unuttum, sıfırlama linki çalışmıyor, yardım edin.", "SİSTEM & GÜVENLİK"),
        ("Google Hesabı: Yeni cihazdan oturum açıldı, siz değil misiniz?", "SİSTEM & GÜVENLİK"),
        ("Doğrulama kodunuz: 123456. Bu kodu kimseyle paylaşmayın.", "SİSTEM & GÜVENLİK"),
        ("Security alert: Suspicious activity detected on your account.", "SİSTEM & GÜVENLİK"),
        ("Your Supabase project is paused due to inactivity.", "SİSTEM & GÜVENLİK"),
        ("GitHub: A first-party GitHub OAuth application authorized.", "SİSTEM & GÜVENLİK"),
        ("2-Step Verification code for your login attempt.", "SİSTEM & GÜVENLİK"),
        ("Password reset request received.", "SİSTEM & GÜVENLİK"),
        ("Güvenlik uyarısı: Hesabınıza şüpheli giriş denemesi.", "SİSTEM & GÜVENLİK"),
        ("Tek kullanımlık şifreniz (OTP): 987654", "SİSTEM & GÜVENLİK"),
        ("E-posta adresiniz değiştirildi, bu işlemi siz yapmadıysanız...", "SİSTEM & GÜVENLİK"),
        ("Antivirüs tarama raporu: Tehdit bulundu.", "SİSTEM & GÜVENLİK"),
        ("Sistem güncellemesi başarıyla tamamlandı.", "SİSTEM & GÜVENLİK"),
        ("API Key limitiniz dolmak üzere.", "SİSTEM & GÜVENLİK"),
        ("AWS Budget Alert: Bütçe aşımı uyarısı.", "SİSTEM & GÜVENLİK"),
        ("Cloudflare: Web siteniz saldırı altında olabilir.", "SİSTEM & GÜVENLİK"),
        ("Hesabınız geçici olarak kilitlendi.", "SİSTEM & GÜVENLİK"),
        ("Verify your email address.", "SİSTEM & GÜVENLİK"),
        ("Database connection failed exception.", "SİSTEM & GÜVENLİK"),
        ("SSL sertifikanızın süresi dolmak üzere.", "SİSTEM & GÜVENLİK"),
        ("Domain name expiration notice.", "SİSTEM & GÜVENLİK"),
        ("Firewall günlük raporu.", "SİSTEM & GÜVENLİK"),

        # --- İŞ & KARİYER (LinkedIn, Başvuru, Mülakat, İK) ---
        ("LinkedIn: Yeni bir iş ilanı sizinle eşleşiyor, hemen başvur.", "İŞ & KARİYER"),
        ("Slack: Yeni mesajınız var, projeyle ilgili güncelleme.", "İŞ & KARİYER"),
        ("Başvurunuz alındı, teşekkürler. İK ekibimiz dönecektir.", "İŞ & KARİYER"),
        ("Mülakat daveti: Yazılım Uzmanı pozisyonu için görüşme.", "İŞ & KARİYER"),
        ("Github: A new pull request has been opened in your repository.", "İŞ & KARİYER"),
        ("Jira: You have been assigned a new issue, priority high.", "İŞ & KARİYER"),
        ("Yeni bağlantınız ile görüşme başlatın, networkünüzü genişletin.", "İŞ & KARİYER"),
        ("Profilinizi kimler görüntüledi? Haftalık istatistikler.", "İŞ & KARİYER"),
        ("Kariyer.net iş başvurusu durumu güncellemesi.", "İŞ & KARİYER"),
        ("Human Resources: Onboarding documents required.", "İŞ & KARİYER"),
        ("Staj başvurunuz hakkında bilgilendirme.", "İŞ & KARİYER"),
        ("Bootcamp eğitimi için kabul aldınız!", "İŞ & KARİYER"),
        ("Sertifika programı: Python ile Veri Bilimi.", "İŞ & KARİYER"),
        ("Tebrikler! Yeni pozisyonunuz için başarılar dileriz.", "İŞ & KARİYER"),
        ("İş teklifi: Senior Developer pozisyonu.", "İŞ & KARİYER"),
        ("Referans kontrolü için aradılar.", "İŞ & KARİYER"),
        ("Coding challenge daveti: HackerRank testi.", "İŞ & KARİYER"),
        ("Yetenek programı başvuruları başladı.", "İŞ & KARİYER"),
        ("Mezuniyet belgeniz e-devlet üzerinden hazırdır.", "İŞ & KARİYER"),
        ("CV inceleme sonucu: Olumlu.", "İŞ & KARİYER"),
        ("Proje teslim tarihi hatırlatması.", "İŞ & KARİYER"),
        ("Freelance iş teklifi: Web sitesi tasarımı.", "İŞ & KARİYER"),
        ("Topluluk kuralları güncellemesi.", "İŞ & KARİYER"),
        ("Eğitim materyalleri ve ders notları.", "İŞ & KARİYER"),

        # --- TOPLANTI & TAKVİM (Zoom, Davet, Calendar, Webinar) ---
        ("Yarınki haftalık toplantı saat 10'da, katılım zorunludur.", "TOPLANTI & TAKVİM"),
        ("Proje değerlendirme toplantısı için müsait misiniz?", "TOPLANTI & TAKVİM"),
        ("Zoom linki: Toplantı katılım bilgileri ve şifre.", "TOPLANTI & TAKVİM"),
        ("Takvim daveti: Pazarlama stratejisi toplantısı.", "TOPLANTI & TAKVİM"),
        ("Google Calendar: Invitation for weekly sync.", "TOPLANTI & TAKVİM"),
        ("Toplantı notları ve alınan kararlar ektedir.", "TOPLANTI & TAKVİM"),
        ("Webinar kaydı ve sunum dosyası.", "TOPLANTI & TAKVİM"),
        ("Microsoft Teams meeting invite.", "TOPLANTI & TAKVİM"),
        ("Toplantı hatırlatması: 15 dakika sonra başlıyor.", "TOPLANTI & TAKVİM"),
        ("Etkinlik daveti: Yıl sonu değerlendirme toplantısı.", "TOPLANTI & TAKVİM"),
        ("Workshop katılım onayı.", "TOPLANTI & TAKVİM"),
        ("Toplantı iptali: Yarınki görüşme ertelendi.", "TOPLANTI & TAKVİM"),
        ("Müsaitlik durumu: Hangi saatler size uygun?", "TOPLANTI & TAKVİM"),
        ("Online seminer: Yapay Zeka Trendleri.", "TOPLANTI & TAKVİM"),
        ("Lütfen toplantı öncesi ekteki raporu inceleyin.", "TOPLANTI & TAKVİM"),
        ("Daily Scrum meeting link.", "TOPLANTI & TAKVİM"),
        ("Sprint Planning toplantısı.", "TOPLANTI & TAKVİM"),
        ("Retrospective toplantısı notları.", "TOPLANTI & TAKVİM"),
        ("1:1 Görüşme daveti.", "TOPLANTI & TAKVİM"),
        ("Yönetim kurulu toplantı gündemi.", "TOPLANTI & TAKVİM"),
        ("Brainstorming session invite.", "TOPLANTI & TAKVİM"),

        # --- ALIŞVERİŞ & KAMPANYA (İndirim, Kargo, Sipariş) ---
        ("Büyük indirim başladı! %50'ye varan fırsatlar sizi bekliyor.", "ALIŞVERİŞ & KAMPANYA"),
        ("Sepetinizde ürün unuttunuz, hemen tamamlayın kargo bedava olsun.", "ALIŞVERİŞ & KAMPANYA"),
        ("Siparişiniz kargoya verildi, takip numarası ektedir.", "ALIŞVERİŞ & KAMPANYA"),
        ("Siparişiniz teslim edildi, iyi günlerde kullanın.", "ALIŞVERİŞ & KAMPANYA"),
        ("Haftanın fırsat ürünleri, elektronik ve giyimde indirim.", "ALIŞVERİŞ & KAMPANYA"),
        ("Black Friday indirimleri başladı, kaçırmayın.", "ALIŞVERİŞ & KAMPANYA"),
        ("Yemeksepeti siparişiniz alındı, hazırlanıyor.", "ALIŞVERİŞ & KAMPANYA"),
        ("Amazon.com.tr sipariş onayı ve tahmini teslimat tarihi.", "ALIŞVERİŞ & KAMPANYA"),
        ("Trendyol: İndirim kuponunuz hesabınıza tanımlandı.", "ALIŞVERİŞ & KAMPANYA"),
        ("Hepsiburada: Efsane Cuma indirimleri.", "ALIŞVERİŞ & KAMPANYA"),
        ("Getir siparişiniz kapıda!", "ALIŞVERİŞ & KAMPANYA"),
        ("LC Waikiki: Yaz sezonu ürünlerinde net %30 indirim.", "ALIŞVERİŞ & KAMPANYA"),
        ("Migros Sanal Market siparişiniz oluşturuldu.", "ALIŞVERİŞ & KAMPANYA"),
        ("Steam: Wishlist'inizdeki bir oyun indirime girdi!", "ALIŞVERİŞ & KAMPANYA"),
        ("Udemy kurslarında en düşük fiyat garantisi.", "ALIŞVERİŞ & KAMPANYA"),
        ("Dominos Pizza: 3 al 1 öde kampanyası.", "ALIŞVERİŞ & KAMPANYA"),
        ("Boyner: Kelebek indirimleri başladı.", "ALIŞVERİŞ & KAMPANYA"),
        ("Sana özel teklif: Premium üyelik ilk ay bedava.", "ALIŞVERİŞ & KAMPANYA"),
        ("Bülten aboneliği: Haftalık teknoloji haberleri.", "ALIŞVERİŞ & KAMPANYA"),
        ("Çekiliş sonucu: Kazananlar listesi.", "ALIŞVERİŞ & KAMPANYA"),
        ("Kargonuz dağıtıma çıktı.", "ALIŞVERİŞ & KAMPANYA"),
        ("Üyelik avantajları ve puan durumu.", "ALIŞVERİŞ & KAMPANYA"),
        ("Sepette ek %10 indirim kazandınız.", "ALIŞVERİŞ & KAMPANYA"),

        # --- SEYAHAT & BİLET (Bilet, Otel, Rezervasyon) ---
        ("Uçuş biletiniz: PNR kodu ve uçuş detayları.", "SEYAHAT & BİLET"),
        ("Otel rezervasyon onayınız, giriş çıkış tarihleri.", "SEYAHAT & BİLET"),
        ("Uber yolculuğunuz nasıldı? Sürücüyü puanlayın.", "SEYAHAT & BİLET"),
        ("Taksi çağırma işleminiz tamamlandı, araç yolda.", "SEYAHAT & BİLET"),
        ("Pegasus uçuş hatırlatması, check-in yapmayı unutmayın.", "SEYAHAT & BİLET"),
        ("THY check-in işleminiz başarıyla tamamlandı.", "SEYAHAT & BİLET"),
        ("Airbnb rezervasyonunuz onaylandı, ev sahibiyle iletişime geçin.", "SEYAHAT & BİLET"),
        ("Booking.com rezervasyon onayı ve otel adresi.", "SEYAHAT & BİLET"),
        ("Martı sürüş özeti ve tutar bilgisi.", "SEYAHAT & BİLET"),
        ("Vize başvurusu randevu onayı.", "SEYAHAT & BİLET"),
        ("Pasaport teslim bilgisi.", "SEYAHAT & BİLET"),
        ("Araç kiralama sözleşmesi.", "SEYAHAT & BİLET"),
        ("Otobüs bileti: Kamil Koç PNR.", "SEYAHAT & BİLET"),
        ("Tripadvisor: Gittiğiniz restoranı değerlendirin.", "SEYAHAT & BİLET"),
        ("Google Maps: Aylık seyahat özetiniz.", "SEYAHAT & BİLET"),
        ("Hava durumu uyarısı: Uçuşunuz etkilenebilir.", "SEYAHAT & BİLET"),
        ("Boarding Pass: Uçuş kartınız hazır.", "SEYAHAT & BİLET"),
        ("Rötar bilgilendirmesi: Uçuşunuz 1 saat gecikmeli.", "SEYAHAT & BİLET"),
        ("Bagaj takip numarası.", "SEYAHAT & BİLET"),
        ("Otel giriş (Check-in) işlemleri hakkında.", "SEYAHAT & BİLET"),

        # --- SOSYAL YAŞAM (Takip, Beğeni, Yorum) ---
        ("Facebook: Birisi fotoğrafına yorum yaptı.", "SOSYAL YAŞAM"),
        ("Instagram: Yeni takipçin var, profili gör.", "SOSYAL YAŞAM"),
        ("Twitter: Senin hakkında bir tweet atıldı, mention.", "SOSYAL YAŞAM"),
        ("Youtube: Abone olduğun kanal yeni video yükledi.", "SOSYAL YAŞAM"),
        ("Arkadaşın seni bir gönderide etiketledi.", "SOSYAL YAŞAM"),
        ("Pinterest: Sana özel öneriler.", "SOSYAL YAŞAM"),
        ("Tiktok: Yeni beğeni ve yorumlar.", "SOSYAL YAŞAM"),
        ("Doğum günü hatırlatması: Bugün arkadaşının doğum günü.", "SOSYAL YAŞAM"),
        ("Etkinlik anımsatıcısı: Konser yarın.", "SOSYAL YAŞAM"),
        ("Arkadaşlık isteği: Tanıyor olabilir misin?", "SOSYAL YAŞAM"),
        ("Mesaj isteği: Birisi sana mesaj göndermek istiyor.", "SOSYAL YAŞAM"),
        ("Grup daveti: Mezunlar grubuna katıl.", "SOSYAL YAŞAM"),
        ("Kimsenin görmediği hikayeni şimdi paylaş.", "SOSYAL YAŞAM"),
        ("Seni rehberine ekleyenleri gör.", "SOSYAL YAŞAM"),
        ("Arkadaşın seninle bir anı paylaştı.", "SOSYAL YAŞAM"),
    ]
    
    X_train = [text for text, label in train_data]
    y_train = [label for text, label in train_data]
    
    # Pipeline (TF-IDF + LinearSVC)
    # LinearSVC metin sınıflandırmada genellikle Naive Bayes'ten daha başarılıdır.
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), stop_words=stop_words, sublinear_tf=True), 
        LinearSVC(random_state=42)
    )
    
    # Modeli Eğit
    model.fit(X_train, y_train)
    
    # Modeli Kaydet
    joblib.dump(model, MODEL_FILE)
    console.print(f"[bold green]Gelişmiş Model (SVM) başarıyla eğitildi ve '{MODEL_FILE}' olarak kaydedildi.[/bold green]")
    return model

def load_model():
    """
    Varsa kayıtlı modeli yükler, yoksa eğitip döndürür.
    """
    if os.path.exists(MODEL_FILE):
        console.print(f"[dim]Kayıtlı model '{MODEL_FILE}' yükleniyor...[/dim]")
        return joblib.load(MODEL_FILE)
    else:
        return train_and_save_model()

# =============================================================================
# ADIM 3: "GÖZLER" KISMI - GMAIL BAĞLANTISI VE MAİL ÇEKME
# =============================================================================

def connect_gmail():
    """
    Gmail IMAP sunucusuna bağlanır ve giriş yapar.
    """
    try:
        mail = imaplib.IMAP4_SSL(IMAP_SERVER, IMAP_PORT)
        mail.login(EMAIL_USER, EMAIL_PASS)
        return mail
    except Exception as e:
        console.print(f"[bold red]Gmail bağlantı hatası:[/bold red] {e}")
        console.print("[red]Lütfen kullanıcı adı ve uygulama şifrenizi kontrol edin.[/red]")
        sys.exit(1)

def get_mail_body(msg):
    """
    Email mesaj nesnesinden düz metin gövdesini (body) çıkarır.
    """
    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            content_disposition = str(part.get("Content-Disposition"))
            
            if content_type == "text/plain" and "attachment" not in content_disposition:
                try:
                    payload = part.get_payload(decode=True)
                    if payload:
                        body = payload.decode()
                except:
                    pass
    else:
        try:
            payload = msg.get_payload(decode=True)
            if payload:
                body = payload.decode()
        except:
            pass
            
    return body

def decode_subject(encoded_subject):
    """
    MIME encoded konu başlığını (örn: =?UTF-8?B?...) okunabilir metne çevirir.
    """
    if not encoded_subject:
        return "(Konu Yok)"
    
    decoded_list = decode_header(encoded_subject)
    subject = ""
    for text, encoding in decoded_list:
        if isinstance(text, bytes):
            try:
                subject += text.decode(encoding if encoding else "utf-8")
            except:
                subject += text.decode("utf-8", errors="ignore")
        else:
            subject += str(text)
    return subject

# =============================================================================
# ADIM 4: "RAPORLAMA" KISMI - ÖZET MAİLİ OLUŞTURMA VE GÖNDERME
# =============================================================================

def send_summary_email(analyzed_emails, subject_text="Günlük Mail Özeti", recipient_email=None):
    """
    Analiz edilen mailleri öncelik sırasına göre raporlar ve kullanıcıya mail atar.
    """
    if not analyzed_emails:
        return

    # Eğer alıcı belirtilmediyse, gönderen (kendisi) alıcı olsun
    target_email = recipient_email if recipient_email else EMAIL_USER

    # HTML İçeriği Oluştur (CSS ve Body ayrıldı, f-string çakışmasını önlemek için)
    html_style = """
    <html>
    <head>
        <style>
            body { font-family: Arial, sans-serif; color: #333; }
            h2 { color: #2c3e50; }
            .high { background-color: #ffebee; border-left: 5px solid #e74c3c; padding: 10px; margin-bottom: 10px; }
            .medium { background-color: #fff3e0; border-left: 5px solid #f39c12; padding: 10px; margin-bottom: 10px; }
            .low { background-color: #e8f5e9; border-left: 5px solid #27ae60; padding: 10px; margin-bottom: 10px; }
            .subject { font-weight: bold; font-size: 14px; }
            .meta { font-size: 12px; color: #7f8c8d; margin-top: 4px;}
            .body-text { font-size: 13px; color: #555; margin-top: 5px; margin-bottom: 5px;}
        </style>
    </head>
    """

    html_body_content = f"""
    <body>
        <h2>📊 {subject_text}</h2>
        <p>Merhaba, asistanınız istediğiniz mailleri derledi:</p>
    """

    for item in analyzed_emails:
        priority_class = "high" if item['priority'] == 1 else "medium" if item['priority'] == 2 else "low"
        priority_label = PRIORITY_LABELS[item['priority']]
        mail_body = item.get('body', '(İçerik yok)')
        
        html_body_content += f"""
        <div class="{priority_class}">
            <div class="subject">{priority_label} | {item['category']}</div>
            <div>{item['subject']}</div>
            <div class="body-text">{mail_body}</div>
            <div class="meta">Kimden: {item['sender']} | {item['mail_date']}</div>
        </div>
        """

    html_body_content += """
    </body>
    </html>
    """
    
    html_content = html_style + html_body_content

    # Mail Gönderme İşlemi
    try:
        msg = MIMEMultipart()
        msg['From'] = EMAIL_USER
        msg['To'] = target_email
        msg['Subject'] = f"{subject_text} - {datetime.now().strftime('%d.%m.%Y')}"
        
        msg.attach(MIMEText(html_content, 'html'))
        
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_USER, EMAIL_PASS)
        server.sendmail(EMAIL_USER, target_email, msg.as_string())
        server.quit()
        
        console.print(f"\n[bold green]✓ Özet rapor başarıyla {target_email} adresine gönderildi.[/bold green]")
        
    except Exception as e:
        console.print(f"\n[bold red]Rapor gönderme hatası:[/bold red] {e}")

import re

# ... (Imports remain the same, adding re if not present)

# =============================================================================
# YARDIMCI FONKSİYONLAR (Entity Extraction)
# =============================================================================

def extract_entities(text):
    """
    Metin içerisinden Tarih ve Para bilgilerini çıkarır.
    """
    entities = {
        "deadline": None,
        "money": None
    }
    
    # PARA ANALİZİ (Örn: 150 TL, 1.250,50 USD, 500€)
    money_pattern = r'(\d+[.,\d]*)\s?(TL|TRY|USD|EUR|Dolar|Euro|€|\$)'
    money_match = re.search(money_pattern, text, re.IGNORECASE)
    if money_match:
        entities["money"] = f"{money_match.group(1)} {money_match.group(2)}"

    # TARİH ANALİZİ (Örn: 15.12.2023, yarın, haftaya)
    # Basit tarih formatları
    date_pattern = r'(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})'
    date_match = re.search(date_pattern, text)
    if date_match:
        entities["deadline"] = date_match.group(1)
    else:
        # Kelime bazlı basit tarama
        text_lower = text.lower()
        if "yarın" in text_lower:
            entities["deadline"] = "Yarın"
        elif "bugün" in text_lower:
            entities["deadline"] = "Bugün"
        elif "haftaya" in text_lower:
            entities["deadline"] = "Haftaya"
        elif "acil" in text_lower:
            entities["deadline"] = "ACİL"

    return entities

# =============================================================================
# ANA FONKSİYON (BACKEND API)
# =============================================================================

from email.utils import parsedate_to_datetime

# ... (Original imports)

# ... (Previous Helper Functions)

def fetch_and_analyze_emails(limit=50):
    """
    Gmail'e bağlanır, sadece YENİ (Birincil/Primary) mailleri çeker, analiz eder.
    Bağlantı hatalarına karşı 3 kez yeniden dener.
    """
    max_retries = 3
    retry_delay = 2 # saniye

    for attempt in range(max_retries):
        try:
            # 1. Modeli Yükle
            clf = load_model()
            
            # 2. Gmail'e Bağlan
            mail = connect_gmail()
            
            # 3. Inbox Seç
            mail.select("INBOX", readonly=True)
            
            # 4. Ara (Sadece Primary/Birincil Kategorisindeki Mailler)
            # X-GM-RAW, Gmail'e özel arama komutları göndermemizi sağlar.
            status, messages = mail.search(None, 'X-GM-RAW', '"category:primary"')
            
            if status != 'OK':
                return []

            mail_ids = messages[0].split()
            # Son 'limit' kadar maili al (En yeniden eskiye)
            mail_ids = mail_ids[-limit:]
            mail_ids = mail_ids[::-1] # Listeyi ters çevir ki en yeni en üstte olsun

            analyzed_emails = []

            for mail_id in mail_ids:
                try:
                    # X-GM-THRID isteği (Thread ID için) ve RFC822 (Gövde için)
                    res, msg_data = mail.fetch(mail_id, "(X-GM-THRID RFC822)")
                    
                    thread_id_hex = None
                    email_body_part = None
                    
                    for response_part in msg_data:
                        if isinstance(response_part, tuple):
                            # Metadata parsing
                            metadata = response_part[0].decode()
                            gm_id_match = re.search(r'X-GM-THRID\s+(\d+)', metadata)
                            if gm_id_match:
                                thread_id_decimal = int(gm_id_match.group(1))
                                thread_id_hex = hex(thread_id_decimal)[2:]

                            msg = email.message_from_bytes(response_part[1])
                            email_body_part = msg
                    
                    if email_body_part:
                        msg = email_body_part
                        subject = decode_subject(msg["Subject"])
                        sender = decode_subject(msg["From"])
                        body = get_mail_body(msg)
                        
                        # TARİH ÇEKME (Mailin Gönderildiği Tarih)
                        try:
                            sent_date = parsedate_to_datetime(msg["Date"])
                            # Format: 12.12.2023 14:30
                            formatted_date = sent_date.strftime("%d.%m.%Y %H:%M")
                        except Exception:
                            formatted_date = "Tarih Yok"

                        full_text = f"{subject} {body}"
                        
                        # TAHMİN
                        prediction = clf.predict([full_text])[0]
                        priority = PRIORITY_MAP.get(prediction, 3)
                        
                        # ENTITY EXTRACTION
                        entities = extract_entities(full_text)
                        
                        # Link Oluşturma
                        mail_link = f"https://mail.google.com/mail/u/0/#inbox/{thread_id_hex}" if thread_id_hex else "https://mail.google.com"

                        analyzed_emails.append({
                            "id": mail_id.decode(),
                            "subject": subject,
                            "sender": sender,
                            "category": prediction,
                            "priority": priority,
                            "deadline": entities["deadline"], # Yapay zeka tahmini (Opsiyonel olarak UI'da birleştirebiliriz)
                            "mail_date": formatted_date,       # Gerçek mail tarihi (User isteği)
                            "money": entities["money"],
                            "link": mail_link,
                            "body": body[:300] + "..." if len(body) > 300 else body, # Rapor için içerik özeti
                            "is_done": False
                        })
                except Exception as e:
                    print(f"Hata (Mail ID: {mail_id}): {e}")
                    continue

            mail.close()
            mail.logout()
            
            return analyzed_emails

        except (imaplib.IMAP4.abort, ConnectionResetError, EOFError) as e:
            console.print(f"[bold red]Bağlantı hatası (Deneme {attempt+1}/{max_retries}):[/bold red] {e}")
            time.sleep(retry_delay)
            if attempt == max_retries - 1:
                # Son denemede de hata verirse boş liste dön veya hatayı fırlat
                console.print("[bold red]Maksimum deneme sayısına ulaşıldı. Gmail bağlantısı kurulamadı.[/bold red]")
                return []
        except Exception as e:
            console.print(f"[bold red]Beklenmedik hata:[/bold red] {e}")
            return []

if __name__ == "__main__":
    # Test amaçlı çalıştırıldığında yine konsola yazsın
    results = fetch_and_analyze_emails(10)
    for item in results:
        print(item)
