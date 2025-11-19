import splitfolders
from ultralytics import YOLO
import os

# --- AYARLAR (Senin Klasör Yapına Göre) ---
# Senin resimdeki klasörün (GİRDİ)
input_folder = "datasets/rice_data" 

# Kodun oluşturacağı düzenli klasör (ÇIKTI - YOLO burayı kullanacak)
output_folder = "datasets/rice_ready" 

def main():
    # 1. ADIM: Klasörleri Otomatik Böl (Train: %80, Val: %20)
    print(f"📂 Veriler '{input_folder}' konumundan alınıp ayrıştırılıyor...")
    
    # seed=1337: Her seferinde aynı şekilde karıştır (Bilimsel tutarlılık için)
    # ratio=(.8, .2): %80 Eğitim, %20 Doğrulama
    splitfolders.ratio(input_folder, output=output_folder, 
                       seed=1337, ratio=(.8, .2), group_prefix=None, move=False)
    
    print("✅ Veri seti ayrıştırıldı! Yeni klasör: datasets/rice_ready")

    # 2. ADIM: YOLO Eğitimini Başlat (Overfitting Korumalı)
    print("\n🚀 Eğitim başlıyor... (Overfitting önlemleri devrede)")
    
    # Modeli yükle (Small model - Nano'dan biraz daha zeki)
    model = YOLO('yolov8s-cls.pt') 

    results = model.train(
        data=output_folder,   # Ayrıştırılmış klasörü kullanıyoruz
        epochs=40,            # Epoch sayısını artırdık (Erken durdurma var nasılsa)
        imgsz=224,            # Hız ve performans dengesi için 224
        patience=5,           # ÖNEMLİ: 5 tur boyunca iyileşme olmazsa eğitimi bitir
        batch=16,             # RAM durumuna göre 8 veya 32 yapabilirsin
        dropout=0.3,          # ÖNEMLİ: Ezberlemeyi önlemek için %30 unutkanlık
        augment=True,         # Yolo'nun kendi augmentation'ını aç
        exist_ok=True         # Klasör varsa hata verme
    )

    print("🏁 İŞLEM TAMAMLANDI!")
    print(f"En iyi modelin şurada kayıtlı: runs/classify/train/weights/best.pt")

if __name__ == '__main__':
    main()