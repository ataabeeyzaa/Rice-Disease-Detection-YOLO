from ultralytics import YOLO

# 1. Eğittiğin "En İyi" modeli yükle
# Not: Yolun tam olarak bu olduğundan emin ol (runs klasörü neredeyse orada)
model_path = 'runs/classify/train/weights/best.pt'
model = YOLO(model_path)

# 2. Tahmin edilecek resim (Az önce indirdiğin resim)
# İstersen buraya direkt internet linki (URL) de yapıştırabilirsin!
image_path = 'deneme.jpg' 

print(f"\n🔍 Şu resim inceleniyor: {image_path} ...")

# 3. Tahmin Yap (Prediction)
results = model(image_path)

# 4. Sonuçları Temiz Bir Şekilde Yazdır
# YOLO bize karışık bir veri döndürür, içinden lazım olanı alalım:
top_class_index = results[0].probs.top1         # Kazanan sınıfın numarası
class_name = results[0].names[top_class_index]  # Kazanan sınıfın ismi (Örn: BrownSpot)
confidence = results[0].probs.top1conf.item()   # Emin olma oranı (0.0 - 1.0 arası)

print("\n" + "="*40)
print(f"🧠 MODEL KARARI:  {class_name.upper()}")
print(f"📊 GÜVEN ORANI:   %{confidence * 100:.2f}")
print("="*40 + "\n")