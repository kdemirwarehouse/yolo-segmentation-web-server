# 🎯 YOLO Segmentation Web Server

Gerçek zamanlı nesne segmentasyonu yapan Flask tabanlı web uygulaması.  
**YOLO11m-seg** modelini kullanarak yüklenen görsellerde nesneleri tespit eder, maskeler ve istatistiklerini gösterir.

---

## 📸 Ekran Görüntüleri

### Ana Sayfa
![Ana Sayfa](docs/screenshots/homepage.png)

### Analiz Sonuçları
![Analiz Sonuçları](docs/screenshots/results.png)

---

## ✨ Özellikler

- 🖼️ Sürükle & bırak görüntü yükleme (PNG, JPG, BMP, GIF — maks. 10 MB)
- 🤖 YOLO11m-seg ile instance segmentation
- 📊 Tespit istatistikleri: toplam nesne, benzersiz sınıf, ort./maks. güven skoru
- 📋 Sınıf dağılım tablosu (adet, ortalama güven, maksimum güven)
- 🎨 Renkli segmentasyon maskeleri ve güven etiketleri

---

## 🚀 Kurulum

### 1. Repoyu klonla
```bash
git clone https://github.com/KULLANICI_ADIN/yolo-segmentation.git
cd yolo-segmentation
```

### 2. Sanal ortam oluştur (önerilir)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Bağımlılıkları yükle
```bash
pip install -r requirements.txt
```

### 4. Model ağırlığını indir
```bash
python -c "from ultralytics import YOLO; YOLO('yolo11m-seg.pt')"
```
İndirilen `.pt` dosyasını `weights/` klasörüne taşı:
```
weights/yolo11m-seg.pt
```

### 5. Uygulamayı başlat
```bash
python app.py
```

Tarayıcıda aç: [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## 📁 Proje Yapısı

```
yolo-segmentation/
│
├── app.py                  # Flask uygulaması, model ve route'lar
│
├── templates/
│   └── index.html          # Ana sayfa (UI)
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│
├── uploads/                # Geçici yükleme klasörü (Git'e dahil değil)
│   └── .gitkeep
│
├── weights/                # Model ağırlıkları (Git'e dahil değil)
│   └── .gitkeep
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔌 API

### `GET /`
Ana sayfa.

### `POST /upload`
Görüntü yükle ve segmentasyon yaptır.

**Form Data:** `file` — görüntü dosyası

**Yanıt:**
```json
{
  "success": true,
  "original_image":   "data:image/png;base64,...",
  "processed_image":  "data:image/png;base64,...",
  "detected_objects": [
    { "class": "car", "confidence": 0.94, "bbox": [x1, y1, x2, y2] }
  ],
  "total_objects": 2
}
```

### `GET /health`
Model durumunu kontrol et.

---

## 🛠️ Gereksinimler

| Paket | Versiyon |
|---|---|
| Python | ≥ 3.10 |
| Flask | ≥ 3.0 |
| OpenCV | ≥ 4.9 |
| Ultralytics | ≥ 8.2 |
| NumPy | ≥ 1.26 |

---

## 📝 Lisans

MIT License — dilediğiniz gibi kullanabilirsiniz.
