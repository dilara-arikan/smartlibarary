# Smart Library – Vision Detection Module

Kütüphane kamera görüntüsünden **insanları** ve **yer tutma / kişisel eşyaları** (sırt çantası, el çantası, laptop, tablet, klavye, mouse, telefon, kulaklık, şarj aleti, kitap, defter, kalem, kalemlik, suluk/termos, bardak, ceket/mont, atkı, şemsiye, cüzdan) **özel model eğitmeden** tespit eden görüntü işleme modülü.

Masa/sandalye çokgenleri **frontend/backend** tarafında yönetildiği için bu modül doğrudan her nesnenin konumunu (piksel + 0..1 normalize koordinat + anchor noktası) ve kararlı takip ID'sini üretir.

---

## Mimari & Kullanılan Teknikler

- **Model:** Ön-eğitimli açık sözlüklü `yoloe-11l-seg.pt` (özel veri etiketleme / eğitim gerektirmez, yeni eşya adı `vision/settings.py` dosyasına eklenerek anında tanınır).
- **2x2 Parçalı Tarama (SAHI):** Tam kare (`1280px`) + %15 örtüşmeli 2x2 dilim (`960px`) birleştirilerek uzak masalardaki küçük eşyalar (suluk, klavye, kalem, kapalı laptop) yüksek doğrulukla yakalanır.
- **Arka Plan Eleme:** Çöp kutusu, çöp poşeti, ofis sandalyesi, masa ve priz gibi sabit arka plan nesneleri negatif sınıf olarak elenir.
- **Çok Kareli Yumuşatma (`TemporalSmoother`):** Ardışık karelerde IoU tabanlı takip + çoğunluk oyu ile tek karelik titreme ve yanlış alarmlar önlenir.
- **Hız:** NVIDIA RTX 3050 GPU üzerinde ~310–350 ms/kare (**~3 FPS** — gereken 1 FPS akış için fazlasıyla yeterli).

---

## Klasör Yapısı

```
smart-library/
├── main.py                    # Ana çalıştırma dosyası (video / kamera / RTSP / tek resim)
├── serve.py                   # Backend için hazır HTTP API (POST /detect, GET /health)
├── vision/
│   ├── settings.py            # Model, aranan eşyalar, eşik değerleri
│   ├── detector.py            # YOLOE + 2x2 parçalı tarama + arka plan eleme
│   ├── smoother.py            # Çok kareli takip & titreme önleme
│   ├── publisher.py           # 1 FPS JSON çıktısı (JSONL / HTTP POST / stdout)
│   ├── desk_mapper.py         # (Opsiyonel) desks_config.json verilirse masa eşleştirme
│   └── visualizer.py          # Kutu, track_id ve anchor görselleştirme
├── tools/                     # Kıyaslama, kare çıkarma ve yardımcı araçlar
├── config/desks_config.json   # (Opsiyonel) masa poligonları
├── models/                    # İndirilen .pt ve CLIP dosyaları
└── runs/                      # Çıktılar (JSONL, demo videolar, testler)
```

---

## Kurulum & Çalıştırma

Python ortamı GPU (CUDA) destekli olarak `D:\venvs\smart-library` konumunda kuruludur.

```powershell
# 1) Video üzerinde 1 FPS çalıştır + JSONL ve işaretli demo video üret
D:\venvs\smart-library\Scripts\python main.py --source library_video.mp4 --save-video runs/demo.mp4

# 2) Tek bir kare üzerinde dene
D:\venvs\smart-library\Scripts\python main.py --source data/frames/frame_0700.jpg --save-image runs/out.jpg

# 3) Canlı kameradan (0) veya IP kameradan (rtsp://...) Backend'e 1 FPS HTTP POST gönder
D:\venvs\smart-library\Scripts\python main.py --source 0 --webhook http://localhost:8000/api/vision/detections --show

# 4) İstek-cevap (REST API) modunda çalıştır
D:\venvs\smart-library\Scripts\python serve.py --port 8001
```

---

## Backend & Frontend Entegrasyon Formatı (JSON)

Her saniye üretilen (veya `POST /detect` ile dönen) JSON formatı:

```json
{
  "timestamp": "2026-12-02T09:20:01+00:00",
  "frame_index": 12,
  "video_time_sec": 12.0,
  "image_size": { "width": 1920, "height": 1080 },
  "inference_ms": 318.4,
  "summary": {
    "person_count": 2,
    "item_count": 5,
    "item_labels": ["backpack", "bag", "bottle", "jacket", "laptop"]
  },
  "detections": [
    {
      "category": "person",
      "label": "person",
      "confidence": 0.72,
      "bbox": [454, 241, 560, 412],
      "bbox_norm": [0.2365, 0.2231, 0.2917, 0.3815],
      "anchor": [507, 412],
      "anchor_norm": [0.2641, 0.3815],
      "track_id": 1,
      "frames_seen": 12
    },
    {
      "category": "item",
      "label": "jacket",
      "confidence": 0.34,
      "bbox": [585, 360, 685, 480],
      "bbox_norm": [0.3047, 0.3333, 0.3568, 0.4444],
      "anchor": [635, 420],
      "anchor_norm": [0.3307, 0.3889],
      "track_id": 5,
      "frames_seen": 12
    }
  ]
}
```

### Alanların anlamı (Backend için)
- `category`: `"person"` veya `"item"` (masa durumu hesabında tek bakışta ayrım için).
- `label`: Eşya türü (`person`, `backpack`, `bag`, `laptop`, `tablet`, `keyboard`, `mouse`, `phone`, `headphones`, `charger`, `book`, `notebook`, `pen`, `pencil_case`, `bottle`, `cup`, `jacket`, `scarf`, `umbrella`, `wallet`).
- `bbox` / `bbox_norm`: `[x1, y1, x2, y2]` piksel ve `0..1` oran koordinatları (frontend hangi ekran boyutunda çiziyorsa `bbox_norm` ile doğrudan eşleşir).
- `anchor` / `anchor_norm`: Poligon kontrolü (`pointPolygonTest`) için hazır nokta — insanlarda alt-orta nokta (oturma alanı), eşyalarda kutu merkezi.
- `track_id` & `frames_seen`: Aynı nesnenin ardışık karelerdeki sabit kimliği ve kaç saniyedir orada olduğu.

### Yeni eşya eklemek
Eğitim gerekmez. [vision/settings.py](vision/settings.py) içindeki `PROMPT_TO_LABEL` sözlüğüne İngilizce eşya adını eklemeniz yeterlidir (ör. `"sunglasses": "glasses"`).
