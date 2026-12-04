# Smart Library – Vision Detection Module

Kütüphane kamera görüntüsünden **insanları** ve **yer tutma / kişisel eşyaları** (sırt çantası, el çantası, laptop, tablet, klavye, mouse, telefon, kulaklık, şarj aleti, kitap, defter, kalem, kalemlik, suluk/termos, bardak, ceket/mont, atkı, şemsiye, cüzdan) **özel model eğitmeden** tespit eden görüntü işleme modülü.

Masa/sandalye çokgenleri **Frontend/Backend** tarafında dinamik yönetilebilir; ayrıca istenirse çalışma anında (`POST /desks` veya `--desks`) doğrudan bu modül içinde `cv2.pointPolygonTest` ile masa doluluk hesabı da yapılabilir.

---

## Mimari & Kullanılan Teknikler

- **Model:** Ön-eğitimli açık sözlüklü `yoloe-11l-seg.pt` (özel veri etiketleme / eğitim gerektirmez, yeni eşya adı `vision/settings.py` dosyasına eklenerek anında tanınır).
- **2x2 Parçalı Tarama (SAHI):** Tam kare (`1280px`) + %15 örtüşmeli 2x2 dilim (`960px`, tek GPU batch'i) birleştirilerek uzak masalardaki küçük eşyalar yüksek doğrulukla yakalanır.
- **Arka Plan & Giysi Eleme:** Çöp kutusu, çöp poşeti, priz, ofis sandalyesi ve masa bölmesi negatif sınıf olarak elenir; kişinin üzerinde giydiği ceket yerine yalnızca boş sandalyeye bırakılan ceket raporlanır.
- **Çok Kareli Yumuşatma (`TemporalSmoother`):** Ardışık karelerde IoU tabanlı takip (`track_id`), EMA kutu yumuşatma, 2 kare onay / 3 kare kapanma toleransı ile titreme önlenir.
- **Canlı Kamera & Sorunsuz Kayıt (`CameraStream`):** Arka plan okuma iş parçacığı (sıfır tampon gecikmesi), otomatik yeniden bağlanma, asenkron 1-FPS yapay zekâ çıkarımı + akıcı canlı önizleme/kayıt ve `Ctrl+C` durumunda bile bozulmayan güvenli MP4 kapatma.
- **Asenkron Yayıncı:** Backend çevrimdışı veya yavaş olsa bile kamera akışı ve video kaydı asla donmaz.

---

## Doğrulanan Test & Performans Sonuçları (RTX 3050 Laptop GPU)

10 gerçek 1080p kütüphane karesi üzerinde (`samples/eval_ground_truth.json`, `python tools/evaluate_accuracy.py`):

| Model | Süre | İnsan (P / R / F1) | Eşya (P / R / F1) | Genel (P / R / F1) |
|---|---|---|---|---|
| `yolov8n.pt` (ilk baseline) | `34,1 ms` | `1.00 / 1.00 / 1.00` | `0.90 / 0.31 / 0.46` | `0.94 / 0.41 / 0.57` |
| `yolo11l.pt` (kapalı sınıf COCO) | `76,6 ms` | `1.00 / 1.00 / 1.00` | `0.90 / 0.32 / 0.47` | `0.94 / 0.43 / 0.59` |
| `YOLOE-11L` (tam kare) | `120,4 ms` | `1.00 / 1.00 / 1.00` | `0.91 / 0.66 / 0.76` | `0.93 / 0.71 / 0.81` |
| **`YOLOE-11L + 2x2 SAHI` (FİNAL)** | **`343,3 ms`** | **`1.00 / 1.00 / 1.00`** | **`0.92 / 0.76 / 0.83`** | **`0.93 / 0.80 / 0.86`** |

- **GPU Bellek (VRAM):** Tam kare `444 MB` | 2x2 SAHI `863 MB` / `4096 MB` (maksimum **~3.1 FPS**, gereken **1 FPS** için ~3× hız payı).

---

## Klasör Yapısı

```
smart-library/
├── main.py                        # Video / canlı kamera / RTSP / tek resim ana çalıştırıcı
├── serve.py                       # Backend/Frontend için çok iş parçacıklı HTTP API
├── vision/
│   ├── settings.py                # Model, aranan eşyalar, eşik değerleri
│   ├── camera.py                  # Gecikmesiz & otomatik yeniden bağlanan canlı kamera okuyucu
│   ├── detector.py                # YOLOE + 2x2 parçalı tarama + arka plan/giysi eleme
│   ├── smoother.py                # Çok kareli IoU takip & titreme önleme
│   ├── publisher.py               # 1 FPS JSON çıktısı (JSONL / asenkron HTTP POST / stdout)
│   ├── desk_mapper.py             # Opsiyonel point-in-polygon masa eşleştirme
│   └── visualizer.py              # Kutu, track_id, anchor, masa durumu & REC göstergesi
├── tools/
│   ├── evaluate_accuracy.py       # Precision / Recall / F1 karşılaştırması (Task 11)
│   ├── evaluate_pipeline.py       # Hız (p50/p95), FPS, VRAM ve takip stabilite ölçümü (Task 10)
│   ├── roi_selector.py            # Etkileşimli OpenCV masa poligonu çizim aracı
│   ├── verify_rois.py             # Poligon görsel doğrulama
│   └── ...                        # Video analiz, kare çıkarma ve model kıyaslama araçları
├── tests/test_pipeline.py         # Otomatik uçtan uca doğrulama testleri (6/6 PASS)
├── samples/
│   ├── demo_60s.jsonl             # Backend geliştirme için 60 sn gerçek 1-FPS JSON verisi
│   └── eval_ground_truth.json     # 10 karelik doğrulanmış ground-truth etiketleri
└── config/desks_config.json       # (Opsiyonel) masa poligonları
```

---

## Çalıştırma Komutları

Python ortamı GPU (CUDA) destekli olarak `D:\venvs\smart-library` konumunda kuruludur.

```powershell
# 1) CANLI WEBCAM: Önizleme + canlı kayıt + 1 FPS JSON (R: kayıt başlat/durdur, S: fotoğraf, Q: çık)
D:\venvs\smart-library\Scripts\python main.py --source 0 --show --save-video runs/live_annotated.mp4 --save-raw runs/live_raw.mp4

# 2) CANLI IP KAMERA (RTSP) -> Backend'e 1 FPS asenkron HTTP POST
D:\venvs\smart-library\Scripts\python main.py --source rtsp://KULLANICI:SIFRE@IP:554/stream --webhook http://localhost:8000/api/vision/detections --show

# 3) KAYITLI VİDEO: 1 FPS analiz + işaretli demo video ve JSONL üret
D:\venvs\smart-library\Scripts\python main.py --source library_video.mp4 --save-video runs/demo.mp4

# 4) REST API SUNUCUSU (Backend/Frontend entegrasyonu için)
D:\venvs\smart-library\Scripts\python serve.py --port 8001

# 5) DOĞRULUK & HIZ ÖLÇÜMLERİ VE OTOMATİK TESTLER
D:\venvs\smart-library\Scripts\python tools/evaluate_accuracy.py
D:\venvs\smart-library\Scripts\python tools/evaluate_pipeline.py --jsonl samples/demo_60s.jsonl
D:\venvs\smart-library\Scripts\python tests/test_pipeline.py
```

---

## REST API Uç Noktaları (`serve.py`)

| Metot & Yol | Açıklama |
|---|---|
| `GET /health` | Sunucu durumu, aktif model, GPU bilgisi ve yüklü masa sayısı |
| `GET /latest` | En son işlenen karenin JSON tespit çıktısı |
| `POST /detect` | Gövdede ham JPEG/PNG gönder → JSON tespit çıktısı al (`?smooth=1` ile takip aktif) |
| `POST /desks` | Çalışma anında dinamik masa poligonu güncelle (`{"desks": [...]}`) |
| `POST /reset` | Takip ID'lerini sıfırla (kamera değiştirildiğinde) |

---

## Backend & Frontend JSON Formatı

```json
{
  "timestamp": "2026-12-04T09:20:01+00:00",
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
    }
  ]
}
```

### Yeni eşya eklemek
Eğitim gerekmez. [vision/settings.py](vision/settings.py) içindeki `PROMPT_TO_LABEL` sözlüğüne İngilizce eşya adını eklemeniz yeterlidir (ör. `"calculator": "calculator"`).
