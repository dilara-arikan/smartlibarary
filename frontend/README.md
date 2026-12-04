# KütüphaneGöz — Frontend & Backend Entegrasyon Dokümanı

Akıllı kütüphane masa doluluk takibi ve 30 dk yer işgali önleme sisteminin **Web Arayüzü (Frontend)** modülü.  
Bu doküman, **Vision (YOLOE)** → **Backend (FastAPI)** → **Frontend** üçlüsünün sorunsuz birleşmesi için gerekli veri sözleşmesini (API + WebSocket + JSON formatları) tanımlar.

---

## 1. Sistem Akışı

```
[Vision (YOLOE)]  ──POST /api/vision/detections (1 FPS)──►  [Backend (FastAPI)]  ──WS / REST──►  [Frontend (app/)]
                                                                    │
                                                            desks_config.json
                                                            + 30 dk durum makinesi
                                                            + SQLite veritabanı
```

* **Vision modülü** her saniye `POST http://localhost:8000/api/vision/detections` adresine tespit edilen `person` / `item` kutularını gönderir (detay: `../README.md`).
* **Backend modülü** gelen tespitleri `desks_config.json` masa poligonlarıyla eşleştirir, 30 dk (demo için ayarlanabilir) geri sayım durum makinesini çalıştırır, olayları veritabanına kaydeder ve aşağıdaki uçlardan Frontend'e sunar.
* **Frontend modülü** şu an offline demo verisiyle (`data/timeline.js`) bağımsız çalışır; Backend hazır olduğunda aynı arayüz canlı API/WebSocket'e bağlanacaktır.

---

## 2. Frontend'de Hazır Olan Özellikler (`app/`)

| Dosya | Açıklama |
| :--- | :--- |
| `index.html` | Uygulama kabuğu: açılıp kapanabilen sol navigasyon, 4 görünüm (**Genel Bakış**, **Kat Planı / Öğrenci Ekranı**, **Canlı Kamera**, **Analitik & Olaylar**) ve sağdan açılan **Masa İnceleyici** çekmecesi |
| `editor.html` + `editor.js` | Kamera görüntüsü üzerinde fareyle poligon çizme / köşe sürükleme / masa adlandırma editörü (`desks_config.json` üretir) |
| `app.js` | Video/kamera üstü canvas çizimi (masa bölgeleri + YOLO kutuları), fiziksel sıralara göre otomatik mimari kat planı, kaydırmalı & yakınlaştırmalı doluluk grafiği, olay kaydı, toast uyarıları ve görevli masa sıfırlama |
| `style.css` | Koyu tema, responsive tasarım, masa/sandalye silüetleri ve opsiyonel `assets/` görsel yuvaları |
| `baslat.py` + `baslat.bat` | Yerel test başlatıcı (HTTP Range destekli sunucu + geçici `/api/desks` kayıt ucu) |

### Yerel Önizleme (Demo Modu)
`app/baslat.bat` dosyasına çift tıklayın (veya `python app/baslat.py`). Tarayıcıda otomatik olarak açılır.

---

## 3. Backend'den Beklenen API Sözleşmesi (Base URL: `http://localhost:8000`)

> **CORS Notu:** Frontend farklı porttan çalışabileceği için Backend'de CORS (`allow_origins=["*"]`) açık olmalıdır.

### 3.1. Vision Modülünden Veri Alma (Vision → Backend)
Vision modülü her saniye şu adrese `POST` atar (modelcinin `README.md` dokümanından):

* **`POST /api/vision/detections`**
  * Gelen alanlar: `timestamp`, `image_size: {width, height}`, `detections: [{category, label, confidence, bbox, bbox_norm, anchor, anchor_norm, track_id, frames_seen}]`
  * **Önemli eşleştirme notu (`pointPolygonTest`):**
    * `category == "person"` için oturma alanı noktası: `cx = (x1 + x2) / 2`, `cy = y1 + 0.75 * (y2 - y1)` (veya `anchor`).
    * `category == "item"` için yüksek nesnelerin (çanta, şişe, mont) üst çizgiden taşmaması adına **taban noktası** önerilir: `cx = (x1 + x2) / 2`, `cy = y1 + 0.72 * (y2 - y1)`.

---

### 3.2. Masa Sınırları Yönetimi (`editor.html` ↔ Backend)

* **`GET /api/desks/config`** — Kayıtlı masa poligonlarını döndürür (`desks_config.json` içeriği):
```json
{
  "image_size": [1920, 1080],
  "desks": [
    {
      "id": 1,
      "name": "Masa 1",
      "map": { "row": 1, "col": 0 },
      "polygon": [[593, 421], [856, 375], [899, 599], [680, 638]]
    }
  ]
}
```
* **`POST /api/desks/config`** — Editörden gelen yeni `desks` listesini kaydeder ve canlı poligon eşleştiricisini anında günceller:
```json
// İstek gövdesi
{ "desks": [ ... ], "limit": 1800 }

// Yanıt (200 OK)
{ "ok": true, "count": 13 }
```

---

### 3.3. Canlı Masa Durumları (Backend → Frontend)

Tercihen **`WS /ws/live`** (her 1 saniyede veya durum değişiminde push), alternatif olarak **`GET /api/live`** (polling).

#### Masa Durum Değerleri (`state` enum — birebir bu stringler kullanılmalı):
| Değer | Anlamı | Arayüz Rengi |
| :--- | :--- | :--- |
| `"BOS"` | Kişi yok, eşya yok | Yeşil (müsait) |
| `"DOLU"` | Masada kişi var | Kırmızı (aktif) |
| `"MOLA"` | Kişi yok, eşya var → geri sayım aktif | Sarı (geri sayım) |
| `"SURE_DOLDU"` | Kişi yok, eşya var ve süre doldu → boş kabul edilir | Camgöbeği (oturulabilir) |

#### Canlı Veri Paketi Formatı:
```json
{
  "timestamp": "2026-12-02T13:15:42+03:00",
  "limit_sec": 1800,
  "image_size": { "width": 1920, "height": 1080 },
  "desks": [
    {
      "id": 1,
      "name": "Masa 1",
      "state": "MOLA",
      "person": false,
      "items": ["backpack", "bottle"],
      "remaining_sec": 1640,
      "overdue_sec": 0,
      "since_sec": 160
    },
    {
      "id": 2,
      "name": "Masa 2",
      "state": "DOLU",
      "person": true,
      "items": ["laptop"],
      "remaining_sec": null,
      "overdue_sec": null,
      "since_sec": 420
    },
    {
      "id": 11,
      "name": "Masa 4",
      "state": "SURE_DOLDU",
      "person": false,
      "items": ["backpack"],
      "remaining_sec": 0,
      "overdue_sec": 464,
      "since_sec": 2264
    }
  ],
  "boxes": [
    { "category": "person", "label": "person", "confidence": 0.78, "bbox": [920, 340, 1110, 560] },
    { "category": "item", "label": "jacket", "confidence": 0.42, "bbox": [1160, 355, 1340, 510] }
  ],
  "events": [
    {
      "id": 42,
      "timestamp": "2026-12-02T13:13:02+03:00",
      "desk_id": 1,
      "desk_name": "Masa 1",
      "from": "DOLU",
      "to": "MOLA",
      "items": ["backpack", "bottle"]
    }
  ]
}
```
* **Notlar:**
  * `remaining_sec`: Yalnızca `MOLA` durumunda kalan saniye (`limit_sec` → `0`), diğer durumlarda `null` veya `0`.
  * `overdue_sec`: Yalnızca `SURE_DOLDU` durumunda sürenin ne kadar aşıldığı (saniye), diğer durumlarda `0` veya `null`.
  * `since_sec`: Masanın mevcut durumda kaç saniyedir bulunduğu.
  * `events`: En yeni üstte olacak şekilde son ~50 durum değişimi (görevli sıfırlaması için `"to": "RESET"`).

---

### 3.4. Görevli Manuel Sıfırlama (Frontend → Backend)

Görevli, Masa İnceleyici'deki **"Masayı Boşalt (Görevli)"** butonuna bastığında çağrılır:

* **`POST /api/desks/{desk_id}/reset`**
  * Backend o masanın sayacını sıfırlar, durumunu `"BOS"` yapar (masadaki eşya alınana veya yeni kişi oturana kadar geçersiz kılar) ve olay kaydına `"to": "RESET"` ekler.
  * Yanıt (`200 OK`): `{ "ok": true, "desk_id": 1 }`

---

### 3.5. Doluluk Grafiği Geçmişi (Backend → Frontend)

Frontend'deki kaydırmalı **Doluluk Zaman Çizelgesi** grafiği için zaman serisi:

* **`GET /api/stats/history?minutes=60`**
```json
{
  "total_desks": 13,
  "points": [
    { "timestamp": "2026-12-02T13:00:00+03:00", "BOS": 10, "DOLU": 2, "MOLA": 1, "SURE_DOLDU": 0 },
    { "timestamp": "2026-12-02T13:01:00+03:00", "BOS": 9,  "DOLU": 2, "MOLA": 1, "SURE_DOLDU": 1 }
  ]
}
```

---

### 3.6. Canlı Kamera Görüntüsü (Opsiyonel)

* **`GET /api/stream`** — `multipart/x-mixed-replace` (MJPEG) canlı kamera akışı.  
  * Video üzerine kutu/poligon çizimini **Frontend canvas** yaptığı için akışın ham (çizimsiz) gelmesi yeterlidir.

---

## 4. Desteklenen Eşya Etiketleri (Vision ↔ Backend ↔ Frontend)

Vision modülünden (`vision/settings.py`) gelen İngilizce etiketler Backend'den aynen geçirilebilir; Türkçe çeviri ve ikon eşleştirmesi Frontend tarafında yapılır:

`person`, `backpack`, `bag`, `handbag`, `suitcase`, `laptop`, `tablet`, `keyboard`, `mouse`, `phone`, `cell phone`, `headphones`, `charger`, `book`, `notebook`, `pen`, `pencil_case`, `bottle`, `cup`, `jacket`, `scarf`, `umbrella`, `wallet`

---

## 5. Durum Makinesi Referans Kuralları

Test videomuzda (`KUTUPHANEVID_20261130_162230.mp4`) kararlı çalışan önerilen parametreler (`../masa_analiz.py` dosyasında çalışan referans kod mevcuttur):

* **Kişi kaybolma toleransı (`GRACE_ABSENT`):** `12 sn` (kısa eğilme/gizlenmelerde mola saymaz, kalkınca ~12 sn içinde molaya geçer).
* **Kişi gelme onayı (`GRACE_PRESENT`):** `4 sn` (yanından yürüyüp geçen kişi masayı dolu saymaz).
* **Geri sayım süresi (`limit_sec`):** Gerçek ortamda `1800 sn` (30 dk), demo/sunumda `60 sn` (1 dk) olacak şekilde yapılandırılabilir olmalı.
