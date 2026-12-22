# Görüntü İşleme Tabanlı Drone Tespit Sistemi

Fotoğraf, video ve canlı kamera görüntüsünde drone (İHA) tespit eden, web arayüzlü bir bilgisayarlı görü projesi. Üniversite görüntü işleme dersi kapsamında geliştirilmiştir.

Sistem iki model kullanır:

- **CNN sınıflandırıcı:** Görüntüde drone var mı yok mu sorusuna cevap verir.
- **YOLOv8n nesne tespiti:** Drone'un görüntüdeki yerini bounding box ile işaretler.


> <img width="1919" height="909" alt="arayuz" src="https://github.com/user-attachments/assets/c472f04c-d29e-494b-a957-0761505aa9a8" />


## Özellikler

- Görsel yükleme: orijinal görüntü, CLAHE filtreli görüntü, CNN skoru ve YOLO bounding box çıktısı
- Video analizi: işlenen kareler canlı akar, ilerleme çubuğu ve drone tespit edilen kare sayısı gösterilir
- Canlı kamera: webcam akışında YOLO ile gerçek zamanlı tespit
- Tarayıcı üzerinden kullanım (Flask)

## Yöntem

### 1. Ön işleme: CLAHE

Görüntüler gri tonlamaya çevrilir, 128x128 boyutuna getirilir ve CLAHE (Contrast Limited Adaptive Histogram Equalization, `clipLimit=2.0`, `tileGridSize=8x8`) uygulanır. Amaç, düşük kontrastlı (puslu, bulutlu, loş) görüntülerde drone'un hatlarını belirginleştirmektir.

<img width="1891" height="818" alt="Ekran görüntüsü 2026-12-21 231215" src="https://github.com/user-attachments/assets/7bd037fe-4209-4628-a148-5ce712de65f2" />


### 2. CNN modeli (`model.py`)

- 3 evrişim bloğu (32, 64, 128 filtre), her blokta Conv2D + BatchNormalization + MaxPooling
- Dense(128) + Dropout(0.5) + sigmoid çıkış (ikili sınıflandırma)
- Optimizer: Adam (lr=0.001), kayıp: binary crossentropy
- EarlyStopping, ModelCheckpoint ve TensorBoard kullanıldı
- Sınıf dengesizliği için **class weight** (`{0: 1.0, 1: 2.0}`) uygulandı

### 3. YOLOv8n modeli

- Kaggle'daki [Drone Dataset (UAV)](https://www.kaggle.com/datasets/dasmehdixtr/drone-dataset-uav) kullanıldı: 1097 görüntü (877 eğitim, 220 doğrulama)
- Etiketler Pascal VOC (XML) formatındaydı, `xml_to_yolo.py` ile YOLO formatına (TXT) dönüştürüldü
- Yalnızca drone içeren veriyle eğitilen model uçak gibi nesnelere de "drone" dediği için, `add_background.py` ile kuş ve uçak görselleri **boş etiketli negatif örnek** olarak eklendi ve model yeniden eğitildi
- Eğitim: `yolov8n.pt` başlangıç ağırlığı, 30 epoch, 640 piksel, batch 8

<img width="1919" height="906" alt="Ekran görüntüsü 2026-12-21 230406" src="https://github.com/user-attachments/assets/62c0a3f6-6a2c-45d1-a380-1da8cd03ed1f" />


## Sonuçlar

### CNN (test seti: 1301 görüntü, 119 tanesi drone)

| Metrik | Değer |
|---|---|
| Doğruluk | %96,08 |
| Drone sınıfı precision | %78 |
| Drone sınıfı recall | %79 |
| Drone sınıfı F1 | %79 |
| Yanlış negatif (drone'u kaçırma) | 25 |
| Yanlış pozitif (yanlış alarm) | 26 |

Class weight uygulanmadan önceki modelde drone recall'ı %67, yanlış negatif sayısı 39 idi. Class weight ile recall artarken yanlış alarm sayısı 13'ten 26'ya çıktı; yani daha fazla drone yakalamak için daha fazla yanlış alarm kabul edildi.

Veri setinde drone dışı görüntüler çoğunlukta olduğu için doğruluk tek başına yanıltıcıdır. Bu yüzden recall ve F1 skoru esas alınmıştır.

### YOLOv8n

| Metrik | Değer |
|---|---|
| mAP50 | %94.85 |
| Precision | %97.30 |
| Recall | %87.50 |

## Sınırlamalar

Bu bir ders projesidir, üretim sistemi değildir.

- **Veri sınırlı:** Yaklaşık 600 drone görseli ve tek bir kaynaktan gelen YOLO verisi kullanıldı. Farklı ortam, mesafe ve aydınlatmada (özellikle kameradan canlı görüntüde) tespit başarısı düşebilir.
- **Test verisi sızıntısı riski:** `no_drone` görüntülerinin artırılmış kopyaları rastgele bölmeden önce veri setine eklendiği için, aynı kaynak görüntünün kopyaları hem eğitim hem test setine düşmüş olabilir. CNN doğruluğu bu yüzden gerçek performanstan iyimser olabilir.
- Data augmentation yalnızca çoğunluk sınıfına (`no_drone`) uygulandı. Bu dengesizliği azaltmaz, dengesizlik class weight ile ele alındı.
- Drone recall'ı %79'dur; drone'ların yaklaşık beşte biri kaçırılmaktadır.
- Canlı kamera hızı (FPS) ölçülmedi. TensorFlow, Windows'ta GPU kullanmadığı için CPU üzerinde çalışır.

## Proje Yapısı

```
Goruntu_proje/
├── app.py                 # Flask arka ucu (CNN + YOLO)
├── model.py               # CNN eğitimi
├── test.py                # CNN testi ve grafikler
├── xml_to_yolo.py         # Pascal VOC XML -> YOLO TXT dönüştürücü
├── add_background.py      # Negatif örnek (kuş/uçak) ekleme
├── yolo_train.py          # YOLOv8 eğitimi
├── templates/
│   └── index.html         # Web arayüzü
├── drone_detection_model_final.h5   # Eğitilmiş CNN
└── yolo_runs/drone_yolo/weights/best.pt   # Eğitilmiş YOLO
```

Veri setleri (`drone_dataset/`, `drone_dataset_uav/`, `yolo_dataset/`) boyutları nedeniyle depoya eklenmemiştir.

## Kurulum

Python 3.10 veya üzeri önerilir.

```bash
pip install tensorflow ultralytics flask opencv-python numpy scikit-learn matplotlib seaborn
```

## Kullanım

### Hazır modellerle uygulamayı çalıştırma

`drone_detection_model_final.h5` ve `yolo_runs/drone_yolo/weights/best.pt` dosyalarının yerinde olduğundan emin olun, ardından:

```bash
python app.py
```

Tarayıcıda `http://127.0.0.1:5000` adresini açın.

<img width="1919" height="908" alt="Ekran görüntüsü 2026-12-21 231759" src="https://github.com/user-attachments/assets/39a08007-1bc3-4298-be7b-9cff6514831c" />
<img width="1919" height="900" alt="Ekran görüntüsü 2026-12-21 231421" src="https://github.com/user-attachments/assets/e8eed9fa-a0ed-4431-9386-3572d81535ad" />


### Modelleri baştan eğitme

1. **CNN:** Verinizi `drone_dataset/dataset/drone` ve `drone_dataset/dataset/no_drone` klasörlerine koyun, sonra `python model.py` çalıştırın.
2. **YOLO:**
   - Kaggle veri setini indirin.
   - `xml_to_yolo.py` içindeki `SOURCE_DIR` ve `OUTPUT_DIR` yollarını kendi bilgisayarınıza göre düzenleyip çalıştırın.
   - İsteğe bağlı olarak kuş ve uçak görselleriyle `add_background.py` çalıştırın (yolları yine düzenleyin).
   - `yolo_train.py` içindeki yolları düzenleyip çalıştırın.

> `xml_to_yolo.py`, `yolo_train.py` ve `add_background.py` içindeki dosya yolları dosyanın başında sabit olarak tanımlıdır; çalıştırmadan önce kendi klasör yapınıza göre değiştirin.

## Kullanılan Teknolojiler

Python, TensorFlow/Keras, Ultralytics YOLOv8, OpenCV, scikit-learn, Flask, HTML/CSS/JavaScript
