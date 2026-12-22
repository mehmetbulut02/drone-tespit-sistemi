import os
import xml.etree.ElementTree as ET
import shutil
import random

# ============================================================
# AYARLAR
# Yollar, bu dosyanın bulunduğu klasöre göre otomatik hesaplanır.
# Kaggle'dan indirdiğiniz veri setini "drone_dataset_uav" adıyla
# proje klasörünün içine koymanız yeterlidir.
# ============================================================
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR  = os.path.join(BASE_DIR, "drone_dataset_uav")  # XML + PNG'lerin olduğu klasör
OUTPUT_DIR  = os.path.join(BASE_DIR, "yolo_dataset")       # Oluşturulacak YOLO dataseti

TRAIN_RATIO = 0.8   # %80 eğitim, %20 test

# ============================================================
# KLASÖR YAPISI OLUŞTUR
# yolo_dataset/
#     images/train/   images/val/
#     labels/train/   labels/val/
# ============================================================
for split in ['train', 'val']:
    os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

print("Klasörler oluşturuldu.")

# ============================================================
# XML → YOLO TXT DÖNÜŞTÜRME
# Pascal VOC formatı: <xmin> <ymin> <xmax> <ymax> (piksel)
# YOLO formatı: class cx cy w h (0-1 arası normalize)
# ============================================================
def xml_to_yolo(xml_path, img_w, img_h):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []

    for obj in root.findall('object'):
        # Sadece drone sınıfı — class id = 0
        cls_id = 0

        bndbox = obj.find('bndbox')
        if bndbox is None:
            continue

        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)

        # Normalize et
        cx = (xmin + xmax) / 2 / img_w
        cy = (ymin + ymax) / 2 / img_h
        w  = (xmax - xmin) / img_w
        h  = (ymax - ymin) / img_h

        # Sınır kontrolü (0-1 arası olmalı)
        cx = max(0, min(1, cx))
        cy = max(0, min(1, cy))
        w  = max(0, min(1, w))
        h  = max(0, min(1, h))

        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    return lines

# ============================================================
# TÜM XML DOSYALARINI İŞLE
# ============================================================
xml_files = [f for f in os.listdir(SOURCE_DIR) if f.endswith('.xml')]
print(f"\nToplam {len(xml_files)} XML dosyası bulundu.")

# Eşleşen PNG dosyalarını bul
pairs = []
for xml_file in xml_files:
    base = os.path.splitext(xml_file)[0]
    # PNG, JPG veya JPEG uzantısını dene
    for ext in ['.png', '.jpg', '.jpeg', '.PNG', '.JPG']:
        img_file = base + ext
        img_path = os.path.join(SOURCE_DIR, img_file)
        if os.path.exists(img_path):
            pairs.append((xml_file, img_file))
            break

print(f"Eşleşen görüntü-XML çifti: {len(pairs)}")

if len(pairs) == 0:
    print("HATA: Hiç eşleşen dosya bulunamadı! Klasör yolunu kontrol et.")
    exit()

# ============================================================
# TRAIN / VAL AYIR
# ============================================================
random.shuffle(pairs)
split_idx   = int(len(pairs) * TRAIN_RATIO)
train_pairs = pairs[:split_idx]
val_pairs   = pairs[split_idx:]

print(f"Eğitim: {len(train_pairs)} | Doğrulama: {len(val_pairs)}")

# ============================================================
# DÖNÜŞTÜR VE KOPYALA
# ============================================================
import cv2

skipped = 0
converted = 0

for split, pair_list in [('train', train_pairs), ('val', val_pairs)]:
    for xml_file, img_file in pair_list:
        xml_path = os.path.join(SOURCE_DIR, xml_file)
        img_path = os.path.join(SOURCE_DIR, img_file)

        # Görüntü boyutunu oku
        img = cv2.imread(img_path)
        if img is None:
            print(f"Atlandı (okunamadı): {img_file}")
            skipped += 1
            continue

        img_h, img_w = img.shape[:2]

        # XML → YOLO
        yolo_lines = xml_to_yolo(xml_path, img_w, img_h)
        if not yolo_lines:
            print(f"Atlandı (bounding box yok): {xml_file}")
            skipped += 1
            continue

        # Dosyaları kopyala
        base = os.path.splitext(img_file)[0]

        shutil.copy(img_path, os.path.join(OUTPUT_DIR, 'images', split, img_file))

        txt_path = os.path.join(OUTPUT_DIR, 'labels', split, base + '.txt')
        with open(txt_path, 'w') as f:
            f.write('\n'.join(yolo_lines))

        converted += 1

print(f"\nDönüştürme tamamlandı!")
print(f"  Başarılı : {converted}")
print(f"  Atlanan  : {skipped}")
print(f"  Çıktı    : {OUTPUT_DIR}")

# ============================================================
# drone.yaml OLUŞTUR
# ============================================================
yaml_content = f"""# Drone YOLO Dataset
path: {OUTPUT_DIR}
train: images/train
val:   images/val

nc: 1
names:
  0: drone
"""

yaml_path = os.path.join(OUTPUT_DIR, 'drone.yaml')
with open(yaml_path, 'w') as f:
    f.write(yaml_content)

print(f"\ndrone.yaml oluşturuldu: {yaml_path}")
print("\nArtık yolo_train.py'yi çalıştırabilirsin!")