import os
import shutil
import random

# ============================================================
# AYARLAR
# Yol, bu dosyanın bulunduğu klasöre göre otomatik hesaplanır.
# "birds" ve "airplane" klasörlerini proje klasörünün içine koyun.
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Kuş ve uçak görsellerinin olduğu klasörler
BIRDS_DIR    = os.path.join(BASE_DIR, "birds")
AIRPLANE_DIR = os.path.join(BASE_DIR, "airplane")

# YOLO dataset klasörü
YOLO_TRAIN_IMAGES = os.path.join(BASE_DIR, "yolo_dataset", "images", "train")
YOLO_TRAIN_LABELS = os.path.join(BASE_DIR, "yolo_dataset", "labels", "train")
YOLO_VAL_IMAGES   = os.path.join(BASE_DIR, "yolo_dataset", "images", "val")
YOLO_VAL_LABELS   = os.path.join(BASE_DIR, "yolo_dataset", "labels", "val")

# Her klasörden kaç görsel eklensin (fazlası eğitimi yavaşlatır)
MAX_PER_CLASS = 300
TRAIN_RATIO   = 0.8

# ============================================================
# FONKSİYON: Görselleri kopyala + boş txt oluştur
# Boş txt = "bu görselde drone yok" anlamına gelir
# ============================================================
def add_background_images(source_dir, class_name):
    if not os.path.exists(source_dir):
        print(f"UYARI: Klasör bulunamadı → {source_dir}")
        return 0

    # Görsel dosyalarını bul
    images = [f for f in os.listdir(source_dir)
              if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

    if not images:
        print(f"UYARI: {source_dir} içinde görsel bulunamadı")
        return 0

    # Rastgele seç (MAX_PER_CLASS kadar)
    random.shuffle(images)
    selected = images[:MAX_PER_CLASS]

    # Train/val ayır
    split_idx     = int(len(selected) * TRAIN_RATIO)
    train_images  = selected[:split_idx]
    val_images    = selected[split_idx:]

    count = 0

    for img_file in train_images:
        src = os.path.join(source_dir, img_file)
        # Dosya adı çakışmasın diye class_name prefix ekle
        new_name = f"bg_{class_name}_{img_file}"
        dst_img  = os.path.join(YOLO_TRAIN_IMAGES, new_name)
        dst_txt  = os.path.join(YOLO_TRAIN_LABELS,
                                os.path.splitext(new_name)[0] + '.txt')

        shutil.copy(src, dst_img)
        open(dst_txt, 'w').close()  # Boş txt → drone yok
        count += 1

    for img_file in val_images:
        src = os.path.join(source_dir, img_file)
        new_name = f"bg_{class_name}_{img_file}"
        dst_img  = os.path.join(YOLO_VAL_IMAGES, new_name)
        dst_txt  = os.path.join(YOLO_VAL_LABELS,
                                os.path.splitext(new_name)[0] + '.txt')

        shutil.copy(src, dst_img)
        open(dst_txt, 'w').close()
        count += 1

    print(f"{class_name}: {len(train_images)} eğitim + {len(val_images)} doğrulama eklendi")
    return count

# ============================================================
# ÇALIŞTIR
# ============================================================
print("Background görselleri ekleniyor...\n")

total = 0
total += add_background_images(BIRDS_DIR,    "bird")
total += add_background_images(AIRPLANE_DIR, "airplane")

print(f"\nToplam {total} background görseli eklendi.")
print("Şimdi python yolo_train.py çalıştırabilirsin!")