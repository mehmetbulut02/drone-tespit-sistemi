import os
import cv2
import numpy as np
import datetime
import shutil
import gc
import matplotlib.pyplot as plt
import tensorflow as tf
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ============================================================
# GPU KULLANIMINI KONTROL ET
# ============================================================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"GPU kullanılabilir: {gpus[0].name} ({len(logical_gpus)} mantıksal GPU)")
    except RuntimeError as e:
        print(f"GPU ayarlanırken hata oluştu: {e}")
else:
    print("GPU bulunamadı, CPU ile çalışılıyor.")


# ============================================================
# BELLEK TEMİZLEME
# ============================================================
def clear_memory():
    gc.collect()
    tf.keras.backend.clear_session()
    print("Bellek temizlendi.")


# ============================================================
# AYARLAR
# Taşınabilir path yapısı — script nerede çalışırsa çalışsın
# ============================================================
IMAGE_SIZE = 128

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "drone_dataset", "dataset")
TEST_FOLDER = os.path.join(BASE_DIR, "drone_dataset", "test", "drone")
OUTPUT_DRONE = os.path.join(BASE_DIR, "drone_dataset", "predicted_drone")
OUTPUT_CLEAN = os.path.join(BASE_DIR, "drone_dataset", "predicted_clean")


# ============================================================
# CLAHE FİLTRESİ
# ============================================================
def apply_clahe_filter(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


# ============================================================
# ÖRNEK FİLTRELİ GÖRÜNTÜ GÖSTER
# ============================================================
def show_filtered_example(image_path):
    original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if original is None:
        print(f"Görüntü okunamadı: {image_path}")
        return
    filtered = apply_clahe_filter(original)

    plt.figure(figsize=(10, 4))
    plt.suptitle("CLAHE Filtre Etkisi - Drone Görüntüsü", fontsize=13, fontweight='bold')

    plt.subplot(1, 2, 1)
    plt.title("Orijinal Görüntü")
    plt.imshow(original, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("CLAHE Filtreli")
    plt.imshow(filtered, cmap='gray')
    plt.axis('off')

    plt.tight_layout()
    plt.show()


ornek_gorsel = os.path.join(DATASET_PATH, "drone", os.listdir(os.path.join(DATASET_PATH, "drone"))[0])
show_filtered_example(ornek_gorsel)


# ============================================================
# ADIM 1 — DATA AUGMENTATION (eğitimden ÖNCE)
# Sınıf dengesizliğini gidermek için no_drone sınıfına
# ek veri üretilir. Eğitim bu verilerle yapılacak.
# ============================================================
save_dir = os.path.join(DATASET_PATH, "no_drone_augmented")
os.makedirs(save_dir, exist_ok=True)

no_drone_path = os.path.join(DATASET_PATH, "no_drone")
augmenter = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3]
)

# Daha önce augment edilmişse tekrar üretme
if len(os.listdir(save_dir)) == 0:
    print("\nAugmentation başlıyor...")
    for filename in os.listdir(no_drone_path):
        img_path = os.path.join(no_drone_path, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = apply_clahe_filter(img)
        img = img.reshape((1, IMAGE_SIZE, IMAGE_SIZE, 1))
        i = 0
        for batch in augmenter.flow(img, batch_size=1, save_to_dir=save_dir,
                                    save_prefix='aug_nodrone', save_format='jpg'):
            i += 1
            if i >= 5:
                break
    print("Augmentation tamamlandı.")
else:
    print(f"Augmented klasör zaten mevcut ({len(os.listdir(save_dir))} görüntü), atlanıyor.")

# Augmented örnek göster
augmented_files = os.listdir(save_dir)
if augmented_files:
    sample_aug_path = os.path.join(save_dir, augmented_files[0])
    sample_aug = cv2.imread(sample_aug_path, cv2.IMREAD_GRAYSCALE)
    plt.figure(figsize=(5, 5))
    plt.imshow(sample_aug, cmap='gray')
    plt.title("Augmentation Örneği - no_drone")
    plt.axis('off')
    plt.show()


# ============================================================
# ADIM 2 — VERİYİ YÜKLE (augmented veriler dahil)
# ============================================================
data = []
labels = []

for label, category in enumerate(["no_drone", "drone"]):
    folder_path = os.path.join(DATASET_PATH, category)
    print(f"Yükleniyor: {category} ({len(os.listdir(folder_path))} görüntü)")
    for filename in os.listdir(folder_path):
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            img = apply_clahe_filter(img)
            img = img / 255.0
            img = img.reshape(IMAGE_SIZE, IMAGE_SIZE, 1)
            data.append(img)
            labels.append(label)

# Augmented no_drone verilerini ekle
print(f"\nAugmented no_drone verileri ekleniyor...")
for filename in os.listdir(save_dir):
    img_path = os.path.join(save_dir, filename)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = apply_clahe_filter(img)
        img = img / 255.0
        img = img.reshape(IMAGE_SIZE, IMAGE_SIZE, 1)
        data.append(img)
        labels.append(0)

data   = np.array(data)
labels = np.array(labels)

print(f"\nToplam görüntü: {len(data)}")
print(f"  Drone VAR : {np.sum(labels == 1)}")
print(f"  Drone YOK : {np.sum(labels == 0)}")


# ============================================================
# ADIM 3 — VERİYİ AYIR (%80 eğitim, %20 test)
# ============================================================
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42, stratify=labels
)
print(f"\nEğitim seti: {len(x_train)} | Test seti: {len(x_test)}")


# ============================================================
# ADIM 4 — CNN MODELİ
# ============================================================
clear_memory()

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_SIZE, IMAGE_SIZE, 1)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()


# ============================================================
# ADIM 5 — CALLBACKS & EĞİTİM
# ============================================================
log_dir = os.path.join("logs", "fit", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
os.makedirs(log_dir, exist_ok=True)

early_stop  = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint  = ModelCheckpoint("best_drone_model.h5", save_best_only=True, monitor='val_accuracy')
tensorboard = TensorBoard(log_dir=log_dir, histogram_freq=1)

print("\nModel eğitimi başlıyor...")
class_weight = {
    0: 1.0,   # no_drone — normal ağırlık
    1: 2.0    # drone — 2 kat önemli say
}

history = model.fit(
    x_train, y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop, checkpoint, tensorboard],
    class_weight=class_weight
)

model.save("drone_detection_model_final.h5")
print("Model kaydedildi: drone_detection_model_final.h5")


# ============================================================
# ADIM 6 — GRAFİKLER (Doğruluk & Kayıp)
# ============================================================
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'],     label='Eğitim',     color='steelblue')
plt.plot(history.history['val_accuracy'], label='Doğrulama',  color='orange')
plt.title("Doğruluk Grafiği")
plt.xlabel("Epoch")
plt.ylabel("Doğruluk")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'],     label='Eğitim Kaybı',    color='steelblue')
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı', color='orange')
plt.title("Kayıp Grafiği")
plt.xlabel("Epoch")
plt.ylabel("Kayıp")
plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# ADIM 7 — TEST DEĞERLENDİRMESİ + CONFUSION MATRIX
# ============================================================
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"\n{'='*40}")
print(f"Test Doğruluğu : {accuracy * 100:.2f}%")
print(f"Test Kaybı     : {loss:.4f}")
print(f"{'='*40}")

# Tahminler
y_pred_prob = model.predict(x_test, verbose=0).flatten()
y_pred      = (y_pred_prob > 0.5).astype(int)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=["Drone YOK", "Drone VAR"],
    yticklabels=["Drone YOK", "Drone VAR"]
)
plt.title("Confusion Matrix", fontsize=13, fontweight='bold')
plt.ylabel("Gerçek Etiket")
plt.xlabel("Tahmin Edilen Etiket")
plt.tight_layout()
plt.show()

# Precision / Recall / F1
print("\nSınıflandırma Raporu:")
print(classification_report(y_test, y_pred, target_names=["Drone YOK", "Drone VAR"]))

# Confusion matrix değerlerini ayrıca yazdır
tn, fp, fn, tp = cm.ravel()
print(f"  True Positive  (Drone VAR, doğru tespit) : {tp}")
print(f"  True Negative  (Drone YOK, doğru)        : {tn}")
print(f"  False Positive (Drone YOK iken VAR dedi) : {fp}")
print(f"  False Negative (Drone VAR iken YOK dedi) : {fn}  ← kritik hata")


# ============================================================
# ADIM 8 — GÖRSELLERİ SINIFLANDIR VE KOPYALA
# ============================================================
def predict_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Görsel okunamadı: {image_path}")
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = apply_clahe_filter(img)
    img = img / 255.0
    img = img.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 1)
    score = model.predict(img, verbose=0)[0][0]
    label = "İHA/Drone TESPIT EDILDI" if score > 0.5 else "Drone YOK"
    return label, score


def classify_and_copy_images(test_folder, output_drone_folder, output_clean_folder):
    os.makedirs(output_drone_folder, exist_ok=True)
    os.makedirs(output_clean_folder, exist_ok=True)

    for filename in os.listdir(test_folder):
        image_path = os.path.join(test_folder, filename)
        try:
            result, score = predict_image(image_path)
            if result == "İHA/Drone TESPIT EDILDI":
                shutil.copy(image_path, os.path.join(output_drone_folder, filename))
                print(f"✓ DRONE: {filename} (skor: {score:.3f})")
            else:
                shutil.copy(image_path, os.path.join(output_clean_folder, filename))
                print(f"  temiz: {filename} (skor: {score:.3f})")
        except Exception as e:
            print(f"{filename} → HATA: {e}")


classify_and_copy_images(TEST_FOLDER, OUTPUT_DRONE, OUTPUT_CLEAN)

# Tahmin dağılımı grafikleri
drone_count = len(os.listdir(OUTPUT_DRONE))
clean_count = len(os.listdir(OUTPUT_CLEAN))

plt.figure(figsize=(6, 4))
bars = plt.bar(
    ["Drone TESPIT", "Drone YOK"],
    [drone_count, clean_count],
    color=["crimson", "steelblue"],
    edgecolor='white', linewidth=1.5
)
for bar, val in zip(bars, [drone_count, clean_count]):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             str(val), ha='center', fontweight='bold')
plt.title("Tahmin Sonuçları - Sütun Grafiği")
plt.ylabel("Görüntü Sayısı")
plt.tight_layout()
plt.show()

if drone_count + clean_count > 0:
    plt.figure(figsize=(6, 6))
    plt.pie(
        [drone_count, clean_count],
        labels=["Drone TESPIT", "Drone YOK"],
        colors=["crimson", "steelblue"],
        autopct='%1.1f%%',
        startangle=140
    )
    plt.title("Tahmin Sonuçları - Pasta Grafiği")
    plt.show()
else:
    print("Pasta grafiği için yeterli veri yok.")

clear_memory()
print("\nİşlem tamamlandı.")
