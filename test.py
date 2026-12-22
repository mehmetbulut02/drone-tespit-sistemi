import os
import cv2
import numpy as np
import random
import matplotlib.pyplot as plt
import tensorflow as tf
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report

# ============================================================
# AYARLAR
# ============================================================
IMAGE_SIZE = 128
MODEL_PATH = "drone_detection_model_final.h5"

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
TEST_FOLDER = os.path.join(BASE_DIR, "drone_dataset", "test", "drone")

# ============================================================
# CLAHE FİLTRESİ
# ============================================================
def apply_clahe_filter(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

# ============================================================
# MODELİ YÜKLE
# ============================================================
print("Model yükleniyor...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model başarıyla yüklendi.\n")

# ============================================================
# TAHMİN FONKSİYONU
# Preprocessing sırası model.py ile birebir aynı:
#   1. Grayscale oku
#   2. Resize → IMAGE_SIZE x IMAGE_SIZE
#   3. CLAHE uygula
#   4. Normalize (/ 255.0)
#   5. Reshape → (1, H, W, 1)
# ============================================================
def predict_image(img_gray):
    img_resized = cv2.resize(img_gray, (IMAGE_SIZE, IMAGE_SIZE))
    img_clahe   = apply_clahe_filter(img_resized)
    img_norm    = img_clahe / 255.0
    img_input   = img_norm.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 1)
    score       = model.predict(img_input, verbose=0)[0][0]
    label       = "İHA/Drone TESPIT EDILDI" if score > 0.5 else "Drone YOK"
    return label, score

# ============================================================
# GÖRÜNTÜLERİ İŞLE
# ============================================================
results = []
print("Görüntüler işleniyor...")

for filename in os.listdir(TEST_FOLDER):
    image_path = os.path.join(TEST_FOLDER, filename)
    img_gray   = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        continue

    # Görselleştirme için ara adımlar (predict_image ile aynı sıra)
    img_resized = cv2.resize(img_gray, (IMAGE_SIZE, IMAGE_SIZE))
    clahe_img   = apply_clahe_filter(img_resized)
    blurred     = cv2.GaussianBlur(clahe_img, (7, 7), 0)
    edges       = cv2.Canny(clahe_img, 50, 150)

    label, score = predict_image(img_gray)
    results.append((filename, label, score, img_resized, clahe_img, blurred, edges))

print(f"Toplam {len(results)} görüntü işlendi.\n")

# ============================================================
# GÖRSEL SONUÇLAR - 4 PANEL (rastgele 5 örnek)
# ============================================================
sample_results = random.sample(results, min(5, len(results)))

for fname, label, score, original, clahe_img, blurred, edges in sample_results:
    color = 'red' if "TESPIT" in label else 'green'

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    fig.suptitle(
        f"{fname}  |  Tahmin: {label}  (Güven: {score:.3f})",
        fontsize=12, fontweight='bold', color=color
    )

    axes[0].imshow(original,  cmap='gray'); axes[0].set_title("Orijinal");      axes[0].axis('off')
    axes[1].imshow(clahe_img, cmap='gray'); axes[1].set_title("CLAHE");         axes[1].axis('off')
    axes[2].imshow(blurred,   cmap='gray'); axes[2].set_title("Gaussian Blur"); axes[2].axis('off')
    axes[3].imshow(edges,     cmap='gray'); axes[3].set_title("Canny Kenar");   axes[3].axis('off')

    plt.tight_layout()
    plt.show()

# ============================================================
# GÜVENİLİRLİK SKORU DAĞILIMI (Histogram)
# ============================================================
scores = [r[2] for r in results]

plt.figure(figsize=(8, 4))
plt.hist(scores, bins=20, color='steelblue', edgecolor='white')
plt.axvline(0.5, color='red', linestyle='--', label='Karar Eşiği (0.5)')
plt.title("Model Güven Skoru Dağılımı")
plt.xlabel("Tahmin Skoru (0=Drone YOK, 1=Drone VAR)")
plt.ylabel("Görüntü Sayısı")
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# TAHMİN DAĞILIMI - BAR GRAFİĞİ
# ============================================================
drone_var = sum(1 for r in results if r[1] == "İHA/Drone TESPIT EDILDI")
drone_yok = len(results) - drone_var

plt.figure(figsize=(6, 4))
bars = plt.bar(
    ["Drone TESPIT", "Drone YOK"],
    [drone_var, drone_yok],
    color=["crimson", "steelblue"],
    edgecolor='white', linewidth=1.5
)
for bar, val in zip(bars, [drone_var, drone_yok]):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             str(val), ha='center', fontweight='bold')
plt.title("Tahmin Dağılımı")
plt.ylabel("Görüntü Sayısı")
plt.tight_layout()
plt.show()

# ============================================================
# CONFUSION MATRIX
# Test klasöründe gerçek etiketler varsa kullan.
# Klasör yapısı şu şekilde olmalı:
#   test/
#       drone/     ← drone içeren test görüntüleri
#       no_drone/  ← drone içermeyen test görüntüleri
# Yoksa bu bölüm atlanır.
# ============================================================
drone_test_path    = os.path.join(TEST_FOLDER, "drone")
no_drone_test_path = os.path.join(TEST_FOLDER, "no_drone")

if os.path.exists(drone_test_path) and os.path.exists(no_drone_test_path):
    print("\nGerçek etiketlerle Confusion Matrix hesaplanıyor...")
    y_true = []
    y_pred_list = []

    for true_label, folder in enumerate([no_drone_test_path, drone_test_path]):
        for filename in os.listdir(folder):
            img_path = os.path.join(folder, filename)
            img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img_gray is None:
                continue
            _, score = predict_image(img_gray)
            y_true.append(true_label)
            y_pred_list.append(1 if score > 0.5 else 0)

    cm = confusion_matrix(y_true, y_pred_list)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=["Drone YOK", "Drone VAR"],
        yticklabels=["Drone YOK", "Drone VAR"]
    )
    plt.title("Confusion Matrix (Test Seti)", fontsize=13, fontweight='bold')
    plt.ylabel("Gerçek Etiket")
    plt.xlabel("Tahmin Edilen Etiket")
    plt.tight_layout()
    plt.show()

    # Detaylı rapor
    print("\nSınıflandırma Raporu:")
    print(classification_report(y_true, y_pred_list, target_names=["Drone YOK", "Drone VAR"]))

    tn, fp, fn, tp = cm.ravel()
    print(f"  True Positive  (Drone VAR, doğru tespit) : {tp}")
    print(f"  True Negative  (Drone YOK, doğru)        : {tn}")
    print(f"  False Positive (Drone YOK iken VAR dedi) : {fp}")
    print(f"  False Negative (Drone VAR iken YOK dedi) : {fn}  ← kritik hata")
else:
    print("\nNot: Confusion Matrix için test klasöründe 'drone/' ve 'no_drone/' alt klasörleri gerekli.")
    print("     Mevcut durumda sadece güven skoru dağılımı gösterildi.")

# ============================================================
# SONUÇ RAPORU
# ============================================================
print("=" * 50)
print(f"  DRONE TESPIT SİSTEMİ - TEST SONUÇLARI")
print("=" * 50)
print(f"  Toplam görüntü   : {len(results)}")
if len(results) > 0:
    print(f"  Drone TESPIT     : {drone_var} ({drone_var/len(results)*100:.1f}%)")
    print(f"  Drone YOK        : {drone_yok} ({drone_yok/len(results)*100:.1f}%)")
else:
    print("  Hiç görüntü işlenemedi, klasör yolunu kontrol et.")
print(f"  Ort. güven skoru : {np.mean(scores):.3f}")
print("=" * 50)
