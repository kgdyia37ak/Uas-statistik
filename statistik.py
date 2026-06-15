import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =====================================================
# 1. BACA FILE CSV
# =====================================================

df = pd.read_csv("data_kb_sulteng_2024.csv")

print("=== 5 Baris Pertama Data ===")
print(df.head())

print("\n=== Info Dataset ===")
print(df.info())

# =====================================================
# 2. MEMBUAT TOTAL PESERTA KB
# =====================================================

df["TOTAL_KB"] = (
    df["KONDOM (JUMLAH )"] +
    df["SUNTIK (JUMLAH )"] +
    df["PIL (JUMLAH )"] +
    df["AKDR (JUMLAH )"] +
    df["MOP (JUMLAH )"] +
    df["MOW (JUMLAH )"] +
    df["IMPLAN (JUMLAH )"] +
    df["MAL (JUMLAH )"]
)

# =====================================================
# 3. MEMBUAT KATEGORI
# =====================================================

df["Category"] = pd.qcut(
    df["TOTAL_KB"],
    q=3,
    labels=["Low", "Moderate", "High"]
)

print("\n=== Jumlah Data per Kategori ===")
print(df["Category"].value_counts())

# =====================================================
# 4. VISUALISASI DATA
# =====================================================

# Grafik 1
plt.figure(figsize=(6, 4))

df["Category"].value_counts().plot(
    kind="bar",
    color=["#f28b82", "#fbbc04", "#34a853"]
)

plt.title("Jumlah Data per Kategori Peserta KB")
plt.xlabel("Kategori")
plt.ylabel("Jumlah")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("grafik_kategori.png")
plt.show()

print("Grafik 1 disimpan!")

# =====================================================
# Grafik 2
# =====================================================

plt.figure(figsize=(7, 4))

sns.boxplot(
    data=df,
    x="Category",
    y="IMPLAN (JUMLAH )",
    order=["Low", "Moderate", "High"],
    hue="Category",
    legend=False
)

plt.title("Jumlah Peserta KB Implan per Kategori")
plt.xlabel("Kategori")
plt.ylabel("Jumlah Peserta")

plt.tight_layout()

plt.savefig("grafik_implan.png")
plt.show()

print("Grafik 2 disimpan!")

# =====================================================
# Grafik 3
# =====================================================

plt.figure(figsize=(7, 4))

sns.boxplot(
    data=df,
    x="Category",
    y="SUNTIK (JUMLAH )",
    order=["Low", "Moderate", "High"],
    hue="Category",
    legend=False
)

plt.title("Jumlah Peserta KB Suntik per Kategori")
plt.xlabel("Kategori")
plt.ylabel("Jumlah Peserta")

plt.tight_layout()

plt.savefig("grafik_suntik.png")
plt.show()

print("Grafik 3 disimpan!")

# =====================================================
# 5. FITUR DAN TARGET
# =====================================================

fitur = [
    "KONDOM (JUMLAH )",
    "SUNTIK (JUMLAH )",
    "PIL (JUMLAH )",
    "AKDR (JUMLAH )",
    "MOP (JUMLAH )",
    "MOW (JUMLAH )",
    "IMPLAN (JUMLAH )",
    "MAL (JUMLAH )"
]

X = df[fitur]
y = df["Category"]

# =====================================================
# LABEL ENCODING
# =====================================================

le = LabelEncoder()

y = le.fit_transform(y)

print("\n=== Label setelah di-encode ===")
print("Kelas asli :", le.classes_)
print("Kelas angka:", list(range(len(le.classes_))))

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nJumlah data latih : {len(X_train)}")
print(f"Jumlah data uji   : {len(X_test)}")

# =====================================================
# STANDARISASI
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================================================
# MEMBUAT DAN MELATIH MODEL SVM
# =====================================================

model = SVC(
    kernel="rbf",
    C=10,
    gamma=0.1,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel SVM selesai dilatih!")

# =====================================================
# PREDIKSI
# =====================================================

y_prediksi = model.predict(X_test)

# =====================================================
# EVALUASI MODEL
# =====================================================

akurasi = accuracy_score(y_test, y_prediksi)

print("\n=== Hasil Evaluasi Model ===")
print(f"Akurasi : {akurasi * 100:.2f}%")

print("\n=== Classification Report ===")

print(
    classification_report(
        y_test,
        y_prediksi,
        labels=[0, 1, 2],
        target_names=le.classes_,
        zero_division=0
    )
)

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_test,
    y_prediksi,
    labels=[0, 1, 2]
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=le.classes_,
    yticklabels=le.classes_
)

plt.title("Confusion Matrix - Prediksi Peserta KB")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")

plt.tight_layout()

plt.savefig("grafik_confusion_matrix.png")
plt.show()

print("Grafik Confusion Matrix disimpan!")

# =====================================================
# STATISTIK TAMBAHAN DENGAN NUMPY
# =====================================================

rata_rata = np.mean(df["TOTAL_KB"])
maksimum = np.max(df["TOTAL_KB"])
minimum = np.min(df["TOTAL_KB"])

print("\n=== Statistik Total Peserta KB ===")
print(f"Rata-rata : {rata_rata:.2f}")
print(f"Maksimum  : {maksimum}")
print(f"Minimum   : {minimum}")

# =====================================================
# KESIMPULAN
# =====================================================

print("\n")
print("=" * 45)
print("  KESIMPULAN")
print("=" * 45)
print("  Model     : SVM (kernel RBF)")
print(f"  Akurasi   : {akurasi * 100:.2f}%")
print(f"  Data latih: {len(X_train)} sampel")
print(f"  Data uji  : {len(X_test)} sampel")
print(f"  Kelas     : {', '.join(le.classes_)}")
print("=" * 45)