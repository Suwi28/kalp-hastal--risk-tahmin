import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, learning_curve
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

#Veri seti
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
cols = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]
df = pd.read_csv(url, names=cols, na_values="?")

#ikili hedef değişken
df["target"] = (df["target"] > 0).astype(int)

print(f"Toplam Kayıt: {df.shape[0]}, Sütun Sayısı: {df.shape[1]}")
print("Eksik Değerler:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nSınıf Dağılımı:\n", df["target"].value_counts())

#eğitim/test bölme(%80/%20)
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print(f"\nEğitim Kümesi: {X_train.shape[0]} | Test Kümesi: {X_test.shape[0]}")

#keşifsel veri analizi
plt.figure(figsize=(6, 4))
ax = sns.countplot(x=y_train, palette=["#2E86AB", "#D9534F"])
plt.title("Eğitim Kümesi Hedef Sınıf Dağılımı (n=242)")
plt.xlabel("Sınıf (0: Sağlıklı, 1: Kalp Hastalığı Riski)")
plt.ylabel("Kayıt Sayısı")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                ha="center", va="bottom", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("eda_sinif_dagilimi.png", dpi=150)
plt.close()

train_eda = X_train.copy()
train_eda["target"] = y_train
plt.figure(figsize=(10, 8))
sns.heatmap(train_eda.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Eğitim Kümesi Korelasyon Isı Haritası")
plt.tight_layout()
plt.savefig("eda_korelasyon.png", dpi=150)
plt.close()

#ön işleme pipeline
numeric_features = ["age", "trestbps", "chol", "thalach", "oldpeak"]
categorical_features = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), categorical_features)
])

#Hiperparametre seçimi ve model karşılaştırma
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

models = {
    "Dummy (Temel Model)": (
        DummyClassifier(strategy="most_frequent"),
        {}
    ),
    "Lojistik Regresyon": (
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        {
            "model__C": [0.01, 0.1, 1, 10],
            
        }
    ),
    "SVM (SVC)": (
        SVC(probability=True, random_state=RANDOM_STATE),
        {
            "model__C": [0.1, 1, 10],
            "model__gamma": ["scale", "auto", 0.01, 0.1],
            "model__kernel": ["rbf", "linear"]
        }
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {
            "model__n_estimators": [50, 100, 200],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_split": [2, 5]
        }
    )
}

results = []
best_estimators = {}

print("\n" + "="*75)
print("5-KATLI ÇAPRAZ DOĞRULAMA (CV) SONUÇLARI (SADECE EĞİTİM KÜMESİ)")
print("="*75)

for name, (estimator, param_grid) in models.items():
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])
    t0 = time.time()
    grid = GridSearchCV(
        pipe,
        param_grid=param_grid,
        cv=cv,
        scoring={"f1": "f1", "roc_auc": "roc_auc"},
        refit="roc_auc",
        n_jobs=-1
    )
    grid.fit(X_train, y_train)
    elapsed = time.time() - t0

    best_idx = grid.best_index_
    auc_mean = grid.cv_results_["mean_test_roc_auc"][best_idx]
    auc_std = grid.cv_results_["std_test_roc_auc"][best_idx]
    f1_mean = grid.cv_results_["mean_test_f1"][best_idx]
    f1_std = grid.cv_results_["std_test_f1"][best_idx]

    best_estimators[name] = grid.best_estimator_
    results.append({
        "Model": name,
        "Best Params": grid.best_params_,
        "CV ROC-AUC": f"{auc_mean:.3f} ± {auc_std:.3f}",
        "CV F1": f"{f1_mean:.3f} ± {f1_std:.3f}",
        "AUC_raw": auc_mean,
        "Sure (sn)": round(elapsed, 2)
    })
    print(f"{name:20s} | ROC-AUC: {auc_mean:.3f} ± {auc_std:.3f} | F1: {f1_mean:.3f} ± {f1_std:.3f} | Süre: {elapsed:.2f} sn")
    print(f"   Seçilen Parametreler: {grid.best_params_}")

non_dummy = [r for r in results if "Dummy" not in r["Model"]]
best_model_info = max(non_dummy, key=lambda x: x["AUC_raw"])
best_name = best_model_info["Model"]
best_pipeline = best_estimators[best_name]
dummy_pipeline = best_estimators["Dummy (Temel Model)"]

print(f"\n>>> SEÇİLEN EN İYİ MODEL: {best_name} (CV ROC-AUC: {best_model_info['CV ROC-AUC']})")

#Öğrenme eğrisi
train_sizes, train_scores, val_scores = learning_curve(
    best_pipeline, X_train, y_train, cv=cv, scoring="roc_auc",
    train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1
)
plt.figure(figsize=(7, 5))
plt.plot(train_sizes, train_scores.mean(axis=1), "o-", color="#2E86AB", label="Eğitim ROC-AUC")
plt.plot(train_sizes, val_scores.mean(axis=1), "o-", color="#D9534F", label="Doğrulama (CV) ROC-AUC")
plt.fill_between(train_sizes, val_scores.mean(axis=1) - val_scores.std(axis=1),
                 val_scores.mean(axis=1) + val_scores.std(axis=1), alpha=0.15, color="#D9534F")
plt.title(f"Öğrenme Eğrisi – {best_name}")
plt.xlabel("Eğitim Örneği Sayısı")
plt.ylabel("ROC-AUC Skoru")
plt.legend(loc="best")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ogrenme_egrisi.png", dpi=150)
plt.close()

#Bağımsız test kümesi değerlendirmesi
def eval_test(model, name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    }, y_pred, y_prob

dummy_res, _, _ = eval_test(dummy_pipeline, "DummyClassifier")
best_res, y_pred_best, y_prob_best = eval_test(best_pipeline, best_name)

print("\n" + "="*75)
print("BAĞIMSIZ TEST KÜMESİ SONUÇLARI (n=61)")
print("="*75)
for m in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
    diff = best_res[m] - dummy_res[m]
    print(f"{m:10s} | Dummy: {dummy_res[m]:.3f} | {best_name}: {best_res[m]:.3f} | İyileşme: +{diff:.3f}")

#karışıklık matrisi ve roc eğrisi
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
cm = confusion_matrix(y_test, y_pred_best)
ConfusionMatrixDisplay(cm, display_labels=["Sağlıklı (0)", "Riskli (1)"]).plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title(f"Karışıklık Matrisi – {best_name}")

fpr, tpr, _ = roc_curve(y_test, y_prob_best)
roc_auc = auc(fpr, tpr)
axes[1].plot(fpr, tpr, color="#2E86AB", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
axes[1].plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Rastgele (0.500)")
axes[1].set_title(f"ROC Eğrisi – {best_name}")
axes[1].set_xlabel("Yanlış Pozitif Oranı (FPR)")
axes[1].set_ylabel("Doğru Pozitif Oranı (TPR / Recall)")
axes[1].legend(loc="lower right")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("test_grafikleri.png", dpi=150)
plt.close()

#Permütasyon önemi
perm = permutation_importance(best_pipeline, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE, scoring="roc_auc")
sorted_idx = perm.importances_mean.argsort()

plt.figure(figsize=(8, 5))
plt.barh(X.columns[sorted_idx], perm.importances_mean[sorted_idx], xerr=perm.importances_std[sorted_idx], color="#2E86AB")
plt.title(f"Permütasyon Önemi (ROC-AUC Kaybı) – {best_name}")
plt.xlabel("Ortalama ROC-AUC Düşüşü")
plt.tight_layout()
plt.savefig("permutasyon_onemi.png", dpi=150)
plt.close()

#Model kaydı
model_path = "heart_disease_pipeline.pkl"
joblib.dump(best_pipeline, model_path)

file_kb = os.path.getsize(model_path) / 1024
loaded_model = joblib.load(model_path)

sample_row = X_test.iloc[[0]]
orig_pred = best_pipeline.predict_proba(sample_row)[0][1]
load_pred = loaded_model.predict_proba(sample_row)[0][1]
print(f"\nModel kaydedildi: {model_path} ({file_kb:.1f} KB)")
print(f"Yeniden yükleme doğrulaması: Orijinal={orig_pred:.6f} | Yüklenen={load_pred:.6f} | Eşit mi? {np.isclose(orig_pred, load_pred)}")
