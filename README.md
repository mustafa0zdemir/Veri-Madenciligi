# 🚲 Şehir İçi Bisiklet Paylaşım Talebi & Yoğunluk Analizi

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.10-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-7%2F7%20Passed-16A34A?style=flat-square&logo=pytest&logoColor=white)
![Dataset](https://img.shields.io/badge/UCI-Seoul%20Bike%20Sharing-0F766E?style=flat-square)

**Veri Madenciliği Dersi Dönem Projesi** — UCI **Seoul Bike Sharing Demand** gerçek dünya veri seti (**8.760 saatlik kayıt**, Aralık 2017 – Kasım 2018) üzerinde veri ön işleme, keşifsel veri analizi, **regresyon**, **sınıflandırma**, **kümeleme** ve **birliktelik kuralları (Apriori)** tekniklerinin uçtan uca, veri sızıntısız (leakage-safe) ve tekrar üretilebilir şekilde uygulanması.

> **Referans Kitap:** Caner Erden — *Python ile Veri Madenciliği* (Kodlab Yayınları)  
> **Öne Çıkan Özellikler:** Sıfırdan NumPy ile yazılmış **Gradyan Azalma** ve **k-means++ K-Means** algoritmalarının `scikit-learn` ile sayısal doğrulanması, etkileşimli **Streamlit** simülatörü, çalıştırılmış **Jupyter Notebook** ve otomatik **pytest** test paketi.

---

## 📚 Kitap Bölümleriyle Eşleştirme Tablosu

| Kitap Bölümü | Konu | Projede Karşılık Gelen Modül / Çıktı |
|---|---|---|
| **Bölüm 3** | Veri Hazırlama ve Ön İşleme | `src/preprocessing.py` (`latin-1` okuma, kapalı gün temizliği, IQR aykırı değer ve çoklu doğrusal bağlantı denetimi) |
| **Bölüm 4–5** | NumPy & Pandas İşlemleri | Döngüsel zaman kodlaması (`sin`/`cos`), öznitelik türetme, `descriptive_stats.csv` ve `season_summary.csv` |
| **Bölüm 6** | Veri Görselleştirme | `src/eda.py` ve `reports/figures/01–04_*.png` |
| **Bölüm 7** | Scikit-Learn, CV & Ölçekleme | `ColumnTransformer` + `Pipeline` içinde `StandardScaler` ve `OneHotEncoder`, 5 katlı çapraz doğrulama |
| **Bölüm 8** | Doğrusal Regresyon, Gradyan Azalma, Ridge/Lasso | `src/regression.py` (`OLS`, `RidgeCV`, `LassoCV`, `DecisionTree`, `RandomForest`, `GradientBoosting` + **sıfırdan NumPy `ScratchGradientDescentRegressor`**) |
| **Bölüm 9** | Lojistik Regresyon | `src/classification.py` (yoğun talep `≥1000 bisiklet/saat` tahmini) |
| **Bölüm 10** | Karar Ağaçları (Gini & Entropi) | `src/classification.py` (`gini` vs `entropy` karşılaştırması, derinlik/overfitting analizi, fiziksel birimli IF-THEN kuralları) |
| **Bölüm 11** | K-Means & Hiyerarşik Kümeleme | `src/clustering.py` (Elbow, Silhouette, **sıfırdan NumPy `ScratchKMeans`**, Ward Hiyerarşik Kümeleme ve dendrogram) |
| **Bölüm 12** | Birliktelik Analizleri (Apriori) | `src/association.py` (saf Python Apriori ile Support, Confidence ve Lift kuralları) |

---

## 🔍 Veri Seti ve Ön İşleme Bulguları

- **Kaynak:** [UCI Machine Learning Repository — Seoul Bike Sharing Demand](https://archive.ics.uci.edu/ml/datasets/Seoul+Bike+Sharing+Demand) (`data/raw/SeoulBikeData.csv`)
- **Tarih Aralığı:** `2017-12-01` – `2018-11-30` (8.760 ham saatlik kayıt, 14 sütun)
- **Kodlama Notu:** Ham CSV `°C` karakteri nedeniyle UTF-8 yerine **`latin-1`** kodlamasıyla okunur.
- **Eksik / Tekrar:** `0` eksik değer, `0` yinelenen satır.
- **Kapalı Gün Temizliği:** `Functioning Day = "No"` olan **295 saatlik** kayıtta sistem kapalı olduğu için toplam kiralama sayısı **`0`**'dır. Modellerin gerçek kullanıcı talebini öğrenmesi için bu satırlar modellemeden çıkarılarak **8.465 aktif saat** kullanılmıştır.
- **Çoklu Doğrusal Bağlantı:** `Sıcaklık` ile `Çiy Noktası` arasında **`r = 0.91`** düzeyinde yüksek korelasyon tespit edildi.
- **Yağış Etkisi:** Kuru saatlerde ortalama talep **765,6 bisiklet/saat** iken yağışlı saatlerde **167,3 bisiklet/saat** (**%78,2 düşüş**).
- **Sınıf Dengesi (Yoğun Talep ≥ 1.000):** 2.420 yoğun saat (**%28,6**), 6.045 normal saat (**%71,4**). Eşik değeri hedef istatistiklerinden değil sabit operasyonel kuraldan belirlenerek veri sızıntısı önlenmiştir.

### Mevsimsel Özet

| Mevsim | Aktif Saat | Ortalama Talep | Medyan | Yoğun Saat Oranı | Ort. Sıcaklık (°C) |
|---|---:|---:|---:|---:|---:|
| **Yaz** | 2.208 | 1.034,07 | 905,5 | %44 | 26,58 |
| **Sonbahar** | 1.937 | 924,11 | 856,0 | %41 | 13,82 |
| **İlkbahar** | 2.160 | 746,25 | 599,0 | %30 | 13,02 |
| **Kış** | 2.160 | 225,54 | 203,0 | %0 | -2,54 |

![Saatlik Talep Profili](reports/figures/02_saatlik_talep_profili.png)

---

## 📈 1. Regresyon Sonuçları (Saatlik Kiralama Sayısı Tahmini)

80/20 ayrılmış test kümesi ve eğitim üzerinde 5 katlı çapraz doğrulama (tüm ölçekleme/kodlama `Pipeline` içinde):

| Model | CV R² | CV RMSE | Test R² | Test RMSE | Test MAE | Negatif Tahmin (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Gradyan Artırma** | **0,9418** | **155,54** | **0,9267** | **169,61** | **94,84** | 1,48% |
| Rastgele Orman | 0,9285 | 172,45 | 0,9184 | 178,97 | 98,54 | 0,00% |
| Karar Ağacı | 0,8750 | 227,89 | 0,8657 | 229,60 | 130,92 | 0,00% |
| Lasso Regresyon (L1) | 0,5948 | 410,89 | 0,6069 | 392,84 | 302,67 | 9,04% |
| Ridge Regresyon (L2) | 0,5946 | 410,96 | 0,6065 | 393,04 | 302,77 | 8,98% |
| Doğrusal Regresyon (OLS) | 0,5945 | 411,00 | 0,6064 | 393,10 | 302,86 | 9,04% |

- **Sıfırdan NumPy Gradyan Azalma Doğrulaması:** 1.500 iterasyonda (`lr = 0.05`) eğitim RMSE **975,94 → 409,48** değerine yakınsadı. Ayrılmış test kümesinde **R² = 0,6063** (`scikit-learn OLS`: **0,6064**, mutlak fark: **`0,000097`**).

![Regresyon Karşılaştırması](reports/figures/05_regresyon_karsilastirma.png)
![Gradyan Azalma Yakınsama](reports/figures/07_gradyan_azalma_yakinsama.png)

---

## 🎯 2. Sınıflandırma Sonuçları (Yoğun Talep ≥ 1.000 Bisiklet/Saat)

Stratified 80/20 ayrım ve 5 katlı `StratifiedKFold` çapraz doğrulama:

| Model | CV F1 | CV ROC-AUC | Doğruluk | Precision | Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gradyan Artırma** | **0,9107** | **0,9878** | **0,9451** | 0,8982 | 0,9112 | **0,9046** | **0,9892** |
| Rastgele Orman | 0,9033 | 0,9872 | 0,9415 | **0,8986** | 0,8967 | 0,8976 | 0,9884 |
| Karar Ağacı (Entropi) | 0,8683 | 0,9655 | 0,9220 | 0,8478 | 0,8864 | 0,8667 | 0,9704 |
| K-En Yakın Komşu (KNN) | 0,8516 | 0,9676 | 0,9102 | 0,8430 | 0,8430 | 0,8430 | 0,9694 |
| Karar Ağacı (Gini) | 0,8663 | 0,9666 | 0,9185 | 0,8168 | **0,9215** | 0,8660 | 0,9649 |
| Lojistik Regresyon | 0,7677 | 0,9287 | 0,8701 | 0,7672 | 0,7831 | 0,7751 | 0,9376 |

Örnek okunabilir karar ağacı kuralı (`max_depth=3`, `reports/tables/decision_tree_rules.txt`):
- `Sıcaklık > 10,85°C` **ve** `Saat > 11,50` **ve** `Nem ≤ %84,50` → **Yoğun Talep (`class: 1`)**

![Sınıflandırma ROC ve Karşılaştırma](reports/figures/08_siniflandirma_roc_ve_karsilastirma.png)
![Karmaşıklık Matrisi ve Önem](reports/figures/09_karisiklik_matrisi_ve_onem.png)
![Gini vs Entropi Derinlik Analizi](reports/figures/10_karar_agaci_gini_vs_entropi.png)

---

## 🧩 3. Kümeleme Profilleri (K-Means & Hiyerarşik Kümeleme)

Standartlaştırılmış 6 özellik (`temperature`, `humidity`, `wind_speed`, `solar_radiation`, `rainfall`, `rented_bike_count`) üzerinde **k = 4** seçilmiştir:

| Küme | Profil Adı | Saat Sayısı | Pay | Ort. Talep | Sıcaklık (°C) | Nem (%) | Güneş Rad. | Yağış (mm) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **0** | Sıcak, Güneşli ve Yoğun | 2.470 | %29,18 | **1.402,01** | 23,29 | 46,67 | 1,47 | 0,00 |
| **1** | Soğuk ve Düşük Talep | 2.291 | %27,06 | 318,91 | -0,95 | 42,43 | 0,35 | 0,00 |
| **2** | Ilıman / Nemli Orta Talep | 3.640 | %43,00 | 542,32 | 14,19 | 75,16 | 0,10 | 0,16 |
| **3** | Aşırı Yağışlı Saatler | 64 | %0,76 | **73,28** | 17,67 | 96,09 | 0,07 | **10,60** |

- **Silhouette Skoru:** `0,2783`
- **Sıfırdan NumPy K-Means (`k-means++`) Doğrulaması:** Inertia **`25.617,54`** vs `scikit-learn` **`25.617,69`** (fark: **`%0,0006`**, **ARI = `0,9861`**)
- **Hiyerarşik Kümeleme (Ward) Uyumu:** **ARI = `0,5232`**

![K-Means PCA ve Isı Haritası](reports/figures/12_kumeleme_profilleri_pca.png)

---

## 🔗 4. Apriori Birliktelik Kuralları

708 sık öğe kümesi üzerinden `min_support=0.04`, `min_confidence=0.55`, `min_lift=1.5` eşikleriyle **87 kural** (21 yoğun talep, 66 düşük talep) çıkarılmıştır. Öne çıkan kurallar:

| Koşul (Sol Taraf) | Sonuç | Support | Confidence | Lift |
|---|---|---:|---:|---:|
| `Hava=Kuru + Sicaklik=Sicak + Zaman=Aksam_Pik` | **`Talep=Yogun`** | %5,03 | **%95,09** | **3,33** |
| `Sicaklik=Sicak + Zaman=Aksam_Pik` | **`Talep=Yogun`** | %5,09 | %88,68 | 3,10 |
| `Hava=Kuru + Nem=Dusuk + Sicaklik=Sicak` | **`Talep=Yogun`** | %7,09 | %79,26 | 2,77 |
| `Mevsim=Kış + Sicaklik=Soguk + Zaman=Gece` | **`Talep=Dusuk`** | %11,13 | **%98,95** | 2,32 |
| `Hava=Yagisli` | **`Talep=Dusuk`** | %9,92 | %90,23 | 2,12 |

![Apriori Birliktelik Kuralları](reports/figures/13_birliktelik_kurallari.png)

---

## 🚀 Kurulum ve Çalıştırma

### macOS / Linux
```bash
git clone https://github.com/mustafa0zdemir/Veri-Madenciligi.git
cd Veri-Madenciligi
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Tüm analiz, grafik ve modelleri üret (~25 sn)
python run_all.py

# 2) Etkileşimli Streamlit uygulamasını başlat
streamlit run app.py

# 3) Otomatik testleri çalıştır
pytest -v
```

### Windows (PowerShell)
```powershell
git clone https://github.com/mustafa0zdemir/Veri-Madenciligi.git
cd Veri-Madenciligi
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 📁 Proje Dizin Yapısı

```text
Veri-Madenciligi/
├── app.py                              # Etkileşimli Streamlit web uygulaması (4 sekme)
├── run_all.py                          # Uçtan uca pipeline çalıştırıcı
├── requirements.txt                    # Proje bağımlılıkları
├── pytest.ini                          # Test yapılandırması
├── data/raw/SeoulBikeData.csv          # Resmi UCI ham veri seti (8.760 satır)
├── src/
│   ├── config.py                       # Merkezi yollar, eşikler ve Türkçe etiketler
│   ├── utils.py                        # Grafik stili ve dosya kayıt yardımcıları
│   ├── preprocessing.py                # Yükleme, denetim, öznitelik mühendisliği, ColumnTransformer
│   ├── eda.py                          # Keşifsel veri analizi ve 4 grafik
│   ├── regression.py                   # 6 regresyon modeli + sıfırdan NumPy Gradyan Azalma
│   ├── classification.py               # 6 sınıflandırıcı + Gini/Entropi derinlik deneyi
│   ├── clustering.py                   # K-Means, sıfırdan NumPy K-Means, Hiyerarşik + dendrogram
│   └── association.py                  # Saf Python Apriori birliktelik kuralları
├── notebooks/
│   └── bisiklet_talep_analizi.ipynb    # Tüm çıktıları gömülü Jupyter Notebook
├── models/                             # Eğitilmiş joblib pipeline dosyaları
├── reports/
│   ├── figures/                        # 14 adet yüksek çözünürlüklü PNG grafik
│   └── tables/                         # CSV / JSON metrik tabloları ve karar ağacı kuralları
└── tests/
    └── test_pipeline.py                # Veri, sızıntı, algoritma ve Streamlit AppTest testleri
```
