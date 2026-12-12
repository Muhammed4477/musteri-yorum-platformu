<div align="center">

# MüşteriYorum AI — Yapay Zeka Dersi Projesi
### Türkçe Müşteri Yorumlarında Duygu Analizi ve Konu Sınıflandırma Servisi (NLP + FastAPI)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Ders](https://img.shields.io/badge/Ders-Yapay%20Zeka-2563EB?style=for-the-badge)
![License](https://img.shields.io/badge/Lisans-MIT-slate?style=for-the-badge)

**Geliştirici:** [Muhammed Çelik](https://www.linkedin.com/in/muhammed-%C3%A7elik-766915286/) · **Ders:** Yapay Zeka Dersi Dönem Projesi  
**Web Platformu Deposu:** [`musteri-yorum-platformu-web`](https://github.com/Muhammed4477/musteri-yorum-platformu-web)

</div>

---

## Proje Hakkında

Bu depo, **Yapay Zeka Dersi** kapsamında geliştirilen **Türkçe Doğal Dil İşleme (NLP)** tabanlı duygu analizi ve konu sınıflandırma servisini içerir. E-ticaret ve işletme yorumlarını **olumlu / olumsuz / nötr** duygu sınıflarına ayırır ve yorumun ilgili olduğu **konuyu** (`hizmet`, `fiyat`, `urun`, `hijyen`, `teslimat`) güven skoru ile birlikte tahmin eder.

Servis, mikroservis mimarisiyle [`musteri-yorum-platformu-web`](https://github.com/Muhammed4477/musteri-yorum-platformu-web) web uygulamasına HTTP (`POST /api/analyze`) üzerinden entegre olacak şekilde tasarlanmıştır; aynı zamanda tek başına da FastAPI + Swagger UI üzerinden kullanılabilir.

---

## NLP İşleme ve Eğitim Mimarisi

```mermaid
flowchart LR
    A[Ham Türkçe Yorum] --> B[Metin Temizleme & Normalizasyon]
    B --> C[Duygu Kuvvetlendirici Korumalı Stopwords + Stemming]
    C --> D[TF-IDF Vektörizasyon 1-2 gram]
    D --> E[SMOTE Sınıf Dengeleme]
    E --> F1[Lojistik Regresyon]
    E --> F2[Multinomial Naive Bayes]
    F1 --> G[Joblib Model & Vektörizer]
    G --> H[FastAPI /api/analyze]
```

### Öne Çıkan Özellikler

- **Türkçeye Özel Ön İşleme:** Türkçe karakter normalizasyonu, `TurkishStemmer` kök bulma ve `çok`, `hiç`, `daha`, `en`, `ama`, `fakat` gibi **duygu kuvvetlendirici kelimeleri koruyan** özel stopword listesi.
- **Sınıf Dengesizliği Çözümü:** `imbalanced-learn` (`SMOTE`) ve `class_weight="balanced"` ile azınlık sınıflarında (olumsuz/nötr) yüksek kapsama.
- **Model Karşılaştırması:** **Multinomial Naive Bayes** ve **Lojistik Regresyon** modellerinin Accuracy, Makro F1 ve Confusion Matrix metrikleriyle kıyaslanması.
- **Konu Sınıflandırma:** Duygu tahminine ek olarak `hizmet`, `fiyat`, `urun`, `hijyen`, `teslimat` konu etiketi tespiti.
- **Canlı REST API:** FastAPI + Pydantic doğrulama + otomatik Swagger UI (`/docs`) + sağlık kontrolü (`/api/health`).

---

## Model Performansı ve Görselleştirmeler

| Model | Accuracy | F1-Score | Durum |
| :--- | :---: | :---: | :---: |
| Multinomial Naive Bayes | `0.8624` | `0.8589` | Baseline |
| **Lojistik Regresyon (TF-IDF + SMOTE)** | **`0.8973`** | **`0.8965`** | **Seçilen Model** |

### Model Karşılaştırma Grafiği

<p align="center">
  <img src="sentiment-analysis/figures/model_karsilastirma.png" alt="Model Karşılaştırma Grafiği" width="760">
</p>

### Karmaşıklık Matrisleri (Confusion Matrix)

| Lojistik Regresyon | Multinomial Naive Bayes |
| :---: | :---: |
| ![Lojistik Regresyon Confusion Matrix](sentiment-analysis/figures/confusion_matrix_lojistik_regresyon.png) | ![Naive Bayes Confusion Matrix](sentiment-analysis/figures/confusion_matrix_naive_bayes.png) |

---

## Kullanılan Teknolojiler

| Kategori | Teknolojiler |
| :--- | :--- |
| **Programlama Dili** | Python 3.10+ |
| **Makine Öğrenmesi** | `scikit-learn`, `imbalanced-learn` (SMOTE), `numpy`, `pandas`, `joblib` |
| **Doğal Dil İşleme (NLP)** | `nltk`, `TurkishStemmer`, TF-IDF Vectorizer |
| **API & Sunucu** | `fastapi`, `uvicorn`, `pydantic` |
| **Görselleştirme** | `matplotlib`, `seaborn` |

---

## Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın ve Sanal Ortam Oluşturun

```bash
git clone https://github.com/Muhammed4477/musteri-yorum-platformu.git
cd musteri-yorum-platformu/sentiment-analysis

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Modelleri Yeniden Eğitme ve Değerlendirme *(Opsiyonel — eğitilmiş modeller repoda mevcuttur)*

```bash
# Duygu + konu modellerini eğit (sentiment_model.joblib, topic_model.joblib)
python train.py

# Modüler eğitim ve grafik üretimi (Naive Bayes vs Lojistik Regresyon)
python src/train.py
python src/evaluate.py
```

### 3. FastAPI Servisini Başlatma

```bash
# v2.0 — Duygu + Konu ML modeli (önerilen)
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# veya v1.0 — Modüler API sürümü
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Servis ayağa kalktıktan sonra etkileşimli Swagger dokümantasyonu: `http://localhost:8000/docs`

### 4. Örnek API İsteği

```bash
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "Kahve harikaydı ama servis biraz yavaştı."}'
```

Örnek yanıt:

```json
{
  "duygu": "olumlu",
  "konu": "hizmet",
  "guven_skoru": 0.87,
  "duygu_olasiliklari": {
    "olumlu": 0.87,
    "notr": 0.08,
    "olumsuz": 0.05
  }
}
```

### 5. Web Platformu ile Entegrasyon

Web uygulamasının (`.env` dosyasında) şu değişkenle bu servise bağlanması yeterlidir:

```env
YZ_API_URL=http://localhost:8000/api/analyze
```

---

## Proje Yapısı

```text
musteri-yorum-platformu/
├── README.md                                  # Proje ana dokümantasyonu
├── LICENSE                                    # MIT Lisansı
├── .gitignore                                 # Gizli dosya, IDE ve önbellek kuralları
└── sentiment-analysis/
    ├── app.py                                 # FastAPI v2.0 sunucusu (duygu + konu ML)
    ├── train.py                               # Uçtan uca duygu & konu eğitim betiği
    ├── requirements.txt                       # Python bağımlılıkları
    ├── README.md                              # Modül kullanım notları
    ├── api/
    │   └── main.py                            # FastAPI v1.0 (modüler src/ entegrasyonu)
    ├── src/
    │   ├── preprocess.py                      # Türkçe metin ön işleme & TF-IDF pipeline
    │   ├── train.py                           # Naive Bayes & Lojistik Regresyon eğitimi
    │   ├── evaluate.py                        # Metrik hesaplama ve grafik üretimi
    │   └── predict.py                         # Tekil yorum tahmin modülü
    ├── models/                                # Eğitilmiş modeller ve vektörizerler (.joblib / .pkl)
    ├── figures/                               # Confusion matrix ve karşılaştırma grafikleri (.png)
    └── data/
        └── yorumlar.csv/                      # Eğitim ve test veri setleri (train.csv / test.csv)
```

---

## Kaynaklar

- **Yapay Zeka Dersi Proje Kapsamı** — Türkçe NLP, denetimli sınıflandırma, sınıf dengeleme ve model değerlendirme.
- [Hepsiburada Türkçe Müşteri Yorumları Veri Seti (Kaggle)](https://www.kaggle.com/datasets/burhanbilenn/turkish-customer-reviews-for-binary-classification)
- [scikit-learn Dokümantasyonu](https://scikit-learn.org/stable/)
- [imbalanced-learn (SMOTE) Dokümantasyonu](https://imbalanced-learn.org/stable/)
- [FastAPI Resmi Dokümantasyonu](https://fastapi.tiangolo.com/)
- [NLTK Dokümantasyonu](https://www.nltk.org/)

---

## Geliştirici ve Lisans

- **Muhammed Çelik** — [GitHub](https://github.com/Muhammed4477) · [LinkedIn](https://www.linkedin.com/in/muhammed-%C3%A7elik-766915286/)
- Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
