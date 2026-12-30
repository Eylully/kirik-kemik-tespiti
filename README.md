# Kırık Kemik Tespiti

Röntgen görüntülerinde kırık tespiti yapan derin öğrenme modelleri ve bu modelleri cihaz üzerinde (TensorFlow Lite) çalıştıran Android uygulaması.

> **Uyarı:** Bu proje eğitim amaçlıdır. Tıbbi tanı için kullanılamaz.

## Sınıflar
- Kırık yok
- Kırık var
- Röntgen değil

## İçerik
- `app/`: Android uygulaması (Kotlin)
- `notebooks/`: Model eğitimi ve değerlendirmesi (Google Colab)

## Sonuçlar
Test seti: 908 görsel (249 kırık yok, 209 kırık var, 450 röntgen değil). Değerler güven eşiği uygulanmadan hesaplanmıştır.

| Metrik | MobileNetV2 | EfficientNetB0 |
|---|---|---|
| Accuracy (3 sınıf) | %96.37 | %95.37 |
| Kırık precision | %86.97 | %83.53 |
| Kırık recall | %99.04 | %99.52 |
| Kırık F1 | 0.9262 | 0.9083 |
| Kırık ROC-AUC (yalnızca röntgenler) | 0.9650 | 0.9721 |
| Belirsiz tahmin oranı | %7.71 | %7.93 |

## Dataset

Bone Fracture Multi-Region X-ray Data (Madushani Rodrigo, ODC-By v1.0)

Source: Kaggle

https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data

Röntgen olmayan görüntüler: Caltech101
