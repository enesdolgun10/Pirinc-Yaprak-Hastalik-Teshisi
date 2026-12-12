# 🌾 Pirinç Yaprağı Hastalık Teşhisi

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-uygulama-F97316)
![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-4.22-FF6F00?logo=tensorflow&logoColor=white)

Pirinç yaprağı fotoğrafından dört hastalığı ayırt eden ve kararını verirken yaprağın neresine baktığını **Grad-CAM** ısı haritasıyla gösteren bir derin öğrenme projesi. Altı model sızıntısız bir veri bölmesiyle karşılaştırıldı; seçilen model hem Gradio uygulaması hem de **kurulum gerektirmeyen tek bir HTML dosyası** olarak çalışıyor.

![Uygulama ekran görüntüsü](docs/uygulama.png)

## Hemen deneyin

[`Pirinc_Hastalik_Teshis.html`](Pirinc_Hastalik_Teshis.html) dosyasını indirin (dosya sayfasındaki **Download raw file** düğmesi) ve çift tıklayın. Model dosyanın içinde gömülüdür: Python ya da internet gerekmez, fotoğraflar bilgisayarınızdan çıkmaz.

## Sınıflar

| Sınıf | Hastalık | Tipik belirti |
|---|---|---|
| `Bacterialblight` | Bakteriyel yaprak yanıklığı | Yaprak kenarından başlayan sarımsı-beyaz kuruma |
| `Blast` | Yanıklık | Ortası gri, kenarı kahverengi iğ biçimli lekeler |
| `Brownspot` | Kahverengi leke | Dağınık, oval kahverengi lekeler |
| `Tungro` | Tungro virüsü | Sarı-turuncu renk değişimi, bodurlaşma |

## Sonuçlar

Tüm modeller aynı 1.288 test görüntüsünde değerlendirildi.

| Model | Val doğruluğu | Test doğruluğu | F1 (macro) | MCC | ROC AUC | Parametre |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Özel CNN (temel) | 0,908 | 0,889 | 0,885 | 0,855 | 0,966 | 1,2 M |
| **Özel CNN (Optuna)** | 0,892 | **0,927** | **0,921** | **0,903** | **0,981** | 3,3 M |
| EfficientNetB0 | 0,971 | 0,913 | 0,911 | 0,883 | 0,970 | 4,1 M |
| ResNet50 | 0,905 | 0,903 | 0,899 | 0,869 | 0,974 | 23,6 M |
| MobileNetV2 (uygulamada) | **0,976** | 0,881 | 0,884 | 0,838 | 0,979 | 2,3 M |
| DenseNet121 | 0,917 | 0,906 | 0,903 | 0,873 | 0,967 | 7,0 M |

![Model karşılaştırması](results/figures/comparison_metrics.png)

**Uygulamada neden test skoru en yüksek model yok?** Model seçimi, test setine bakılmadan yalnızca validation doğruluğuna göre yapıldı ve MobileNetV2 seçildi. Test sonucuna bakıp model değiştirmek, test setini seçim sürecine katmak olurdu.

## Yöntem

### 1. Sızıntısız veri bölme

Veri setindeki 5.932 görüntü zaten artırılmış durumda: aynı fotoğrafın döndürülmüş ve yansıtılmış kopyaları farklı dosya adlarıyla bulunuyor. Rastgele bölme, aynı yaprağı hem eğitime hem teste koyar ve skorları şişirir.

Bunu önlemek için kopyalar, 16×16 küçük resimlerin 8 dönme/yansıma varyantı arasındaki korelasyonla (eşik 0,95) bulunup gruplandı. Gruplar `StratifiedGroupKFold` ile bölündü; kümeler arasında ortak grup yok.

| Küme | Görüntü | Oran |
|---|:---:|:---:|
| Eğitim | 4.099 | %69,1 |
| Validation | 545 | %9,2 |
| Test | 1.288 | %21,7 |

![Kopya görüntü grupları](results/figures/duplicate_groups.png)

### 2. Modeller

- **Özel CNN:** Conv–BatchNorm–ReLU blokları, Global Average Pooling ve softmax çıkışı.
- **Hiperparametre araması:** Optuna (TPE + median pruner) ile 30 deneme. En iyi ayar: Adam, öğrenme oranı 3,8e-4, 4 blok, 32 başlangıç filtresi, 5×5 çekirdek, batch 16.
- **Transfer learning:** EfficientNetB0, ResNet50, MobileNetV2 ve DenseNet121; ImageNet ağırlıklarından başlayan iki aşamalı eğitim.
- **Veri artırma:** yalnızca eğitim kümesine uygulandı.

### 3. Açıklanabilirlik

Grad-CAM, modelin kararını en çok etkileyen bölgeleri gösterir.

![Grad-CAM örnekleri](results/figures/gradcam_examples.png)

## Gradio uygulamasını çalıştırma

```bash
git clone https://github.com/enesdolgun10/Pirinc-Yaprak-Hastalik-Teshisi.git
cd Pirinc-Yaprak-Hastalik-Teshisi
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r app/requirements.txt
python app/app.py
```

Uygulama `http://localhost:7860` adresinde açılır. `--port` ile portu değiştirebilir, `--share` ile geçici bir paylaşım bağlantısı oluşturabilirsiniz. Denemek için `demo_gorselleri/` klasöründe her sınıftan 5 test görüntüsü var.

## Depo yapısı

```
├── Pirinc_Hastalik_Teshis.html   Tek dosyalık çevrimdışı uygulama
├── Derin_Ogrenme_Proje.ipynb     Tüm deneyler, çıktılarıyla birlikte (Colab)
├── app/                          Gradio uygulaması
├── models/                       Uygulamadaki MobileNetV2 modeli
├── src/                          Veri bölme, notebook ve rapor betikleri
├── splits/                       Eğitim / validation / test listeleri
├── metrics/                      Model metrikleri ve eğitim günlükleri
├── results/figures/              Grafikler
└── demo_gorselleri/              20 örnek test görüntüsü
```

Veri seti (Rice Leaf Disease, yaklaşık 210 MB) depoda yer almıyor. Eğitimi tekrarlamak için görüntüleri `Rice Leaf Disease/<sınıf adı>/` düzeninde proje köküne yerleştirin.

## Sınırlılıklar

- **Blast en zor sınıf:** Uygulamadaki modelin Blast recall değeri 0,70. Yanlış sınıflanan 85 Blast görüntüsünün 48'i Brownspot, 37'si Bacterialblight olarak etiketleniyor.
- **Model kendinden fazla emin:** Test setindeki ortalama güven %95, doğruluk ise %88. Yüksek güven yüzdesi, tahminin kesin doğru olduğu anlamına gelmez.
- **Yalnızca dört hastalığı tanır:** Sağlıklı yaprak sınıfı yoktur; sağlıklı bir yaprağı da dört hastalıktan birine atar.

> Bu bir eğitim projesidir. Kesin teşhis için bir ziraat uzmanına danışın.

## Hazırlayanlar

Enes Dolgun · Enes Turan · Arda Yiğit

YAZ20411 Derin Öğrenme dersi dönem projesi, Kırklareli Üniversitesi
