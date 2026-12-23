<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img alt="Strabon Nano Logo" src="assets/logo.svg" width="550">
  </picture>
</p>

# Strabon Nano — Teknik Belgeler

Bu dizi, Strabon Nano'nun kuramsal temelini ve uygulama ayrıntılarını tanımlar.
Her bileşen için üç soru yanıtlanır: **hangi işlem yapılıyor**, **neden bu işlem
seçildi**, **seçimin ölçülebilir sonucu ne**.

Proje iki parçadır. **Ön eğitim** (1-6. bölümler) Türkçe bir modeli sıfırdan
eğitir ve bütün hattı ölçerek kurar. **Eğitim sonrası** (7-8. bölümler) açık
bir taban modeli, Türkçe sohbet eden ve kod yazan bir asistana dönüştürür.

![Ön eğitim hattı](assets/pretraining.svg)

![Eğitim sonrası hattı](assets/post-training.svg)

**Ön koşul:** Doğrusal cebir, çok değişkenli türev ve temel olasılık.
Sinir ağları hakkında ön bilgi varsayılmaz.

---

## İçindekiler

| Bölüm | Kapsam |
|---|---|
| **[1. Problem tanımı ve amaç fonksiyonu](01-problem-statement-and-objective.md)** | Otoregresif ayrıştırma, softmax, çapraz entropi, $\log V$ göstergesi, gradyanın kapalı biçimi, nedensellik kısıtı |
| **[2. Model mimarisi](02-model-architecture.md)** | Gömme, RMSNorm, ölçekli nokta-çarpım dikkati ve $\sqrt{d_h}$ türetimi, GQA, RoPE ve göreli konum özelliğinin ispatı, SwiGLU ve $8d/3$ türetimi, artık ilkleme ölçeği, ağırlık bağlama, parametre ve FLOP formülleri |
| **[3. Eğitim yordamı](03-training-procedure.md)** | AdamW güncelleme denklemleri ve sapma düzeltmesi, ayrıştırılmış sönüm, ısınma + kosinüs çizelgesi, gradyan kırpma, biriktirme, karma hassasiyet ve kayıp ölçekleme, duvar saati bütçesi |
| **[4. Tokenizasyon ve Türkçe'nin getirdiği kısıtlar](04-tokenization.md)** | BPE algoritması, bayt düzeyi kodlamanın sonuçları, ön-parçalama, doğurganlık ve %TR ölçütleri, Türkçe'nin eklemeli yapısı, veri süzgeçleri |
| **[5. Ölçekleme, çözümleme ve doğrulama](05-scaling-analysis-and-validation.md)** | Chinchilla yasası ve türetimi, Türkçe veri tavanı, sıcaklık / top-$k$ / top-$p$, sınamaların gerekçeleri, beklenen başarım sınırları |
| **[Ek A. Notasyon ve terimler](06-notation-and-terms.md)** | Sembol tablosu, terim sözlüğü, kavram–kod eşlemesi |
| **[7. Eğitim sonrası hizalama](07-post-training.md)** | İlk koşu adım adım, damıtma, Constitutional AI, RLAIF, ödül modeli, DPO, GRPO, değerlendirme, insan geri bildirimi, GPU'da çalıştırma |
| **[8. Harness](08-harness.md)** | Proje dosyası, denetim, plan ve onay, izleme, durdurup sürdürme, kapılar, yeni bir aşama türü yazmak |

---

## Hızlı sembol başvurusu

| Sembol | Anlam |
|---|---|
| $V$ | Sözlük büyüklüğü (token sayısı) |
| $T$ | Dizi uzunluğu (bağlam penceresi) |
| $B$ | Yığın büyüklüğü |
| $d$ | Model boyutu (`d_model`) |
| $L$ | Katman sayısı |
| $H$ | Dikkat başlığı sayısı |
| $d_h = d/H$ | Başlık boyutu |
| $f$ | İleri besleme ara boyutu (`d_ff`) |
| $N$ | Toplam parametre sayısı |
| $D$ | Eğitim token sayısı |
| $\mathcal{L}$ | Ortalama çapraz entropi kaybı (nat) |
| $\theta$ | Modelin tüm parametreleri |

Tam tablo için bkz. [Ek A](06-notation-and-terms.md).

---

## Okuma yolları

**Mimariyi anlamak için:** 1 → 2. Bu iki bölüm modelin ne hesapladığını tam
olarak tanımlar.

**Eğitimi çalıştırmak veya ayarlamak için:** 3 → 5.1. Eniyileyici, çizelge ve
ölçekleme ilişkisi burada.

**Türkçe'ye özgü kararlar için:** 4. Tokenizasyon ve veri hattı.

**Sohbet eden bir model eğitmek için:** 7.1 → 7 → 8. Önce ilk koşuyu
çalıştırın, sonra yöntemleri ve harness'ı okuyun.

**Kodu değiştirmeden önce:** 5.3 ve 8.8. Sınamaların neyi güvence altına
aldığı, neden her sınamanın var olduğu ve yeni bir aşamanın nasıl eklendiği.

---

## Gösterim kuralları

- Denklemler LaTeX ile yazılmıştır ve GitHub ile çoğu Markdown görüntüleyicide
  biçimlenir. Biçimlenmeyen ortamlarda kaynak metin okunabilir kalacak biçimde
  sade tutulmuştur.
- Sayısal değerler, aksi belirtilmedikçe bu depodaki koddan ölçülmüştür.
- Dış kaynaklı değerler ilgili bölümün kaynakçasında künyelenmiştir.
- Yıl bilgisi, aksi belirtilmedikçe arXiv ilk sürüm yılıdır.
- Çizimler `scripts/draw_diagrams.py` ile tek bir paletten üretilir. Renkler
  ve çizimlerin nasıl güncelleneceği [assets/README.md](assets/README.md)'de.
