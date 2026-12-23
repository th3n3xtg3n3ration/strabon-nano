**[← Ek A — Notasyon](06-notation-and-terms.md) | [İçindekiler](README.md) | Sonraki: [8. Harness →](08-harness.md)**

---

# 7. Eğitim sonrası hizalama

Ön eğitim bir modele dili öğretir. Soru sormayı bekleyen birine düzgün cevap
vermeyi, kod yazıp sınamayı ve doğruyu yanlıştan ayırmayı öğretmez. Bu bölüm,
açık bir taban modeli Türkçe sohbet eden ve kod yazan bir asistana dönüştüren
hattı anlatır.

Sıfırdan eğitilen 10-50 milyon parametrelik modeller bu iş için yeterli
değildir (§5.4). Hat bu yüzden Apache 2.0 lisanslı Qwen modellerinden başlar.
Büyük bir model **öğretmen**, küçük bir model **öğrenci** olur.

![Eğitim sonrası hattı](assets/post-training.svg)

Üst sırada öğretmen veri üretir. Alt sırada öğrenci o veriyle eğitilir. Her
eğitimden sonra öğretmen yeniden devreye girer, bu kez öğrencinin kendi
cevaplarına bakar. Son aşama bütün adayları hiç görülmemiş isteklerle sınar ve
yalnızca gerçekten daha iyi olanı şampiyon yapar.

---

## 7.1 İlk koşu

İlk koşu `smoke` yapılandırmasıdır. Öğrencisi çok küçüktür ve işe yarar bir
model çıkarmaz. Amacı, bütün aşamaların bu makinede uçtan uca çalıştığını
göstermektir. GPU kiralamadan önce bunu görün.

**1. Kurun.**

```bash
pip install -r requirements-align.txt
ollama pull qwen3:8b
```

`smoke` ve `mac`, Ollama'da `hezarfen-qwen3-8b-16k` adlı modeli bekler. Sizde
yoksa yapılandırmada `teacher.model` değerini `qwen3:8b` yapın.

**2. Planı okuyun.** Hiçbir şey çalışmaz, yalnızca ne olacağı yazılır:

```
$ python -m strabon.harness plan configs/smoke.json
  run     prompts        0fa6301f13a0  never ran with these settings
  run     distill        cf7325488821  waits for prompts
  run     sft            7a1c89efc303  waits for distill
  ...
  run     evaluate       96826e58fc3c  waits for dpo, grpo, prompts, sft, sft_cai
plan d6571da9: 10 to run, at most 600 minutes
```

**3. Onaylayın.** Planın kimliğini verirsiniz. Ayarlar planla çalıştırma
arasında değiştiyse harness reddeder ve yeni planı okumanızı ister:

```bash
python -m strabon.harness apply configs/smoke.json --approve d6571da9
```

**4. İzleyin.** Başka bir terminalde:

```bash
python -m strabon.harness status configs/smoke.json
```

**5. Konuşun.** Koşu bitince şampiyonla sohbet açılır:

```bash
python -m strabon.align.chat --project configs/smoke.json
```

### Bu makinede ne çıktı

16 GB'lık bir Mac'te, başka işler de çalışırken, gerçek öğretmenle ölçülen
sonuçlar:

| Aşama | Sonuç | Süre |
|---|---|---|
| `prompts` | 10 sohbet isteği, 5 kod görevi, 3'ü sınav için ayrıldı | 3,8 dk |
| `distill` | 10 cevap tutuldu, 2'si kaliteden geçemedi | 4,0 dk |
| `sft` | ayrılmış kayıp 1,772 → 1,690 | 0,8 dk |
| `constitution` | 11 cevap düzeltildi, 1'i kullanılamadı | 12,3 dk |
| `sft_cai` | ayrılmış kayıp 2,419 → 2,332 | 0,7 dk |
| `feedback` | 1 tercih çifti, 11 istekte karar yok | 0,7 dk |
| `reward` | 11 çiftte doğruluk 1,0 | 0,8 dk |
| `dpo` | kayıp 0,693 → 0,603 | 6,2 dk |
| `grpo` | 3 adım, ödül neredeyse sıfır | 0,5 dk |
| `evaluate` | bütün adaylar berabere, şampiyon `sft` | 0,6 dk |

**Nasıl okunur.** Hat çalışıyor: her aşama bir öncekinin dosyasını okudu,
kayıplar düştü, koşu yarıda kesilip kaldığı yerden sürdü. Ama öğrenci o kadar
küçük ki birden çok cevabının neredeyse hepsi bozuk çıktı. Hakem iki bozuk
cevap arasında seçim yapmaz, bu yüzden `feedback` tek çift üretebildi.
`reward` ve `dpo` yine de 11 çiftle eğitildi, çünkü `constitution`'ın her
düzeltmesi de bir çifttir: düzeltilmiş cevap seçilen, ilk cevap elenendir.
`evaluate` de hiçbir adayı tabandan iyi bulmadı ve sonraki aşamaları şampiyon
yapmadı. Bu, değerlendirmenin işini yaptığını gösterir: daha sonra gelen
aşama, daha iyi olduğu ölçülmeden kabul edilmez.

Gerçek bir sonuç için `mac` (Qwen3 0.6B, yaklaşık 7 saat) ya da GPU
yapılandırmalarından biri gerekir.

---

## 7.2 Yapılandırmalar

| Yapılandırma | Donanım | Öğrenci | Öğretmen |
|---|---|---|---|
| `smoke` | 16 GB Mac | hamza-small, yalnızca hattı denemek için | Qwen3 8B (Ollama) |
| `mac` | 16 GB Mac | Qwen3 0.6B | Qwen3 8B (Ollama) |
| `gpu-l4` | 24 GB GPU | Qwen3.5 2B | Qwen3.5 9B (vLLM) |
| `gpu-a100` | 40 GB GPU | Qwen3.5 4B | Qwen3.5 9B (vLLM) |

Her yapılandırma bir JSON dosyasıdır. Dosyanın biçimi ve bir aşamanın nasıl
eklendiği [8. bölümdedir](08-harness.md).

---

## 7.3 Aşamalar

Her aşama bir yöntemdir ve tek bir iş yapar.

| Aşama | Yöntem | Ne yapar |
|---|---|---|
| `prompts` | Öz-yönerge üretimi | Öğretmen istek ve kod görevi yazar. Her görevin örnek çözümü kendi testlerinden geçmek zorundadır |
| `distill` | Dizi düzeyinde damıtma | Öğretmen yanıtlar. Kod yalnızca bütün testleri geçerse veriye girer |
| `sft` | Denetimli ince ayar | Kayıp yalnızca cevap üzerinde hesaplanır, istek eğitilmez |
| `gkd` | Logit damıtma (GKD) | Öğrenci, kısmen kendi yazdığı metinde, öğretmenin bütün dağılımına yaklaşır |
| `constitution` | Constitutional AI | Öğrenci yanıtlar, öğretmen `configs/constitution.json` ilkelerine göre eleştirir ve düzeltir |
| `sft_cai` | Denetimli ince ayar | Düzeltilmiş cevaplarla eğitim |
| `feedback` | RLAIF | Öğrencinin birkaç cevabı sıralanır: kod testle, sohbet hakemle |
| `reward` | Ödül modeli | Tercih çiftlerinden bir puanlayıcı öğrenir |
| `dpo` | DPO | Seçilen cevabı elenen cevaba göre daha olası yapar |
| `grpo` | Pekiştirmeli öğrenme | Kodun ödülü testler, sohbetin ödülü ödül modelidir |
| `evaluate` | Değerlendirme | Ayrılmış isteklerde bütün adayları karşılaştırır, şampiyonu seçer |

### Neden bu sıra

1. **Önce taklit.** Öğrenci, öğretmenin iyi cevaplarını görerek başlar
   (`distill`, `sft`). Bu hızlıdır ve biçimi öğretir: Türkçe cevap, kod bloğu,
   uygun uzunluk.
2. **Sonra düzeltme.** Taklit eden model yine de hata yapar. `constitution`
   öğrencinin **kendi** hatalarını bulur ve düzeltir. Öğrenci, öğretmenin değil
   kendi yanlışlarının düzeltilmiş hâlinden öğrenir.
3. **Sonra tercih.** "Hangisi daha iyi" sorusu, "doğru cevap ne" sorusundan
   kolaydır. `feedback` bu soruyu sorar, `reward` ve `dpo` cevaplardan öğrenir.
4. **En son keşif.** `grpo` öğrencinin yeni cevaplar denemesine izin verir ve
   testlerin onayladığını pekiştirir. Pahalıdır, bu yüzden model zaten iyiyken
   yapılır.

### Kayıplar

$s$ öğrenci, $t$ öğretmen dağılımı ve $m = \beta t + (1-\beta)s$ olsun:

$$
\mathcal{L}_{\text{GKD}} = \beta\, \mathrm{KL}(t \,\|\, m) + (1-\beta)\, \mathrm{KL}(s \,\|\, m)
$$

$\beta = 0{,}5$ iki yönlü, simetrik bir uzaklıktır (Jensen-Shannon). Öğrenci
öğretmenin her olasılığını kovalamak zorunda kalmaz, kendi gücüne yeten
kısmına odaklanır.

$y^+$ seçilen, $y^-$ elenen cevap, $\pi_0$ eğitim öncesi model, $\epsilon$
yanlış etiket payı ve

$$
h = \beta \left[ \log \frac{\pi(y^+)}{\pi_{0}(y^+)} - \log \frac{\pi(y^-)}{\pi_{0}(y^-)} \right]
$$

olmak üzere:

$$
\mathcal{L}_{\text{DPO}} = -(1-\epsilon) \log \sigma(h) - \epsilon \log \sigma(-h)
$$

$\epsilon$ terimi, hakemin bazen yanıldığını kabul eder. Böylece model yanlış
etiketli bir çifti sonuna kadar ezberlemeye çalışmaz.

GRPO'da bir isteğin $G$ cevabı kendi grubuna göre puanlanır:

$$
A_i = \frac{r_i - \bar r}{\sigma_r + \varepsilon}
$$

Ayrı bir değer ağına gerek kalmaz; grubun ortalaması taban çizgisidir. Eğitim
öncesi modele uzaklık bir KL terimiyle cezalandırılır. Bu ceza, modelin ödül
modelinin açıklarını sömürmesini sınırlar.

---

## 7.4 Sonuçlara neden güvenilebilir

- Ayrılmış istekler hiçbir eğitim aşamasına girmez. Bunu bir test denetler.
- Hakem her çifti iki sırada da görür. Kendisiyle çelişen karar atılır.
- Kod puanını hakem değil testler verir.
- Kod başarısı `sft`'nin altına düşen aday, sohbette ne kadar iyi olursa olsun
  şampiyon olamaz.
- `scoreboard.json` %95 güven aralıklarını da yazar. Aralıklar örtüşüyorsa
  fark kanıtlanmış değildir.

Hakem ile öğretmen aynı modeldir. Sohbet puanı bu yüzden "öğretmenin
beğenisine yakınlık" olarak okunmalıdır. İnsan tercihi bundan daha değerlidir.

---

## 7.5 İnsan geri bildirimi

Sohbette `/sec` yazınca ikinci bir cevap üretilir ve hangisinin daha iyi
olduğu sorulur. Seçim `data/human_pairs.jsonl` dosyasına yazılır. Dosya
değişince harness yalnızca `reward`, `dpo` ve onlardan sonra gelen aşamaları
yeniden planlar.

| Komut | İş |
|---|---|
| `/yeni` | Sohbeti sıfırlar |
| `/sec` | İki cevap gösterir, seçiminizi kaydeder |
| `/calistir` | Son cevaptaki kodu gösterir, onayınızla çalıştırır |
| `/cik` | Çıkar |

Uzun sohbetlerde en eski sorular ve cevaplar düşülür. Sistem mesajı ve son
soru her zaman kalır.

---

## 7.6 Google GPU

GPU kiralamadan önce `smoke`'un kendi makinenizde sonuna kadar çalıştığını
görün. Sonra Linux makinede:

```bash
bash scripts/setup_gpu.sh
```

Betik ortamı kurar, testleri çalıştırır, belleğe uygun yapılandırmayı seçer ve
planı gösterir. Eğitimi başlatmaz. Makine kapanırsa `out/` klasörünü koruyun:
aynı `apply` komutu kaldığı yerden devam eder.

---

## 7.7 Sınırlar

- Üretilen kod ayrı bir süreçte, ağsız ve kısıtlı izinlerle sınanır. Bu,
  kazalara karşı yeterlidir, kararlı bir saldırgana karşı değildir.
- Sohbetteki `/calistir` kodu gösterir, onayınızı ister ve sizin
  yetkilerinizle çalıştırır.
- Öğretmenin bilmediğini öğrenci de öğrenemez. Olgusal doğruluğun tavanı
  öğretmendir.
- Ticari bir hizmetin cevaplarıyla eğitmeyin. Çoğu, rakip model eğitmeyi
  kullanım koşullarında yasaklar.

---

## 7.8 Kaynakça

- Wang ve ark. (2022), *Self-Instruct: Aligning Language Models with Self-Generated Instructions*, arXiv:2212.10560.
- Kim ve Rush (2016), *Sequence-Level Knowledge Distillation*, arXiv:1606.07947.
- Agarwal ve ark. (2023), *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD), arXiv:2306.13649.
- Bai ve ark. (2022), *Constitutional AI: Harmlessness from AI Feedback*, arXiv:2212.08073.
- Lee ve ark. (2023), *RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback*, arXiv:2309.00267.
- Rafailov ve ark. (2023), *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, arXiv:2305.18290.
- Shao ve ark. (2024), *DeepSeekMath* (GRPO), arXiv:2402.03300.
- Bradley ve Terry (1952), *Rank Analysis of Incomplete Block Designs*, Biometrika 39.
- Wilson (1927), *Probable Inference, the Law of Succession, and Statistical Inference*, JASA 22.

---

**[← Ek A — Notasyon](06-notation-and-terms.md) | [İçindekiler](README.md) | Sonraki: [8. Harness →](08-harness.md)**
