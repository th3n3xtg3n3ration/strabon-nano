**[← Ek A — Notasyon](06-notation-and-terms.md) | [İçindekiler](README.md)**

---

# 7. Eğitim sonrası hizalama

Ön eğitim dili öğretir, sohbet etmeyi ve işe yarar kod yazmayı öğretmez. Bu
bölüm, açık bir taban modeli Türkçe sohbet eden ve kod yazan bir asistana
dönüştüren hattı ve onu yöneten harness'ı anlatır.

Sıfırdan eğitilen 10-50 milyon parametrelik modeller bu iş için yeterli
değildir. Bu yüzden hat, Apache 2.0 lisanslı Qwen modellerinden başlar.

## 7.1 Hızlı başlangıç

```bash
pip install -r requirements-align.txt
python -m strabon.harness plan configs/smoke.json
python -m strabon.harness apply configs/smoke.json --approve <plan kimliği>
python -m strabon.align.chat --project configs/smoke.json
```

| Yapılandırma | Donanım | Öğrenci | Öğretmen |
|---|---|---|---|
| `smoke` | 16 GB Mac | hamza-small, yalnızca hattı denemek için | Qwen3 8B (Ollama) |
| `mac` | 16 GB Mac | Qwen3 0.6B | Qwen3 8B (Ollama) |
| `gpu-l4` | 24 GB GPU | Qwen3.5 2B | Qwen3.5 9B (vLLM) |
| `gpu-a100` | 40 GB GPU | Qwen3.5 4B | Qwen3.5 9B (vLLM) |

`smoke` ve `mac`, Ollama'da `hezarfen-qwen3-8b-16k` adlı modeli bekler. Başka
bir makinede `teacher.model` değerini `qwen3:8b` yapın.

## 7.2 Aşamalar

| Aşama | Yöntem | Ne yapar |
|---|---|---|
| `prompts` | Öz-yönerge üretimi | Öğretmen istek ve kod görevi yazar. Her görevin çözümü kendi testlerinden geçmek zorundadır |
| `distill` | Dizi düzeyinde damıtma | Öğretmen yanıtlar. Kod yalnızca bütün testleri geçerse veriye girer |
| `sft` | Denetimli ince ayar | Kayıp yalnızca cevap üzerinde hesaplanır |
| `gkd` | Logit damıtma (GKD) | Öğrenci, kısmen kendi yazdığı metinde öğretmenin dağılımına yaklaşır |
| `constitution` | Constitutional AI | Öğrenci yanıtlar, öğretmen `configs/constitution.json` ilkelerine göre eleştirir ve düzeltir |
| `sft_cai` | Denetimli ince ayar | Düzeltilmiş cevaplarla eğitim |
| `feedback` | RLAIF | Öğrencinin birden çok cevabı sıralanır: kod testle, sohbet hakemle |
| `reward` | Ödül modeli | Bradley-Terry kaybı |
| `dpo` | DPO | Etiket gürültüsüne karşı yumuşatmalı tercih eniyilemesi |
| `grpo` | Pekiştirmeli öğrenme | Kodun ödülü testler, sohbetin ödülü ödül modelidir |
| `evaluate` | Değerlendirme | Ayrılmış isteklerde bütün adayları karşılaştırır, şampiyonu seçer |

**Kayıplar.** $s$ öğrenci, $t$ öğretmen dağılımı, $m = \beta t + (1-\beta)s$:

$$
\mathcal{L}_{\text{GKD}} = \beta\, \mathrm{KL}(t \,\|\, m) + (1-\beta)\, \mathrm{KL}(s \,\|\, m)
$$

$y^+$ seçilen, $y^-$ elenen cevap, $\epsilon$ yanlış etiket payı ve
$h = \beta \left[ \log \frac{\pi(y^+)}{\pi_{0}(y^+)} - \log \frac{\pi(y^-)}{\pi_{0}(y^-)} \right]$:

$$
\mathcal{L}_{\text{DPO}} = -(1-\epsilon) \log \sigma(h) - \epsilon \log \sigma(-h)
$$

GRPO'da bir isteğin $G$ cevabı kendi grubuna göre puanlanır,
$A_i = (r_i - \bar r) / (\sigma_r + \varepsilon)$. Referansa uzaklık bir KL
terimiyle cezalandırılır. Bu ceza, modelin ödül modelinin açıklarını
sömürmesini sınırlar.

## 7.3 Sonuçlara neden güvenilebilir

- Ayrılmış istekler hiçbir eğitim aşamasına girmez, bunu bir test denetler.
- Hakem her çifti iki sırada da görür. Kendisiyle çelişen karar atılır.
- Kod puanını hakem değil testler verir.
- Kod başarısı `sft`'nin altına düşen aday, sohbette ne kadar iyi olursa olsun
  şampiyon olamaz.
- `scoreboard.json` %95 güven aralıklarını da yazar. Aralıklar örtüşüyorsa fark
  kanıtlanmış değildir.

Hakem ile öğretmen aynı modeldir. Sohbet puanı bu yüzden "öğretmenin
beğenisine yakınlık" olarak okunmalıdır. İnsan tercihi bundan daha değerlidir.

## 7.4 İnsan geri bildirimi

Sohbette `/sec` yazınca ikinci bir cevap üretilir ve hangisinin iyi olduğu
sorulur. Seçim `data/human_pairs.jsonl` dosyasına yazılır. Dosya değişince
harness yalnızca `reward`, `dpo` ve onlardan sonra gelen aşamaları yeniden
planlar.

## 7.5 Harness

| Komut | İş |
|---|---|
| `check` | Yapılandırmayı denetler, bütün hataları bir kerede söyler |
| `plan` | Neyin çalışacağını, nedenini ve indirilecek modelleri gösterir |
| `apply --approve <id>` | Yalnızca okuduğunuz planı uygular |
| `status`, `log` | Aşamaların ölçümleri ve olay kaydı |
| `stop` | Çalışan aşamayı durdurur |
| `stale` | Artık kullanılmayan sonuç klasörlerini listeler, silmez |
| `kinds` | Bütün aşama türleri ve parametreleri |

Her aşamanın anahtarı; ayarlarının, okuduğu dosyaların ve bağlı olduğu
aşamaların özetidir. Sonuçlar bu anahtarla adlandırılan klasörde durur. Bir
ayar değişince yalnızca o aşama ve sonrası yeniden çalışır. Yarıda kesilen
aşama kaldığı yerden sürer.

## 7.6 Google GPU

GPU kiralamadan önce `smoke`'un kendi makinenizde sonuna kadar çalıştığını
görün. Sonra Linux makinede:

```bash
bash scripts/setup_gpu.sh
```

Betik ortamı kurar, testleri çalıştırır, belleğe uygun yapılandırmayı seçer ve
planı gösterir. Eğitimi başlatmaz. Makine kapanırsa `out/` klasörünü koruyun:
aynı `apply` komutu kaldığı yerden devam eder.

## 7.7 Sınırlar

Üretilen kod ayrı bir süreçte, ağsız ve kısıtlı izinlerle sınanır. Bu,
kazalara karşı yeterlidir, kararlı bir saldırgana karşı değildir. Sohbetteki
`/calistir` ise kodu gösterir, onayınızı ister ve sizin yetkilerinizle
çalıştırır.
