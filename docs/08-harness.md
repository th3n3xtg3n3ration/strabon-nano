**[← 7. Eğitim sonrası hizalama](07-post-training.md) | [İçindekiler](README.md)**

---

# 8. Harness

Eğitim sonrası hattı on aşamadır ve saatler sürer. Elle yürütülen böyle bir
hat iki biçimde bozulur: bir adım unutulur ya da eski bir sonuç yeni ayarlarla
karıştırılır. Harness bu iki hatayı yapısal olarak imkânsız kılar.

![Harness bir koşuyu nasıl yürütür](assets/harness.svg)

Bu bölüm harness'ı kullanmayı ve ona yeni bir aşama eklemeyi anlatır.

---

## 8.1 Proje dosyası

Bir koşu, `configs/` altındaki bir JSON dosyasıdır. Kısaltılmış hâli:

```json
{
  "name": "smoke",
  "defaults": {
    "teacher": {"kind": "ollama", "model": "hezarfen-qwen3-8b-16k"},
    "max_tokens": 300
  },
  "stages": {
    "prompts": {"kind": "prompts", "minutes": 60,
                "with": {"chat": 10, "code": 5, "held_out": 0.2}},
    "distill": {"kind": "distill", "minutes": 60,
                "with": {"prompts": ["@prompts/prompts.jsonl"]}},
    "sft":     {"kind": "sft", "minutes": 60,
                "with": {"model": "emrecanacikgoz/hamza-small",
                         "data": ["@distill/sft.jsonl"]},
                "gates": [["improvement", ">", 0]]}
  }
}
```

| Alan | Anlamı |
|---|---|
| `kind` | Aşamanın türü. `harness kinds` hepsini parametreleriyle listeler |
| `with` | Türün parametreleri. Verilmeyen `defaults`'tan, o da yoksa türün varsayılanından gelir |
| `minutes` | Süre sınırı. Aşama bu sürede kaydedip çıkmalıdır |
| `gates` | Ölçüm eşikleri. Biri tutmazsa koşu orada durur |
| `attempts` | En çok kaç kez deneneceği, varsayılan 2 |

**Bağımlılık yalnızca bir yoldan kurulur:** `"@aşama/dosya"`. `distill`,
`@prompts/prompts.jsonl` dediği için `prompts`'tan sonra çalışır. Ayrı bir
sıra listesi yoktur; sıra bu başvurulardan çıkarılır. Döngü varsa `check`
reddeder.

---

## 8.2 Denetle

```
$ python -m strabon.harness check configs/smoke.json
ok: smoke, 10 stages
```

Hatalı bir dosya, bütün sorunlarıyla birlikte bir kerede reddedilir. `sft`
yerine `stf` yazılmış ve `prompts` parametresi `prompt` olmuş bir dosya:

```
bad-project: typo.json has 6 problem(s):
    stage constitution: refers to unknown stage '@sft'
    stage distill: distill has no parameter 'prompt', it has teacher, prompts, tries, max_tokens
    stage distill: parameter 'prompts' is missing
    stage evaluate: refers to unknown stage '@sft'
    stage sft: unknown kind 'stf', use one of ai_feedback, constitutional, distill, dpo, ...
    stage sft_cai: refers to unknown stage '@sft'
  fix: correct the lines above, `harness kinds` lists every parameter
```

Her hatanın bir kodu (`bad-project`), bir açıklaması ve bir `fix` satırı
vardır. `--json` ile aynı bilgi makinenin okuyacağı biçimde gelir.

---

## 8.3 Planla

```
$ python -m strabon.harness plan configs/smoke.json
  run     prompts        0fa6301f13a0  never ran with these settings
  run     distill        cf7325488821  waits for prompts
  run     sft            7a1c89efc303  waits for distill
  ...
plan d6571da9: 10 to run, at most 600 minutes
```

Her satır bir aşamadır: ne olacağı (`run` ya da `keep`), anahtarı ve nedeni.
Son satır planın kimliğidir. İndirilmesi gereken bir model varsa plan onu da
söyler.

### Anahtar

Bir aşamanın anahtarı şunların özetidir:

- parametreleri,
- okuduğu dosyaların içeriği,
- bağlı olduğu aşamaların anahtarları,
- türünün sürümü.

Sonuç `out/<proje>/<aşama>/<anahtar>/` klasörüne yazılır. Bir ayar değişince
o aşamanın anahtarı, dolayısıyla ondan sonraki bütün aşamaların anahtarları
değişir ve yalnızca onlar yeniden çalışır. Önceki aşamalar `keep` olur.

Eski sonuçlar silinmez. Ayarı geri alırsanız eski anahtar geri gelir ve sonuç
yeniden kullanılır.

---

## 8.4 Onayla ve çalıştır

```bash
python -m strabon.harness apply configs/smoke.json --approve d6571da9
```

Harness planı yeniden hesaplar ve kimlik sizin okuduğunuzla aynı değilse
çalışmaz:

```
not-approved: the plan is d6571da9, not '0000'
  fix: read `harness plan`, then pass --approve d6571da9
```

Böylece "planı okudum, ama arada biri ayarı değiştirdi" durumu olamaz.

Her aşama ayrı bir süreçte çalışır. Bir aşamanın belleği, bir sonraki
başlamadan işletim sistemine geri verilir. Aşamanın süreci, onaylanan
anahtarı da yeniden denetler: koşu sürerken kod veya veri değiştiyse aşama
başlamaz ve yeni bir plan ister.

Hugging Face'ten model indirmek yalnızca `--allow-download` ile olur.

---

## 8.5 İzle

```bash
python -m strabon.harness status configs/smoke.json
python -m strabon.harness log configs/smoke.json
```

`status` her aşamanın durumunu (`waiting`, `running`, `done`, `failed`, `cut`),
süresini ve ölçümlerini gösterir. `log` olayları sırasıyla verir. Her aşama
klasöründe ayrıca kendi `log.txt` dosyası vardır.

---

## 8.6 Durdur ve sürdür

```bash
python -m strabon.harness stop configs/smoke.json
```

`stop` bir `STOP` dosyası bırakır. Harness bunu yarım saniye içinde görür ve
çalışan aşamaya durmasını söyler. Aşama açık dosyalarını kapatır ve çıkar.
Terminali kapatmak ya da `apply` sürecini sonlandırmak da aynı sonucu verir.

Sürdürmek için aynı `plan` ve `apply` yeterlidir. Biten aşamalar `keep` olur.
Yarıda kalan aşama yazdığı kayıtları atlar, eğitim aşamaları da son kontrol
noktasından devam eder. Kayıtlar geldikçe yazıldığı için kesinti en çok son
kaydı ya da son kontrol noktasından sonraki adımları kaybettirir.

---

## 8.7 Kapılar ve sınırlar

**Kapılar.** `"gates": [["pairs", ">=", 20]]`, `feedback` 20'den az çift
üretirse koşuyu durdurur. Sonraki aşamalar kötü veriyle saatler harcamaz.

**Süre.** `minutes` dolunca aşamaya kaydedip çıkması söylenir. Beş dakika
içinde çıkmazsa durdurulur.

**Disk.** Her aşamadan önce boş alan denetlenir. 5 GB'ın altındaysa koşu
başlamaz. Kullanılmayan sonuç klasörleri şöyle listelenir, hiçbiri silinmez:

```bash
python -m strabon.harness stale configs/smoke.json
```

**Tek koşu.** Aynı proje iki kez aynı anda çalışamaz; ikincisi `busy` hatası
alır.

---

## 8.8 Yeni bir aşama türü

Bir tür, `@kind` ile kaydedilen bir Python işlevidir:

```python
from strabon.harness.kinds import Param, kind

@kind("count", "Counts the lines of the given files.",
      {"data": Param("data", help="files to count")},
      outputs=["count.json"], metrics=["lines"])
def count(ctx) -> dict:
    lines = sum(len(open(path).readlines()) for path in ctx.p.data)
    (ctx.folder / "count.json").write_text(str(lines))
    return {"lines": lines}
```

| Ad | Anlamı |
|---|---|
| `ctx.p` | Denetlenmiş parametreler. `@` başvuruları gerçek yollara çevrilmiştir |
| `ctx.folder` | Aşamanın kendi klasörü. Yalnızca buraya yazın |
| `ctx.out_of_time()` | Süre bittiyse `True`. Uzun döngülerde sorun ve kaydedip çıkın |
| dönüş değeri | Ölçümler. `status` gösterir, kapılar bunlara bakar |

Kurallar:

1. Aşama her an kesilebilir. Dosyaya ekleyin, var olanı atlayın.
2. Kodda yaptığınız bir değişiklik eski sonuçları yanlış yapıyorsa türün
   `version` değerini artırın. Harness o aşamayı ve sonrasını yeniden çalıştırır.
3. Bir test ekleyin: `tests/test_align.py` küçük, rastgele bir modelle ve
   betikli bir öğretmenle ağ olmadan çalışır.

---

**[← 7. Eğitim sonrası hizalama](07-post-training.md) | [İçindekiler](README.md)**
