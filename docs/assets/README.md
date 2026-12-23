# Çizimler ve renkler

Belgelerdeki bütün çizimler tek bir paletten, logonun renklerinden çıkar.

| Ad | Renk | Kullanım |
|---|---|---|
| `ink` | `#16243F` | Başlıklar ve metin, logonun laciverti |
| `muted` | `#5B6475` | İkincil metin ve oklar |
| `line` | `#D9D2C5` | Kutu çerçeveleri |
| `paper` | `#FBF8F3` | Zemin, `logo-light.svg` ile aynı |
| `card` | `#FFFFFF` | Kutular |
| `cream` | `#F4EFE6` | Gruplar |
| `accent` | `#E0764F` | Dikkat edilecek tek şey, logodaki nokta |
| `soft` | `#FBE7DE` | Vurgulanan kutunun zemini |

Bir çizimde tek bir şey vurgulanır: okuyucunun ilk görmesi gereken adım.
Geri kalan her şey lacivert ve gridir.

## Bir çizimi değiştirmek

`model.svg`, `pretraining.svg`, `post-training.svg` ve `harness.svg` elle
yazılmaz. `scripts/draw_diagrams.py` içindeki işlevi değiştirin ve yeniden
üretin:

```bash
python scripts/draw_diagrams.py
```

`tests/test_docs.py`, dosyalar betiğin çıktısından farklıysa ya da paletin
dışında bir renk kullanılmışsa başarısız olur. Logo dosyaları elle çizilmiştir
ve bu denetimin dışındadır.
