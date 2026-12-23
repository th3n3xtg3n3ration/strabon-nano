"""
Draws the diagrams of the documentation from one palette.

The SVG files in docs/assets are this script's output; edit here, not there.
`tests/test_docs.py` fails when a file and this script disagree.

Run with:  python scripts/draw_diagrams.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets"

# The colours of the logo, and the only ones the drawings use.
PALETTE = {
    "ink": "#16243F",       # titles and text, the navy of the logo
    "muted": "#5B6475",     # secondary text and arrows
    "line": "#D9D2C5",      # borders
    "paper": "#FBF8F3",     # background, as in logo-light.svg
    "card": "#FFFFFF",
    "cream": "#F4EFE6",     # groups
    "accent": "#E0764F",    # the one thing to notice, the dot of the logo
    "soft": "#FBE7DE",      # background of an accented card
}

FONT = '-apple-system, "Segoe UI", Helvetica, Arial, sans-serif'


class Drawing:
    def __init__(self, width: int, height: int, title: str, lead: str, description: str):
        self.width, self.height = width, height
        self.title, self.lead, self.description = title, lead, description
        self.parts: list[str] = []

    def add(self, text: str) -> None:
        self.parts.append(text)

    def text(self, x: float, y: float, value: str, kind: str = "s", anchor: str = "middle") -> None:
        self.add(f'<text class="{kind}" x="{x:g}" y="{y:g}" text-anchor="{anchor}">'
                 f'{escape(value)}</text>')

    def card(self, x: float, y: float, w: float, h: float, title: str,
             lines: tuple[str, ...] = (), style: str = "card", code: bool = False) -> None:
        """A rounded box with a bold title and up to three lines under it."""
        dash = ' stroke-dasharray="6 5"' if style == "optional" else ""
        self.add(f'<rect class="{"card" if style == "optional" else style}" x="{x:g}" y="{y:g}" '
                 f'width="{w:g}" height="{h:g}" rx="12"{dash}/>')
        top = y + h / 2 - (len(lines) * 18) / 2 + 5
        self.text(x + w / 2, top, title, "c" if code else "h")
        for i, line in enumerate(lines):
            self.text(x + w / 2, top + 22 + i * 18, line)

    def group(self, x: float, y: float, w: float, h: float, label: str) -> None:
        self.add(f'<rect class="group" x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="16"/>')
        self.text(x + 18, y + 26, label, "g", "start")

    def arrow(self, *points: tuple[float, float], accent: bool = False, label: str = "",
              label_on: int = 0) -> None:
        """A line through the points, with its label above segment `label_on`."""
        path = " ".join(f"{'M' if i == 0 else 'L'}{x:g} {y:g}" for i, (x, y) in enumerate(points))
        self.add(f'<path class="{"hot" if accent else "arrow"}" d="{path}"/>')
        if label:
            (x1, y1), (x2, y2) = points[label_on], points[label_on + 1]
            self.text((x1 + x2) / 2, (y1 + y2) / 2 - 8, label, "l")

    def plus(self, x: float, y: float) -> None:
        """The sum of a residual connection, centred on (x, y)."""
        self.add(f'<circle class="card" cx="{x:g}" cy="{y:g}" r="14"/>')
        self.text(x, y + 6, "+", "h")

    def svg(self) -> str:
        p = PALETTE
        w, h = self.width, self.height
        head = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" \
viewBox="0 0 {self.width} {self.height}" role="img" aria-labelledby="t d">
  <title id="t">{escape(self.title)}</title>
  <desc id="d">{escape(self.description)}</desc>
  <defs>
    <marker id="head" orient="auto" markerWidth="5" markerHeight="5" refX="2" refY="2" \
overflow="visible"><path d="M0 0 L4 2 L0 4 Z" fill="{p['muted']}"/></marker>
    <marker id="head-hot" orient="auto" markerWidth="5" markerHeight="5" refX="2" refY="2" \
overflow="visible"><path d="M0 0 L4 2 L0 4 Z" fill="{p['accent']}"/></marker>
    <style>
      text {{ font-family: {FONT}; fill: {p['ink']}; }}
      .t {{ font-size: 28px; font-weight: 700; }}
      .lead {{ font-size: 15px; fill: {p['muted']}; }}
      .h {{ font-size: 15px; font-weight: 700; }}
      .c {{ font-size: 15px; font-weight: 700; font-family: ui-monospace, Menlo, monospace; }}
      .s {{ font-size: 13px; fill: {p['muted']}; }}
      .g {{ font-size: 13px; font-weight: 700; fill: {p['muted']}; letter-spacing: 1px; }}
      .l {{ font-size: 12px; fill: {p['muted']}; }}
      .card {{ fill: {p['card']}; stroke: {p['line']}; stroke-width: 1.5; }}
      .hot-card {{ fill: {p['soft']}; stroke: {p['accent']}; stroke-width: 1.5; }}
      .group {{ fill: {p['cream']}; stroke: none; }}
      .arrow {{ stroke: {p['muted']}; stroke-width: 2; stroke-linecap: round; fill: none; \
marker-end: url(#head); }}
      .hot {{ stroke: {p['accent']}; stroke-width: 2; stroke-linecap: round; fill: none; \
marker-end: url(#head-hot); }}
    </style>
  </defs>
  <rect width="{self.width}" height="{self.height}" fill="{p['paper']}"/>
  <text class="t" x="56" y="70">{escape(self.title)}</text>
  <text class="lead" x="56" y="102">{escape(self.lead)}</text>
"""
        return head + "\n".join(f"  {part}" for part in self.parts) + "\n</svg>\n"


def pretraining() -> Drawing:
    d = Drawing(1280, 400, "Ön eğitim hattı",
                "Her adım bir komuttur ve bir sonrakinin okuduğu dosyayı yazar.",
                "Veri indirilir ve süzülür, tokenizer eğitilir, metin kodlanır, model bir süre "
                "bütçesiyle eğitilir ve metin üretir.")
    steps = [
        ("İndir", ("FineWeb-2 %80", "Vikipedi %20"), "data download"),
        ("Süz", ("Türkçe harf oranı", "tekrar, tekilleştirme"), "data download"),
        ("Tokenizer", ("bayt düzeyi BPE", "kesme işaretine duyarlı"), "tokenizer"),
        ("Kodla", ("train.bin, val.bin", "uint16 dizisi"), "data tokenize"),
        ("Eğit", ("AdamW, kosinüs", "süre bütçesi"), "train"),
        ("Üret", ("sıcaklık, top-k", "top-p"), "sample"),
    ]
    width, gap, x, y = 172, 28, 56, 160
    for i, (title, lines, command) in enumerate(steps):
        left = x + i * (width + gap)
        d.card(left, y, width, 104, title, lines, "hot-card" if title == "Eğit" else "card")
        d.text(left + width / 2, y + 140, f"strabon.{command.split()[0]}", "l")
        if i:
            d.arrow((left - gap + 4, y + 52), (left - 6, y + 52))
    d.text(56, 352, "Eğitim her kontrol noktasında last.pt, doğrulama kaybı en düşük olduğunda "
                    "best.pt yazar. --resume kesilen koşuyu aynı ağırlıklara ulaşacak biçimde "
                    "sürdürür.", "s", "start")
    return d


def model() -> Drawing:
    d = Drawing(1280, 470, "Bir ileri geçiş",
                "Token kimlikleri vektöre döner, L blok boyunca işlenir ve yeniden sözlüğe "
                "izdüşürülür.",
                "Gömme, L kez tekrarlanan blok (RMSNorm, dikkat, artık toplama, RMSNorm, SwiGLU, "
                "artık toplama), son RMSNorm ve gömmenin devriğiyle logitler.")
    y, h = 210, 96
    mid = y + h / 2
    d.card(56, y, 120, h, "x", ("token kimlikleri",), code=True)
    d.card(208, y, 124, h, "Gömme E", ("V × d matris",))
    d.group(364, 132, 632, 252, "× L BLOK")
    d.card(400, y, 92, h, "RMSNorm", ())
    d.card(516, y, 132, h, "Dikkat", ("nedensel maske", "RoPE, GQA"), "hot-card")
    d.plus(686, mid)
    d.card(724, y, 92, h, "RMSNorm", ())
    d.card(840, y, 104, h, "SwiGLU", ("f = 8d/3",))
    d.plus(968, mid)
    d.card(1024, y, 96, h, "RMSNorm", ())
    d.card(1144, y, 96, h, "Eᵀ", ("bağlı ağırlık",))
    for left, right in ((176, 208), (332, 400), (492, 516), (648, 672), (700, 724),
                        (816, 840), (944, 954), (982, 1024), (1120, 1144)):
        d.arrow((left, mid), (right - 6, mid))
    # Each half of the block adds its result to what came in, along the residual path.
    d.arrow((380, mid), (380, 172), (686, 172), (686, mid - 20), label="artık yol", label_on=1)
    d.arrow((710, mid), (710, 352), (968, 352), (968, mid + 20), label="artık yol", label_on=1)
    d.text(1192, y + h + 30, "logitler z", "l")
    d.text(56, 428, "Normalizasyon her alt katmandan önce gelir (ön-norm). Artık yol bu yüzden "
                    "normalizasyona uğramaz ve derin ağ kararlı eğitilir. Ayrıntılar 2. bölümde.",
           "s", "start")
    return d


def post_training() -> Drawing:
    d = Drawing(1280, 560, "Eğitim sonrası hattı",
                "Üst sırada öğretmen veri üretir, alt sırada öğrenci eğitilir. Son aşama "
                "şampiyonu seçer.",
                "prompts ve distill veri üretir, sft eğitir, constitution cevapları düzeltir, "
                "sft_cai eğitir, feedback tercih çiftleri üretir, reward, dpo ve grpo eğitir, "
                "evaluate ayrılmış isteklerle şampiyonu seçer.")
    d.group(40, 130, 1200, 150, "ÖĞRETMEN VERİ ÜRETİR")
    d.group(40, 300, 1200, 150, "ÖĞRENCİ EĞİTİLİR")
    top, low, w, h = 166, 336, 136, 92

    def at(column: int) -> float:
        return 60 + column * 150

    d.card(at(0), top, w, h, "prompts", ("istek ve kod görevi", "testleriyle"), code=True)
    d.card(at(1), top, w, h, "distill", ("öğretmen cevabı", "kod testten geçer"), code=True)
    d.card(at(1), low, w, h, "sft", ("yalnız cevap", "eğitilir"), code=True)
    d.card(at(2), low, w, h, "gkd", ("logit damıtma", "isteğe bağlı"), "optional", code=True)
    d.card(at(2), top, w, h, "constitution", ("eleştir ve düzelt", "anayasaya göre"), code=True)
    d.card(at(3), low, w, h, "sft_cai", ("düzeltilmiş", "cevaplarla"), code=True)
    d.card(at(4), top, w, h, "feedback", ("RLAIF: iki sırada", "hakem, kodda test"), code=True)
    d.card(at(4), low, w, h, "reward", ("Bradley-Terry", "ödül modeli"), code=True)
    d.card(at(5), low, w, h, "dpo", ("tercih", "eniyilemesi"), code=True)
    d.card(at(6), low, w, h, "grpo", ("ödül: testler", "ve ödül modeli"), code=True)
    d.card(at(6), top, w, h, "evaluate", ("ayrılmış istekler", "güven aralığı"), "hot-card",
           code=True)
    mid = h / 2
    d.arrow((at(0) + w, top + mid), (at(1) - 6, top + mid))
    d.arrow((at(1) + w / 2, top + h), (at(1) + w / 2, low - 6))
    d.arrow((at(1) + w, low + mid), (at(2) - 6, low + mid))
    d.arrow((at(1) + w, low + 20), (at(2) - 6, top + h - 10))
    d.arrow((at(2) + w, top + h - 10), (at(3) + 30, low - 6))
    d.arrow((at(3) + w, low + 20), (at(4) - 6, top + h - 10))
    d.arrow((at(4) + w / 2, top + h), (at(4) + w / 2, low - 6))
    d.arrow((at(4) + w, top + h - 10), (at(5) + 30, low - 6))
    # dpo learns from the pairs; only grpo asks the reward model.
    d.arrow((at(4) + w / 2, low + h), (at(4) + w / 2, low + h + 12), (at(6) + 40, low + h + 12),
            (at(6) + 40, low + h + 6))
    d.arrow((at(5) + w, low + mid), (at(6) - 6, low + mid))
    d.arrow((at(6) + w / 2, low), (at(6) + w / 2, top + h + 6), accent=True)
    d.card(at(7), top, w, h, "şampiyon", ("sohbete", "açılır"), "hot-card")
    d.arrow((at(6) + w, top + mid), (at(7) - 6, top + mid), accent=True)
    d.text(56, 490, "Ayrılmış istekler hiçbir eğitim aşamasına girmez. Kod başarısı sft'nin "
                    "altına düşen aday, sohbette ne kadar iyi olursa olsun şampiyon olamaz.",
           "s", "start")
    d.text(56, 514, "Kesik çerçeve: gkd, smoke ve GPU yapılandırmalarında vardır, mac "
                    "yapılandırmasında yoktur.", "s", "start")
    return d


def harness() -> Drawing:
    d = Drawing(1280, 520, "Harness bir koşuyu nasıl yürütür",
                "Önce ne olacağını görürsünüz, sonra yalnızca gördüğünüz plan çalışır.",
                "Yapılandırma denetlenir ve planlanır. Plan kimliğiyle onaylanınca her aşama "
                "ayrı süreçte çalışır, sonucu anahtarıyla adlandırılan klasöre ve kaydı "
                "harness.db'ye yazılır. Kesilen koşu aynı komutla sürer.")
    y, h = 170, 104
    d.card(56, y, 196, h, "configs/mac.json", ("aşamalar, ayarlar,", "kapılar"), code=True)
    d.card(300, y, 180, h, "check", ("bütün hatalar", "bir kerede"), code=True)
    d.card(528, y, 180, h, "plan", ("ne çalışacak, neden", "plan kimliği"), code=True)
    d.card(756, y, 180, h, "siz onaylarsınız", ("--approve <kimlik>",), "hot-card")
    d.card(984, y, 240, h, "apply", ("her aşama ayrı süreçte", "kapı tutmazsa durur"), code=True)
    for left, right in ((252, 300), (480, 528), (708, 756), (936, 984)):
        d.arrow((left, y + h / 2), (right - 6, y + h / 2), accent=right == 984)
    d.card(840, 356, 184, 88, "out/<proje>/", ("<aşama>/<anahtar>/",), code=True)
    d.card(1056, 356, 168, 88, "harness.db", ("ölçümler, olaylar",), code=True)
    d.arrow((1060, y + h), (932, 350))
    d.arrow((1140, y + h), (1140, 350))
    d.text(56, 330, "Anahtar = ayarlar + okunan dosyalar + bağlı aşamaların anahtarları", "h",
           "start")
    d.text(56, 358, "Bir ayar değişince yalnızca o aşama ve ondan sonrakiler yeniden çalışır.",
           "s", "start")
    d.text(56, 384, "Kesilen aşama, aynı apply komutuyla kaldığı yerden sürer.", "s", "start")
    d.text(56, 410, "Model yalnızca --allow-download verildiğinde indirilir.", "s", "start")
    d.text(56, 436, "STOP dosyası ya da harness stop, çalışan aşamayı temiz biçimde durdurur.",
           "s", "start")
    return d


DRAWINGS = {"pretraining.svg": pretraining, "model.svg": model,
            "post-training.svg": post_training, "harness.svg": harness}


def render() -> dict[str, str]:
    return {name: make().svg() for name, make in DRAWINGS.items()}


if __name__ == "__main__":
    for name, text in render().items():
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"wrote docs/assets/{name}")
