"""A tiny random chat model and a scripted teacher, so tests need no download."""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ANSWER = ("Bu sorunun cevabı kısaca şöyledir: önce konuyu öğrenir, sonra örnek çözer, "
          "en sonunda öğrendiğini uygularsın.")


def make_model(folder: Path) -> str:
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator([ANSWER] * 4, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<|pad|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>",
                                        pad_token="<|pad|>")
    tokenizer.save_pretrained(folder)
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        bos_token_id=None)).save_pretrained(folder)
    return str(folder)


def _reply(prompt: str, seed: int, schema: dict | None):
    fields = set((schema or {}).get("properties", {}))
    if "istekler" in fields:
        subjects = ["kediler", "yıldızlar", "ekmek yapımı", "satranç", "denizler", "dağcılık",
                    "şiir okumak", "bütçe tutmak"]
        subject = subjects[seed % len(subjects)]
        return {"istekler": [f"{subject} hakkında {w} anlatır mısın?" for w in (
            "kısaca bilgi verip örnek", "çocuklara uygun masal", "tarihsel gelişimi tablo halinde",
            "bugün öğrendiğim ilginç gerçekleri")]}
    if "cozum" in fields:
        n = seed + 2
        return {"gorev": f"carp_{n} adlı fonksiyonu yaz: verilen x sayısını {n} ile "
                         "çarpıp döndürsün. "
                         + ["Liste", "Sözlük", "Küme", "Metin", "Dosya", "Sayı"][seed % 6]
                         * (seed + 1),
                "fonksiyon": f"carp_{n}", "cozum": f"def carp_{n}(x):\n    return x * {n}",
                "testler": [f"assert carp_{n}({i}) == {i * n}" for i in (1, 2, 3, 5)]}
    if "sorun_var" in fields:
        return {"elestiri": "Cevap anlaşılır değil.", "sorun_var": True}
    if "kazanan" in fields:         # an honest judge: prefers the readable answer
        first = prompt.split("CEVAP A\n")[1].split("\n\nCEVAP B")[0]
        return {"gerekce": "Daha anlaşılır.", "kazanan": "A" if ANSWER in first else "B"}
    task = re.search(r"carp_(\d+)", prompt)
    if task:
        return (f"İstenen fonksiyon verilen sayıyı çarpıp döndürür.\n```python\n"
                f"def carp_{task[1]}(x):\n    return x * {task[1]}\n```")
    return ANSWER


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        schema = body.get("response_format", {}).get("json_schema", {}).get("schema")
        reply = _reply(body["messages"][-1]["content"], body["seed"], schema)
        text = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        data = json.dumps({"choices": [{"message": {"content": text},
                                        "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


def start_teacher() -> tuple[ThreadingHTTPServer, dict]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, {"kind": "openai", "model": "scripted", "parallel": 4,
                    "url": f"http://127.0.0.1:{server.server_port}"}
