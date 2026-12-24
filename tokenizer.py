"""从零实现的 byte-level BPE 词表。

>此处代码完全由ai完成
分工：
    训练   —— 用 HuggingFace ``tokenizers``（Rust 实现，几秒就能训完）。
                这只是一次性动作，装不装都不影响推理。
    运行   —— 编码/解码完全由本文件的纯 Python 实现负责，
                所以模型包不依赖任何第三方库，和项目"纯 NumPy"的定位一致。

为什么切分和训练的切分必须一致：
    BPE 的合并只在"预切分的词"内部进行。如果训练时按 A 规则切词、
    推理时按 B 规则切，虽然还能工作（byte 兜底），但压缩率会明显变差。
    所以训练时先把语料按 ``pre_tokenize`` 切成词、用 ``\\x00`` 连起来喂给
    tokenizers，推理时再用同一个 ``pre_tokenize``，保证逐词一致。

词表结构：
    id 0 .. V-1      BPE token（256 个单字节是基础字母表，其余是合并产物）
    id V .. V+k-1    特殊 token（<|im_start|> / <|im_end|> / <|endoftext|>）
    总大小 = V + k，正好等于 ``LLM`` 里 embedding 的行数。

用法::

    from numpy_mini_transformer.tokenizer import train_bpe, BPETokenizer
    tok = train_bpe(open("corpus.txt").read(), vocab_size=16000,
                    out_path="vocab_zh_16k.json")
    tok.encode("自然语言处理")        # -> [ids]
    tok.decode(ids)                  # -> 字符串
"""

import json
import re

SPECIAL_TOKENS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]

# ---------------- GPT-2 风格的 byte <-> unicode 映射 ----------------
def _bytes_to_unicode() -> dict:
    """把 256 个字节映射成可打印的 unicode 字符（GPT-2 的约定）。"""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_UNICODE = _bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}


def pre_tokenize(text: str) -> list:
    """
    把文本切成 BPE 的基本单位：连续空白 / 连续字母数字 / 连续标点。

    中文没有空格，所以一整段中文会是一个"词" —— 这正是我们要的：
    合并可以跨越整句，学出"自然语言"这类多字 token。
    这个函数是训练和推理共用的唯一口径。
    """
    out = []
    buf = []
    kind = -1
    for ch in text:
        if ch.isspace():
            k = 0
        elif ch.isalnum():
            k = 1
        else:
            k = 2
        if k != kind and buf:
            out.append("".join(buf))
            buf = []
        kind = k
        buf.append(ch)
    if buf:
        out.append("".join(buf))
    return out


def _token_to_bytes(tok: str) -> bytes:
    """词表里的 token 字符串 -> 原始字节。"""
    try:
        return bytes(UNICODE_TO_BYTE[ch] for ch in tok)
    except KeyError as exc:  # 特殊 token 不走 byte 映射
        raise ValueError(f"token {tok!r} 含非法 byte-level 字符") from exc


class BPETokenizer:
    """byte-level BPE，接口与 ``llm.Tokenizer`` 协议一致。"""

    def __init__(self, tokens: list, merges: list, special_tokens: list = None):
        """
        :param tokens: 按 id 排列的 BPE token 列表（id = 下标）
        :param merges: 合并表，按优先级排列，元素是 (左, 右) 或 [左, 右]
        :param special_tokens: 特殊 token，id 接在 tokens 之后
        """
        self.tokens = list(tokens)
        self.merges = [(a, b) for a, b in merges]
        self.ranks = {(a, b): i for i, (a, b) in enumerate(self.merges)}
        self.vocab_index = {t: i for i, t in enumerate(self.tokens)}
        self.token_bytes = [_token_to_bytes(t) for t in self.tokens]

        self.special_tokens = list(special_tokens or [])
        self.special_ids = {t: len(self.tokens) + i
                            for i, t in enumerate(self.special_tokens)}
        self._special_re = (
            re.compile("(" + "|".join(map(re.escape, self.special_tokens)) + ")")
            if self.special_tokens else None
        )
        self._cache = {}

    # ---------- 基本属性 ----------
    @property
    def vocab_size(self) -> int:
        return len(self.tokens) + len(self.special_tokens)

    @property
    def eos_id(self):
        """停止符 <|im_end|> 的 id；词表里没有则 None。"""
        return self.special_ids.get("<|im_end|>")

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (f"BPETokenizer(vocab={self.vocab_size}, "
                f"merges={len(self.merges)}, specials={self.special_tokens})")

    # ---------- 编码 ----------
    def _bpe(self, word: str) -> list:
        """在一个 byte-level 字符串内部反复合并优先级最高的相邻对。"""
        cached = self._cache.get(word)
        if cached is not None:
            return cached

        parts = list(word)
        while len(parts) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_i < 0:
                break
            parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]

        if len(self._cache) > 200_000:  # 防止长时间训练时缓存无限膨胀
            self._cache.clear()
        self._cache[word] = parts
        return parts

    def _encode_word(self, word: str) -> list:
        raw = word.encode("utf-8")
        s = "".join(BYTE_TO_UNICODE[b] for b in raw)
        return [self.vocab_index[t] for t in self._bpe(s)]

    def encode(self, text: str) -> list:
        """
        文本 -> id 列表。特殊 token 会被整体识别成单个 id（默认允许）。

        :param text: 任意字符串
        :return: list[int]
        """
        if not text:
            return []
        if self._special_re is None:
            pieces = [text]
        else:
            pieces = self._special_re.split(text)

        ids = []
        for piece in pieces:
            if not piece:
                continue
            sid = self.special_ids.get(piece)
            if sid is not None:
                ids.append(sid)
            else:
                for w in pre_tokenize(piece):
                    ids.extend(self._encode_word(w))
        return ids

    # ---------- 解码 ----------
    def decode_single_token_bytes(self, token_id: int) -> bytes:
        """单个 id -> 原始字节（流式输出靠它 + 增量 UTF-8 解码器）。"""
        token_id = int(token_id)
        if 0 <= token_id < len(self.token_bytes):
            return self.token_bytes[token_id]
        j = token_id - len(self.tokens)
        if 0 <= j < len(self.special_tokens):
            return self.special_tokens[j].encode("utf-8")
        raise KeyError(f"token id 越界: {token_id}（词表大小 {self.vocab_size}）")

    def decode(self, ids) -> str:
        """id 列表 -> 字符串。非法字节用 U+FFFD 替换，不抛异常。"""
        buf = bytearray()
        for i in ids:
            buf.extend(self.decode_single_token_bytes(i))
        return bytes(buf).decode("utf-8", errors="replace")

    # ---------- 存盘 / 读取 ----------
    def save(self, path: str):
        payload = {
            "version": 1,
            "type": "bytelevel_bpe",
            "pre_tokenizer": "class-run",
            "special_tokens": self.special_tokens,
            "tokens": self.tokens,
            "merges": [[a, b] for a, b in self.merges],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if d.get("type") != "bytelevel_bpe":
            raise ValueError(f"{path} 不是 bytelevel_bpe 词表")
        return cls(d["tokens"], d["merges"], d.get("special_tokens", []))


def train_bpe(texts, vocab_size: int = 16000, out_path: str = None,
              min_frequency: int = 2, special_tokens: list = None,
              verbose: bool = True) -> BPETokenizer:
    """
    训练一个 byte-level BPE 词表。

    需要 ``tokenizers``（只在训练时用，装一次即可）：
        pip install tokenizers -i https://pypi.tuna.tsinghua.edu.cn/simple

    :param texts: 语料字符串，或字符串列表
    :param vocab_size: 目标词表大小（含 256 个基础字节，不含特殊 token）
    :param out_path: 存盘路径（json），None 表示不存
    :param min_frequency: 合并的最低频次
    :param special_tokens: 默认 <|im_start|> / <|im_end|> / <|endoftext|>
    :param verbose: 打印训练进度
    :return: BPETokenizer
    """
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers import decoders, models, pre_tokenizers, trainers

    special_tokens = SPECIAL_TOKENS if special_tokens is None else list(special_tokens)
    if isinstance(texts, str):
        texts = [texts]

    # 按 pre_tokenize 切成词，用 \x00 连接；训练和推理因此共用同一套切分
    words = []
    for t in texts:
        words.extend(pre_tokenize(t.replace("\x00", " ")))
    corpus = "\x00".join(words)
    if verbose:
        print(f"[train_bpe] 语料 {len(corpus):,} 字符 / {len(words):,} 个词")

    hf = HFTokenizer(models.BPE(unk_token=None))
    hf.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split("\x00", behavior="removed"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    hf.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[],  # 特殊 token 由我们自己追加，保证 id 位置可控
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=min_frequency,
        show_progress=verbose,
    )
    hf.train_from_iterator([corpus], trainer=trainer)

    d = json.loads(hf.to_str())["model"]
    vocab = d["vocab"]  # token -> id
    n = len(vocab)
    tokens = [None] * n
    for tok, i in vocab.items():
        tokens[i] = tok
    merges = [(a, b) for a, b in d["merges"]]

    tk = BPETokenizer(tokens, merges, special_tokens)
    if verbose:
        print(f"[train_bpe] 词表 {tk.vocab_size}（BPE {n} + 特殊 {len(special_tokens)}），"
              f"合并 {len(merges)} 条")
    if out_path:
        tk.save(out_path)
        if verbose:
            print(f"[train_bpe] 已保存 {out_path}")
    return tk


# ---------------- 命令行 ----------------
def _main():
    import argparse

    p = argparse.ArgumentParser(description="训练 byte-level BPE 词表")
    p.add_argument("--data", required=True, nargs="+", help="语料文件（utf-8）")
    p.add_argument("--vocab-size", type=int, default=16000)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--out", type=str, default="vocab.json")
    p.add_argument("--test", type=str, default=None, help="held-out 文本，用来量压缩率")
    args = p.parse_args()

    text = "\n".join(open(f, encoding="utf-8").read() for f in args.data)
    tk = train_bpe(text, vocab_size=args.vocab_size, out_path=args.out,
                   min_frequency=args.min_frequency)

    # 自检：往返
    probe = text[:2000]
    ids = tk.encode(probe)
    assert tk.decode(ids) == probe, "往返解码不一致"
    print(f"\n自检：{len(probe)} 字符 <-> {len(ids)} token "
          f"（{len(probe) / max(1, len(ids)):.2f} 字符/token）")

    if args.test:
        held = open(args.test, encoding="utf-8").read()
        ids = tk.encode(held)
        assert tk.decode(ids) == held
        print(f"held-out：{len(held)} 字符 -> {len(ids)} token "
              f"（{len(held) / max(1, len(ids)):.2f} 字符/token）")


if __name__ == "__main__":
    _main()
