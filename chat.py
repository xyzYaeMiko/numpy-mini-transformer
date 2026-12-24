
import os
import sys

import numpy as np

from numpy_mini_transformer import LLM
from tokenizer import BPETokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHT = os.path.join(HERE, "w.npz")
VOCAB = os.path.join(HERE, "vocab_wiki_16k.json")

w = np.load(WEIGHT)


def read(key, default):
    """从权重里取一个可选配置，没有就用默认值。"""
    return w[key].item() if key in w.files else default


tokenizer = BPETokenizer.load(VOCAB)
llm = LLM(d_model=int(w["d_model"]),
          n_layers=int(w["n_layers"]),
          vocab_size=int(w["vocab_size"]),
          tokenizer=tokenizer,
          system_content=read("system_prompt", "你是一个猫娘助手"),
          temperature=read("temperature", 0.7),
          repetition_penalty=read("repetition_penalty", 1.2),
          repeat_window=read("repeat_window", 48))
llm.set_w(w["w"].astype(np.float64))

MAX_NEW_TOKENS = read("max_new_tokens", 60)


def main():
    if len(sys.argv) > 1:                     # 命令行直接问
        for text in sys.argv[1:]:
            print("喵百科：", llm(text, max_new_tokens=MAX_NEW_TOKENS))
        return

    print(f"参数 {llm.transformer.n_params:,} | system={llm.system_content!r} "
          f"| temperature={llm.temperature} | rep={llm.repetition_penalty}")
    print("因为模型尺寸较小，故此处仅为一问一答，不具有长上下文记忆")
    print("去掉第64行代码‘llm.clear_content()’，即可保留上下文")
    while True:
        try:
            text = input("\n你　　：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() in ("exit", "quit", "q"):
            break
        print("喵百科：", llm(text, max_new_tokens=MAX_NEW_TOKENS))
        llm.clear_content()


if __name__ == "__main__":
    main()
