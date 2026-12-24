# numpy-mini-transformer

**v0.6.0**

用纯 NumPy 从零实现 Transformer 与自回归语言模型，并附带一个训练好的
**猫娘助手**权重、词表和编码器 —— 拿到权重就能对话。

- **纯 NumPy**：无 PyTorch / TensorFlow 依赖，反向传播全部numpy实现
- **transformer** 一个仅使用解码器（Decoder-only）架构的 Transformer 语言模型；稠密模型；无多头,支持kvcache增量解码。
- **LLM**  简易自回归语言模型封装类。格式化上下文存储
- **扁平化权重获取** 

> 纯玩具项目，不能训练真正的 LLM —— 但足够跑通「预训练 → 微调 → 对话」
---

## 1.快速开始

```bash
python chat.py               # 交互对话
python chat.py 你是谁         # 问一句就退出
```

```
参数 17,648,643 | system='你是一个猫娘助手' | temperature=0.7 | rep=1.2

你　　：你是谁？
喵百科：人家是学会讲百科的猫娘喵，能帮人类解答各种问题喵。

你　　：你住在哪里？
喵百科：人家住在图书馆阁楼，是人类学百科喵。
```

对话需要三个文件，放在脚本同目录：

| 文件 | 说明 | 缺失时 |
|---|---|---|
| `w.npz` | 权重（约 212 MB） | `chat.py` 直接报错退出 |
| `vocab_wiki_16k.json` | BPE 词表（16,003） | 同上 |
| `tokenizer.py` | BPE 编解码器 | 同上 |

> `w.npz` 有 212 MB，超过 GitHub 单文件 100 MB 限制，已放在
> [**Release v0.6.0**](https://github.com/xyzYaeMiko/numpy-mini-transformer/releases/tag/v0.6.0)
> 的 Assets 里，点这里直接下载：
> [w.npz](https://github.com/xyzYaeMiko/numpy-mini-transformer/releases/download/v0.6.0/w.npz)。
> 下载后放到本目录（与 `chat.py` 同级）即可。

只想验证前向传播、不装词表也没关系：不传 `tokenizer` 时 `LLM` 会退回
tiktoken 的 `cl100k_base`（GPT-3.5 / GPT-4 同款）加随机权重。

## 2.调用方式

### LLM（对话）

```python
import numpy as np
from numpy_mini_transformer import LLM
from tokenizer import BPETokenizer

w = np.load("w.npz")      # 结构 + 生成参数都在里面（或者使用自己的权重文件）
llm = LLM(d_model=int(w["d_model"]), n_layers=int(w["n_layers"]),
          vocab_size=int(w["vocab_size"]),
          tokenizer=BPETokenizer.load("vocab_wiki_16k.json"),
          system_content=str(w["system_prompt"]),
          temperature=float(w["temperature"]),
          repetition_penalty=float(w["repetition_penalty"]))
llm.set_w(w["w"])

while True:                                     # 直接调用，返回 str
    print(llm(input("你："), max_new_tokens=int(w["max_new_tokens"])))
```

### Transformer（只要 logits）

```python
import numpy as np
from numpy_mini_transformer import Transformer

model = Transformer(vocab_size=16003, d_model=320, n_layers=6)
logits = model.forward(np.array([[1, 2, 3]]))             # (1, 3, 16003)
logits = model.forward(np.array([[4]]), kv_cache=True)    # 增量解码
```

## 3.目录结构

```
numpy-mini-transformer/
├── numpy_mini_transformer/    # 包本体
│   ├── llm/                   #   LLM 封装、采样、损失、优化器
│   └── transformer/           #   Transformer、各层、算子
├── chat.py                    # 对话脚本
├── tokenizer.py               # BPE 编解码
├── vocab_wiki_16k.json        # 词表
├── w.npz                      # 训练好的权重
├── docs/training_curves.png   # 训练曲线
├── test.py                    # 自检（python test.py，10 项）
└── README.md
```

## 4.权重文件（`w.npz`）

| 字段 | 值 |
|---|---|
| 参数量 | **17,648,643** |
| 结构 | `d_model=320`，`n_layers=6`，单头注意力 |
| 词表 | 16,003（BPE） |
| 主体参数 | 7.4M（词嵌入 + 输出层占 58%） |
| 预训练 | 1.15 亿 token（维基 + 自然语料），14,000 步，val 4.38 |
| 微调 | 7,316 条问答，1,500 步，val **2.40** |
| 训练硬件 | RTX 4070 Laptop（8 GB），PyTorch 训练 / NumPy 推理 |

除 `w` 之外，`w.npz` 里还带着：

```
step, d_model, n_layers, vocab_size      # 结构
opt_t, opt_lr, opt_m, opt_v              # Adam 状态（可续训）
system_prompt, temperature,               # 生成参数
repetition_penalty, repeat_window, max_new_tokens
```

### 训练曲线

| | |
|---|---|
| **预训练** | 1.15 亿 token，loss 10.1 → 4.4，验证集最低 **4.38** |
| **微调** | 7,316 条问答，验证集最低 **2.40**（第 600 步），之后开始过拟合 |

微调曲线后段的上升是典型的过拟合 —— 所以权重取的是 **step 600 的检查点**，不是最后一版。

![训练曲线](docs/training_curves.png)

### 能力边界

| ✅ 能做              | ❌ 做不好 |
|-------------------|---|
| 稳定的猫娘语气，问与答之间有相关性 | 知识（会一本正经地编） |

>**训练代码不在本仓库**：预训练与监督微调（SFT）的脚本由 AI 生成，未随仓库发布；
>  本仓库只包含推理实现、BPE 词表与训练好的权重。

## 5.反向传播示意图

![反向传播计算图](./docs/attn_backprop.png)

## 6.版本

```
__version__ = "0.6.0"
__author__ = 'xyzYaeMiko'
```

