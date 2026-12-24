import tiktoken
import numpy as np
from typing import Protocol
import codecs

from ..transformer import Transformer
from .loss import cross_entropy_loss  # 交叉熵损失
from .sampling import sample  # 采样器
from .optim import Adam  # 优化器

IM_END_TEXT = "<|im_end|>"  # 停止符本体：生成时一出现就该停
IM_END_TEMPLATE = IM_END_TEXT + "\n"  # 写进上下文时的完整形态（带换行）
IM_END_LEN = len(IM_END_TEMPLATE)  # 11


class Tokenizer(Protocol):
    """
    任何 tokenizer 都要满足这三个方法 + 一个属性。
    LLM 只依赖这个协议，不依赖具体实现。
    """

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...

    def decode_single_token_bytes(self, token_id: int) -> bytes: ...
    # 返回 bytes 而非 str：因为单个 token 可能是 UTF-8 的中途片段，
    # 需要配合 codecs 增量解码器使用（你现在的流式输出就靠这个）


class TiktokenTokenizer:
    def __init__(self, name: str = "cl100k_base"):
        import tiktoken
        self._enc = tiktoken.get_encoding(name)

    @property
    def vocab_size(self) -> int:
        return self._enc.n_vocab

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        return self._enc.decode_single_token_bytes(int(token_id))


class LLM:
    """
       简易自回归语言模型封装类。

       支持多轮聊天上下文管理、批量对话、采样生成、增量 UTF-8 解码、
       KV Cache、权重获取/设置以及单步训练。

       Parameters
       ----------
       system_content : str, optional
           系统提示词，默认为 "你是一个ai助手"。
       B : int, optional
           batch 数量，即同时维护几个对话，默认为 1。
           注意：当前实现中部分逻辑只有 B=1 时完全有效。
       d_model : int, optional
           模型隐藏维度，默认为 16。
       temperature : float, optional
           采样温度，默认为 0.8。
       seed : int, optional
           随机种子，默认为 0。
       n_layers : int, optional
           Transformer 层数，默认为 6。
       vocab_size : int or None, optional
           词表大小。若为 None，则使用 tiktoken 的 cl100k_base 词表大小。
       optimizer : "adam" or Adam or None, optional
           训练优化器，默认 "adam"。传 None 则退回原来逐层的 SGD（update_w）。
           Adam 状态在第一次 learn() 时才分配，纯推理的模型不会占这份内存。
       lr : float, optional
           优化器默认学习率，默认 1e-3。learn(lr=...) 显式传入时会覆盖它。

       Attributes
       ----------
       messages : list[list[dict]]
           每个 batch 一个消息列表，每个消息为 {"role": str, "content": str}。
       enc : tiktoken.Encoding
           token 编码器。
       _decoders : list[codecs.IncrementalDecoder]
           每个 batch 一个增量 UTF-8 解码器。
       vocab_size : int
           实际使用的词表大小。
       transformer : Transformer
           Transformer 模型实例。
       """

    def __init__(self, system_content: str = "你是一个ai助手", B: int = 1, d_model: int = 16, temperature: int = 0.8,
                 seed=0, n_layers: int = 6,
                 vocab_size: int = None,
                 tokenizer: Tokenizer | None = None,
                 optimizer: "str | Adam | None" = "adam",
                 lr: float = 1e-3,
                 repetition_penalty: float = 1.2,
                 repeat_window: int = 48,
                 ):
        """
        初始化 LLM 实例。

        :param system_content: str, optional
            系统提示词，默认为 "你是一个ai助手"。
        :param B:int, optional
            batch 数量，默认为 1。该参数与学习无关。
        :param d_model: int, optional
            模型隐藏维度，默认为 16。
        :param temperature:float, optional
            采样温度，默认为 0.8。
        :param seed:int, optional
            随机种子，默认为 0。
        :param n_layers: int, optional
            TransformerBlock 层数，默认为 6。
        :param vocab_size:int or None, optional 词表大小。若为 None，则使用 tiktoken 的 cl100k_base 词表大小。
        :param optimizer: "adam" / Adam 实例 / None，默认 "adam"。None 退回逐层 SGD。
        :param lr: 优化器默认学习率，默认 1e-3；learn(lr=...) 传入时覆盖
        """

        self.temperature = temperature
        self.repetition_penalty = repetition_penalty  # 重复惩罚，1.0 表示关闭
        self.repeat_window = repeat_window  # 只看最近多少个 token 是否重复
        self.B = B  # 该参数与学习无关
        self.system_content = system_content
        self.messages = []  # 格式化存储聊天  #当前模式下，只有B=1层是有效的
        self._messages_init_(B)

        self.tokenizer = tokenizer or TiktokenTokenizer("cl100k_base")  # 加载编码器, 默认 tiktoken（GPT-4 使用 cl100k_base）
        tok_vocab = self.tokenizer.vocab_size
        if vocab_size is None:
            self.vocab_size = tok_vocab
        else:
            if vocab_size != tok_vocab:
                raise ValueError(
                    f"vocab_size({vocab_size}) 与 tokenizer.vocab_size({tok_vocab}) 不一致。"
                    f"如果 tokenizer 是自定义的，请让二者匹配，否则 embedding 会越界。"
                )
            self.vocab_size = vocab_size  # 校验通过也要存下来，否则后面会 AttributeError

        self._decoders = [
            codecs.getincrementaldecoder("utf-8")(errors="replace")
            for _ in range(B)
        ]  # 加载增量解码器
        self.transformer = Transformer(
            vocab_size=self.vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            seed=seed,
        )

        # 优化器：字符串表示惰性创建（Adam 状态和参数同尺寸，纯推理时没必要占内存）；
        # None 表示退回原来逐层的 SGD；也可以直接传一个已构造好的优化器实例。
        if isinstance(optimizer, str) and optimizer.lower() != "adam":
            raise ValueError(f"未知优化器 {optimizer!r}，可选 'adam' 或 None")
        self._optimizer_spec = optimizer
        self._optimizer = None if isinstance(optimizer, (str, type(None))) else optimizer
        self._optimizer_lr = float(lr)

    def _messages_init_(self, B: int):
        """
          初始化消息列表。

        为每个 batch 创建一个新的对话，并在其中加入系统消息。
        :param B: batch 层数
        :return:
        """
        self.messages = []
        for _ in range(B):
            self.messages.append([{"role": "system", "content": self.system_content}])

    @staticmethod
    def _messages_to_ai_input_text(
            messages: [[{str: str}]]
    ) -> list[str]:
        """

        :param messages: [[{str:str}]]
        :return: (B, 1)  # str
        """
        ai_input_text_batch = []
        for content in messages:  # 提取单个对话的上下文 ->单个对话列表，元素为聊天气泡
            ai_input_text_content = ''  # 将对话列表转为格式化字符串
            for text in content:  # 从对话列表中提取聊天气泡 -> 字典
                role = text["role"]
                content = text['content']
                ai_input_text_content += f'<|im_start|>{role}\n{content}<|im_end|>\n'
            ai_input_text_batch.append(ai_input_text_content)
        return ai_input_text_batch  # (B, 1) str

    def _texts_to_token_id(self,
                           texts: list[str]
                           ):
        """

        :param texts:
        :return:
        """
        batch = []
        for text in texts:
            batch.append(self.tokenizer.encode(text))
        return batch

    def get_w(self) -> np.ndarray:
        """
        获取 transformer 权重

        :return: 权重（一维）
        """
        return self.transformer.get_w()

    def set_w(self, ws: np.ndarray):
        '''
          设置 Transformer 的权重。

        :param ws: (n, 1)一维数据集 list or np.array
        :return:
        '''
        if type(ws) == list:
            ws = np.asarray(ws)
        self.transformer.set_w(ws)

    def clear_content(self):
        """
          清空对话内容、增量解码器以及 KV Cache。

        调用后会重置 messages 为初始系统消息，并清空 Transformer 的 KV 缓存。
        :return:
        """
        self._messages_init_(self.B)  # 清空上下文
        self._decoders = [
            codecs.getincrementaldecoder("utf-8")(errors="replace")
            for _ in range(self.B)
        ]
        self.transformer.clear_kv_cache()  # 清空缓存

    def read_content(self, messages: [[dict]]):
        """
         读取外部消息作为上下文。

        会先调用 clear_content() 清空当前内容，然后设置新的 messages。
        :param messages:
        :return:
        """
        # 合法性检测
        if type(messages[0]) is dict:
            m = []  # 将上下文广播到每个batch层
            for _ in range(self.B):
                m.append(messages)
            messages = m
        self.clear_content()
        self.messages = messages

    @staticmethod
    def _stop_prefix_len(buf: str, stop: str = IM_END_TEXT) -> int:
        """
        buf 的末尾里，最长的“正好是 stop 前缀”的长度（最多 len(stop)-1）。

        用于扣留：例如已经生成 '<|im_e' 时先不输出，等看它会不会长成 '<|im_end|>'。
        没有匹配返回 0。

        :param buf: 当前累计、尚未落盘的文本
        :param stop: 停止符
        """
        for k in range(min(len(stop) - 1, len(buf)), 0, -1):
            if stop.startswith(buf[-k:]):
                return k
        return 0

    def __call__(self,
                 text: str or [str] = '你好',
                 print_m: bool = False,
                 kv_cache: bool = True,
                 max_new_tokens: int = 60,
                 top_k: int = 20,
                 top_p: float = 0.9,
                 ) -> "str | list[str]":
        """
        执行聊天生成。

        :param text:用户输入 str or [str]
        :param print_m: 是否流式打印生成内容，默认为 False。
        :param kv_cache:    是否使用 KV Cache，默认为 True。
                             为 True 时每步只输入新 token 的向量；
                            为 False 时拼接完整序列。
        :param max_new_tokens: 单次回复最大输出token
        :return: 模型输出。B=1 返回 str，否则返回 list[str]

        生成中一旦凑出完整的 <|im_end|> 就立即停止，停止符本身不会写进对话历史。
        因为它在 cl100k 里是 6 个普通 token，过程中会先把“可能是它前缀”的尾部
        文本扣住，确认不是停止符再输出。
        """
        # 每轮都会把整段历史重新 encode 后喂进去；若沿用上一轮留下的 KV 缓存，
        # 前缀会被重复写进缓存、位置编码也会从旧长度开始 —— 第二轮起 logits 就错了。
        # 所以每轮清一次：多轮对话正确，代价是重算历史（玩具规模无所谓）。
        if kv_cache:
            self.transformer.clear_kv_cache()
        # 增量解码器也按轮重建：上一轮末尾可能留下半截 UTF-8 字节，
        # 带到下一轮会和新回复拼出乱码。
        self._decoders = [
            codecs.getincrementaldecoder("utf-8")(errors="replace")
            for _ in range(self.B)
        ]

        "====上下文管理===="
        # 只有 system 一条 = 本会话的首次输入；之后不再重复塞系统提示词
        is_first = len(self.messages[0]) == 1
        if type(text) == str:
            self.messages[0].append({"role": "user", "content": text})
            self.messages[0].append({"role": "assistant", "content": ''})
            "====输入处理===="
            msgs = self.messages if is_first else [mm[1:] for mm in self.messages]
            ai_in_texts = self._messages_to_ai_input_text(msgs)  # (B， 1)
            ai_in_texts[0] = ai_in_texts[0][:-IM_END_LEN]  # 去掉自动添加的结束符  (B, 1)  # 后续不用加回来，因为ai应当输出回来
            ai_in_token_id = self._texts_to_token_id(ai_in_texts)  # (B, L)
            ai_in_token_id = np.array([ai_in_token_id[0]])  # 转为B=1的模式  (1, L)
        elif type(text) == list:
            if self.B == len(text):
                for i in range(self.B):
                    self.messages[i].append({"role": "user", "content": text[i]})
                    self.messages[i].append({"role": "assistant", "content": ''})
                msgs = self.messages if is_first else [mm[1:] for mm in self.messages]
                ai_in_texts = self._messages_to_ai_input_text(msgs)  # (B， 1)
                for i in range(self.B):
                    ai_in_texts[i] = ai_in_texts[i][:-IM_END_LEN]  # 去掉自动添加的结束符  (B, 1)  # 后续不用加回来，因为ai应当输出回来
                ai_in_token_id = np.array(self._texts_to_token_id(ai_in_texts))  # (B, L)
            else:
                raise ValueError("B != len(text)")
        else:
            raise ValueError(f"text type is not list or str.{type(text)}")

        out_tokens_num = 0
        input_ids = ai_in_token_id  # （B, L)
        # 重复惩罚要用的“最近 token”记录（按 batch 各存一份）
        recent_ids = [ai_in_token_id[i, -self.repeat_window:].tolist() for i in range(self.B)]
        pendings = [''] * self.B  # 每 batch 一个“扣留缓冲”
        done = [False] * self.B  # 各 batch 是否已经遇到停止符

        def _emit(i: int, text: str):
            """把已经确定不会构成停止符的文本落进 messages（并流式打印）。"""
            if not text:
                return
            self.messages[i][-1]["content"] += text
            if print_m and i == 0:
                print(text, end="", flush=True)

        while not all(done):
            "input_ids 将保证transformer上下文的跟新。 messages作为记录，用户接口和当前聊天气泡外的上下文存储"
            logits = self.transformer.forward(input_ids=input_ids,
                                              kv_cache=kv_cache)  # (B, L, d_model) -> (B, L, vocab_size)

            logits_last = logits[:, -1, :].copy()  # (B, vocab_size) 只取最后一个token
            # 重复惩罚：最近出现过的 token，按方向把 logit 压一下，避免复读
            if self.repetition_penalty and self.repetition_penalty != 1.0:
                for i in range(self.B):
                    idx = np.array(sorted(set(recent_ids[i][-self.repeat_window:])), dtype=np.int64)
                    if idx.size:
                        vals = logits_last[i, idx]
                        logits_last[i, idx] = np.where(vals > 0,
                                                       vals / self.repetition_penalty,
                                                       vals * self.repetition_penalty)
            # 采样 概率分布 -> token_id
            next_ids = sample(logits_last, temperature=self.temperature, top_k=top_k, top_p=top_p)  # (B, 1)
            for i, tid in enumerate(next_ids):
                recent_ids[i].append(int(tid))

            # 记录与输出 token_id -> text   跟新 input_id 与 self.messages
            if kv_cache:
                input_ids = next_ids[:, None]  # (B, 1)
            else:
                input_ids = np.concatenate([input_ids, next_ids[:, None]], axis=1)

            # 转文本：先拼进扣留缓冲，确认这段不可能是停止符（或其前缀）后再落盘
            for i, tid in enumerate(next_ids):
                if done[i]:
                    continue
                # 1) token id -> 原始字节（不做 UTF-8 合法性检查）
                raw_bytes = self.tokenizer.decode_single_token_bytes(int(tid))
                # 2) 喂给该 batch 的增量解码器，拿回“能完整解码的部分”
                next_token = self._decoders[i].decode(raw_bytes)  # 可能是 ''
                pendings[i] += next_token

                # 3) 停止符可能被切成多个 token（cl100k 里就是 6 个），
                #    在它完整出现之前不能急着写进 messages
                stop_at = pendings[i].find(IM_END_TEXT)
                if stop_at != -1:
                    _emit(i, pendings[i][:stop_at])  # 停止符之前的内容照常保留
                    pendings[i] = ''  # 停止符本身丢弃，不进入对话历史
                    done[i] = True
                    continue

                # 4) 尾部若正好是停止符的前缀，先扣住，等下一个 token 再判断
                keep = self._stop_prefix_len(pendings[i])
                if keep:
                    _emit(i, pendings[i][:-keep])
                    pendings[i] = pendings[i][-keep:]
                else:
                    _emit(i, pendings[i])
                    pendings[i] = ''

            out_tokens_num += 1
            if out_tokens_num >= max_new_tokens:
                if print_m:
                    print(f"超出最大输出限制，输出token数：{out_tokens_num}, 输出限制：{max_new_tokens}")
                break

        # 达到上限、或被某条对话截停时，把扣留缓冲里剩下的文本补回去
        for i in range(self.B):
            _emit(i, pendings[i])
            pendings[i] = ''
        if print_m:
            print('')
        if self.B == 1:
            return self.messages[0][-1]['content']
        return [mg[-1]['content'] for mg in self.messages]

    @property
    def optimizer(self):
        """
        训练优化器（惰性创建）。

        - 构造时传 "adam"（默认）：第一次被访问时才分配 m / v，
          纯推理模型不付这份内存；
        - 构造时传 None：返回 None，learn() 退回逐层的 SGD（update_w）；
        - 也可以直接赋一个已构造好的优化器实例：``model.optimizer = my_opt``。
        """
        if self._optimizer is None and isinstance(self._optimizer_spec, str):
            self._optimizer = Adam(self.transformer, lr=self._optimizer_lr)
        return self._optimizer

    @optimizer.setter
    def optimizer(self, value):
        self._optimizer = value
        self._optimizer_spec = value

    def learn(self, micro_batches: list[np.ndarray], lr: float = None) -> float:
        """
        执行单步训练。

        :param micro_batches: [(B, L+1) , ... micro] np数组  该数据的B层数量决定训练时的B层数
        :param lr: 学习率。为 None 时用优化器自己的 lr（Adam 默认 1e-3）；
                   显式传入则覆盖优化器的 lr，并沿用到下次覆盖。
        :return: loss 损失
        """
        # 递归清空所有层
        k = len(micro_batches)
        self.transformer.zero_grad()
        loss_sum = 0
        token_sum = 0
        for micro in micro_batches:  # 名义上是分gpu运行
            n_tokens_in_micro = micro.shape[1]  # 获取token数
            input_ids = micro[:, :-1]  # (B, L)
            target_ids = micro[:, 1:]  # (B, L)
            # 前向传播(记录必要的部分)
            logits = self.transformer.forward(input_ids=input_ids)  # -> (B, L, vocab_size)
            # 计算损失和梯度
            loss, gradient = cross_entropy_loss(logits=logits, targets=target_ids)  # -> float  (B, L, vocab_size)
            gradient /= k
            # 反向传播并积累梯度
            self.transformer.backward(input_ids=input_ids, gradient=gradient)

            loss_sum += loss * n_tokens_in_micro
            token_sum += n_tokens_in_micro
        # clip_grad_norm_(transformer, 1.0)
        opt = self.optimizer
        if opt is None:
            self.transformer.update_w(1e-3 if lr is None else lr)  # 递归更新（兼容：逐层 SGD）
        else:
            opt.step(lr)  # 扁平参数向量上的全局更新，内部会顺带 zero_grad()
        return loss_sum / token_sum

    def test_run(self, text: str) -> str:
        """
        测试用生成：直接对输入文本编码（不做 <|im_start|> 聊天模板格式化），
        用模型自回归续写，返回「输入 + 续写」解码后的完整文本。

        用于在 learn() 之后，用训练文本的前缀验证模型是否真的学会了续写。
        与 __call__ 的区别：__call__ 会把输入包装成聊天格式，本函数直接 encode。

        :param text: 输入文本（直接 encode，不套模板）
        :return: 解码后的完整文本（输入 + 续写）
        """
        ids = self.tokenizer.encode(text)
        input_ids = np.array([ids], dtype=np.int64)  # (1, L)

        self.transformer.clear_kv_cache()
        gen_ids = list(ids)

        for _ in range(40):  # 最多续写 40 个 token
            logits = self.transformer.forward(input_ids=input_ids, kv_cache=False)
            # 取最后一个位置的 logits，贪心取概率最大的下一个 token
            nxt = int(np.argmax(logits[:, -1, :], axis=-1)[0])
            gen_ids.append(nxt)
            input_ids = np.concatenate(
                [input_ids, np.array([[nxt]], dtype=np.int64)], axis=1
            )

        return self.tokenizer.decode(gen_ids)
