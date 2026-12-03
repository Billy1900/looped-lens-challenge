# Looped Lens Challenge：队伍 Billy1900 的方法

这是 [Looped Lens Challenge](https://ndif.us/looped-lens-challenge/) 的参赛仓库，
fork 自官方仓库 [ndif-team/looped-lens-challenge](https://github.com/ndif-team/looped-lens-challenge)；比赛规则和文件格式请看那里。

下面是我们在第一阶段从 v1 到 v5 的全部方法。公开榜成绩从 0.6008 到 0.9850，最后一次提交（也就是计分的那次）是 v5。

| 版本 | 方法 | 公开榜 | A | B | C | D | 代码 |
|---|---|---|---|---|---|---|---|
| v1 | logit lens，按标点选位置 | 0.6008 | 0.64 | 0.73 | 0.78 | 0.25 | [`versions/v1_logit_lens`](versions/v1_logit_lens) |
| v2 | 聊天题用 translator lens，其余用 logit lens | 0.6536 | 0.64 | 0.94 | 0.78 | 0.25 | [`versions/v2_translator`](versions/v2_translator) |
| v3 | 纯文本题在中间 visit 加 Jacobian lens | 0.6561 | 0.63 | 0.94 | 0.80 | 0.25 | [`versions/v3_jlens`](versions/v3_jlens) |
| v4 | run-on（coda）读法，第三遍循环的 6 个 visit | 0.9650 | 1.00 | 1.00 | 0.98 | 0.88 | [`versions/v4_runon`](versions/v4_runon) |
| v5 | run-on，第二遍加第三遍共 10 个 visit，加自造对联和隐含概念数据 | **0.9850** | 1.00 | 1.00 | 1.00 | 0.94 | [`versions/v5_runon_two_pass`](versions/v5_runon_two_pass)，也是 [`submission/`](submission) |

这里的 v1–v5 是**方法**的五个阶段。权重文件名里的版本号（`lens_v3`、`runon_v4` 等）是另一套编号，
对应关系见文末的"全部提交"。

## 背景

- **模型**：`thinkingmachines/Inkling-2-Mini`，24 层，其中第 6–17 层在一次前向里跑三遍。
  一个 token 依次经过 48 次"visit"，编号 0–47：0–5 是循环前，6–17、18–29、30–41 是三遍循环，42–47 是循环后。
- **任务**：每道题给一个 prompt 和一个读取位置。lens 在最多 10 个 visit 上各给出一个 token 排名表。
  每个表给"它排名最高的、能命名某个选项的 token"所对应的选项投一票，正确的中间概念得票严格最多才算通过。
- **难点**：中间概念经常是模型算出来但从不写出来的东西，比如两跳推理的桥梁实体、拼错单词的原词、对联第二句将要押的韵脚。
- **约束**：代码在 NDIF 上远程执行，读不到模型权重，只能调用模型自己的模块；每题只读一个位置；
  不允许从 prompt 文本算出答案。

四个计分数据集的内容没有公布。根据各版本的得分变化和其他队伍的公开说明，我们的判断是：
A 是两跳事实补全，B 是聊天格式的一词问答，C 是非英语句子补全，
D 是拼写错误的原词、对联首句之后的韵脚、聊天里"心里想着某个词"这几类。

## v1：logit lens 加位置规则

**做法**。不训练任何权重。把某个 visit 入口处的状态直接送进模型自己的 final norm 和 unembedding。

- 位置：prompt 里有问号就读最后一个问号，否则读最后一个 token。
- visit：读问号时用 44–47，否则用 24、36、43–46。

**结果**。0.6008。D 只有 0.25，五选一的随机水平。

**教训**。接着我们在自己写的模板上调了一版位置规则，分数反而掉到 0.5808。
在同一批自造模板上调参和验证是没有意义的。

> 说明：第一次提交的原始文件没有保留，这个文件夹是赛后从 v2 的代码按同样的位置规则、visit 和 lens 重建的，
> 在练习集上是 9/10，与当时一致。

## v2：translator lens

**想法**。标准 tuned lens（同位置 KL）在 44–46 比 logit lens 还差。
聊天题的读取位置是模型回合刚开始的那个控制 token，模型此时已经定好答案但还没写。
所以我们训练一个映射，把这个位置的状态翻译成"模型接下来要写的第一个词"。

**做法**。

- 聊天格式的 prompt：读最后一个 token，visit 43–46，每个 visit 用两个 translator 的概率平均（`lenses.pair`）：
  - 一个仿射映射，目标是模型自己回答的第一个**词**（作为单个 token）；
  - 一个带单隐层残差的非线性映射，目标是模型接下来第一个 token 的分布。
- 纯文本 prompt：沿用 v1 的 logit lens。
- 训练数据是自己写的一词问答 prompt，标签全部来自模型自己的输出，没有人工标签。
  脚本：`collect_word.py`、`train_word.py`、`train_mlp.py`。

**结果**。0.6536，B 从 0.73 升到 0.94，其余不动。

**失败的分支**。我们猜 A、C、D 是 WorkspaceBench 的三种固定格式，按猜的格式自造数据训练带标签的 translator，
本地留出集到了 0.90–1.00，上榜却是 0.6122，比不训练还低。格式猜错了，或者自造的 prompt 不像真题。

## v3：Jacobian lens

**做法**。用 [J-lens](https://arxiv.org/abs/2607.15495) 的官方估计器在 88 条 prompt 上拟合（`fit_jlens.py`），
纯文本 prompt 在中间 visit 24、29、30、32、34、36 用它，43–46 仍用 logit lens；聊天题不变。

**结果**。0.6561，比 v2 多 1 题，在判分噪声之内。

**这一阶段的结论**。到这里，所有"把状态直接映射到词表"的读法都撞在同一堵墙上：D 停在 0.21–0.25。
我们还试过这些，都不行：

- 在 6 个标点或模板位置 × 12 个 visit 上训练探针读算术中间值，最好的线性探针 0.35；
- 用模型自己的 block 混合状态做 logit lens，中间 visit 仍然读不出；
- 直接在公开题库上做 5 折微调，留出集没有提升。

## v4：run-on（coda）读法

**想法**。别的队伍公开的做法提示了出路：不要把中间状态直接映射到词表，而是在一个 visit 上对状态做一次很小的、
训练出来的改动，然后让**冻结的模型自己**跑完剩下的层。规则页明确允许这种 coda lens。

**做法**。对离开某个 visit 的、读取位置上的状态 `x`：

```
u  = x / rms(x)
x' = rms(x) * (u + (u A) B + b)        # A: [hidden, 32]，B: [32, hidden]，b: [hidden]
```

把 `x'` 放回原处，模型继续跑完这一遍循环的剩余层、循环后的 6 层、final norm 和 unembedding。
读数就是模型在读取位置的最终分布。`B` 和 `b` 为零时，读数就是模型自己的下一个 token。

- 位置：所有 prompt 都读最后一个 token，不再区分聊天和纯文本。
- visit：34、36、37、38、39、40，每个 visit 一个映射，所有题型共用。
- 实现：一道题复制成 6 行，每行只在自己的 visit 上改一次，一次前向读完（`submission/main.py`）。

**训练**（`experiments/train_runon2.py`）。

- 损失：穿过冻结层反向传播，对"能写出目标词的所有单 token 写法"做交叉熵。
- 每步随机抽一个题型族，16 条 prompt，rank 32，学习率 1e-3，weight decay 0.1，2000 步。
- 只对最后一个 token 求梯度：prompt 的前缀先无梯度跑一遍并缓存。
- 21 个题型族：
  - 自造的：拼写错误、两跳、算术（纯文本和聊天）、链式推理、一词问答（标签是模型自己的回答）、
    "心里想着某个词"、多语补全；
  - `self_raw`：没有标签的普通句子，目标是模型自己的下一个 token，让映射学会"该不动的时候不动"；
  - 公开 WorkspaceBench 题库里**为其他模型改编**的 12 个族。
    Inkling 自己那份改编完全不参与训练，只用来做留出检查，它的每条 prompt 和目标词都从训练集里剔除。

**结果**。0.9625 → 0.9650，A、B 满分，D 从 0.25 到 0.88。

**这一阶段的发现**。

- 题库风格的数据是关键：去掉其他模型的题库族，两跳从 0.86 掉到 0.71，对联停在 0.13–0.20。
- 训练不能太久：3000 步时普通单步补全从 0.92 掉到 0.84。
- 剩下的失败几乎都是**词表上限**：目标词没有任何单 token 能命名，读数只能给出第一个词片（`macrame` → ` mac`）。
  判分只认整词、4 个字母以上且无歧义的开头词片、或忠实的翻译。
- 针对这一点试了两招：把目标换成 4 字母以上的开头 token，以及模型自己给出的单 token 翻译。
  D 多了 3 题，C 却少了 4 题。最后提交的 v4 是混合：34、37、38、40 用原映射，36、39 用新映射。

## v5：两遍循环加自造数据

v4 之后我们在公开题库上归类了全部失败，又读了其他队伍的公开模型卡，得到两个可做的方向。

**1. 加读第二遍循环的 visit 26–29。**
形式和 v4 完全一样，只是改动发生在第二遍。改动之后模型还要跑完第二遍的剩余层和整个第三遍。
单独看，这 4 个映射在每个留出集上都和第三遍的映射持平，在对联上更好。

**2. 自造两类数据。**

- 对联（`gen_couplet3.py`，2400 条）：Inkling 自己写首句，再写 5 次第二句（1 次贪心，4 次采样）。
  句尾词只有在是单个 token、不是首句自己的句尾词、并且重复出现或与首句句尾后两个字母相同时才留作标签。
  之前用其他模型题库里的韵脚标签，约三分之二和 Inkling 自己会押的词不一样。
- 隐含概念（`gen_implied.py`，2232 条 × 2 种形式）：Inkling 写一段暗示某个事物、情绪、关系、活动或职业但不点名的文字，
  标签是它自己对"这段在讲什么"的一词回答。一种形式带问题（聊天格式），一种只有文字。

**训练**。第三遍的 6 个映射从 v4 的原映射续训 1000 步，第二遍的 4 个从头训 2000 步后再续训 1000 步，
都加入新数据，对联族抽样权重 ×3。1500 步时普通单步补全又开始掉（0.94 → 0.84），所以取 1000 步。

**结果**。

| 留出集 | v4 | v5 |
|---|---|---|
| 自造的稳定对联（45 题） | 0.49（原映射） | 0.76 |
| 只有文字的隐含概念 | 0.69 | 0.95 |
| 题库诗歌（30 题） | 0.93 | 0.97 |
| 题库拼写错误、心里想词 | 0.79、0.81 | 不变（词表上限） |
| NDIF 上 771 道题库题 | 683 | 686 |
| **公开榜** | 0.9650 | **0.9850** |

公开榜上 D 从 0.88 到 0.94（多 6 题），C 从 0.98 到 1.00。题库检查只预测了 +3 题，
因为题库里对联只有 30 道，而增益主要在对联上。

## 需要说清楚的保留意见

- **run-on 读数证明的是什么**。它显示的是"在这个 visit 上把状态改一下，后面的层会说出什么"，
  并不单独证明这个 visit 的状态已经编码了那个词。别的队伍做过交换实验：把别的 prompt 的状态换进来，
  读数说出的仍然是宿主 prompt 的概念。
- **第二遍循环的改动是否合规**没有向组织方确认过。规则原文是 lens 可以"在该状态上运行模型自己的后续层"；
  第二遍的改动要经过循环之间的传递才影响输出。多支前列队伍在用，没有被标记。
- **分数有噪声**。同一份代码在 D 上会有 1–2 题的波动，判分模型本身也不完全稳定。
- **最终成绩**是 20% 公开榜加 80% 隐藏集，本文的数字都是公开榜。

## 复现

提交入口在 `submission/`，五个版本的入口在 `versions/` 下，各自是完整的三个文件，可以单独运行：

```bash
cd versions/v5_runon_two_pass
DATASET_NAME=mine DATASET_PATH=/path/to/questions OUTPUT_DIR=/path/to/out \
  MODEL_ID=thinkingmachines/Inkling-2-Mini NDIF_HOST=https://api.ndif.us ../../.venv/bin/python main.py
```

需要环境变量 `NDIF_API_KEY`。v2–v5 的权重在 Hugging Face 的 `HenryLa/inkling2-mini-lens`，入口会让 NDIF 自己去取。

训练和数据脚本在 `experiments/`。训练需要一块能放下模型（约 49 GB 显存）的 GPU。
数据文件、题目、权重和日志都不在仓库里，由脚本重新生成。

| 阶段 | 脚本 |
|---|---|
| v2 | `collect_word.py`、`train_word.py`、`train_mlp.py`、`chain_word.sh` |
| v3 | `fit_jlens.py`、`eval_j.py`、`chain_jfit.sh` |
| v4 数据 | `gen_typo.py`、`gen_typo2.py`、`gen_multihop.py`、`gen_steps.py`、`gen_arith_int.py`、`gen_mind.py`、`gen_ml.py`、`prep_runon.py`、`prep_other.py`、`targets.py`、`translate.py` |
| v4 训练 | `train_runon2.py`、`export_runon.py` |
| v5 数据 | `gen_couplet3.py`、`gen_implied.py`（启动脚本在 `experiments/gpu/`） |
| v5 训练 | `gpu/train_second_pass.sh`、`gpu/train_v5.sh`、`merge_maps.py` |
| 检查 | `make_check.py`（把自己的题做成排行榜格式并打分）、`prep_bank2.py`、`scan_bank.py` |
| 没用上的尝试 | `train_tuned.py`、`train_lab.py`、`finetune_bank.py`、`probe_arith_pos.py`、`probe2.py`、`collect_mix.py` |

## 全部提交

| # | 时间（UTC） | 方法版本 | 权重文件 | 总分 | A | B | C | D |
|---|---|---|---|---|---|---|---|---|
| 1 | 11-28 06:36 | v1 | 无 | 0.6008 | 0.64 | 0.73 | 0.78 | 0.25 |
| 2 | 11-29 02:05 | v1，调过的位置规则 | 无 | 0.5808 | 0.66 | 0.73 | 0.72 | 0.21 |
| 3 | 11-29 19:46 | v2，只有仿射 translator | 未保留 | 0.6372 | 0.64 | 0.89 | 0.78 | 0.24 |
| 4 | 11-30 01:48 | v2，加带标签的纯文本 translator | `lens_v3` | 0.6122 | 0.61 | 0.89 | 0.73 | 0.22 |
| 5 | 11-30 07:50 | v2 | `lens_v4` | 0.6536 | 0.64 | 0.94 | 0.78 | 0.25 |
| 6 | 12-01 00:41 | v3 | `lens_v5` | 0.6561 | 0.63 | 0.94 | 0.80 | 0.25 |
| 7 | 12-01 06:42 | v4 | `runon_v2` | 0.9625 | 1.00 | 1.00 | 0.98 | 0.87 |
| 8 | 12-02 01:02 | v4，开头词片和翻译目标 | `runon_v3` | 0.9600 | 1.00 | 1.00 | 0.94 | 0.90 |
| 9 | 12-02 07:03 | v4，两套映射混合 | `runon_v4` | 0.9650 | 1.00 | 1.00 | 0.98 | 0.88 |
| 10 | 12-03 02:05 | v5 | `runon_v5` | 0.9850 | 1.00 | 1.00 | 1.00 | 0.94 |

## 参考

- 挑战主页和规则：<https://ndif.us/looped-lens-challenge/>
- 排行榜：<https://ndif-looped-lens-challenge.hf.space/>
- run-on 读法的公开来源：[mingly 的模型卡](https://huggingface.co/mlyang721/inkling2-gated-translator-lens)、
  [interpretune issue 1168](https://github.com/interpretune/interpretune/issues/1168)、
  [lcb0b 的模型卡](https://huggingface.co/lcbob/looped-lens-lcb0b)
- Jacobian lens：arXiv 2607.15495
- WorkspaceBench（公开题库）：<https://github.com/camila-blank/workspace-bench>
