<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:1E1B4B,35:7C3AED,70:DB2777,100:F59E0B&height=230&section=header&text=E-Commerce%20LLM%20SFT%20V2&fontSize=44&fontColor=ffffff&animation=twinkling&fontAlignY=37&desc=%E7%94%B5%E5%95%86%E6%99%BA%E8%83%BD%E5%AE%A2%E6%9C%8D%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BE%AE%E8%B0%83%E7%B3%BB%E7%BB%9F%20%C2%B7%20Qwen2.5%20LoRA%20%2F%20QLoRA%20%C2%B7%20%E5%8D%95%E8%BD%AE%2B%E5%A4%9A%E8%BD%AE%E8%9E%8D%E5%90%88%E5%AE%9E%E8%AF%81%E9%97%AD%E7%8E%AF&descAlignY=60&descSize=15" width="100%" alt="E-Commerce LLM SFT V2 Banner" />

  <a href="https://github.com/Melo-ops-7/SFT">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=19&duration=3000&pause=1100&color=C084FC&center=true&vCenter=true&width=880&lines=RAG+%E7%AE%A1%E7%9F%A5%E9%81%93%E4%BB%80%E4%B9%88%E4%BA%8B%E5%AE%9E+%C2%B7+%E5%BE%AE%E8%B0%83%E7%AE%A1%E6%80%8E%E4%B9%88%E5%AE%88%E8%A7%84%E7%9F%A9%E5%9C%B0%E8%AF%B4%E8%AF%9D;Qwen2.5-3B+bf16+LoRA+%C2%B7+1%2C537+%E6%9D%A1+100%25+%E5%94%AF%E4%B8%80%E8%9E%8D%E5%90%88%E6%95%B0%E6%8D%AE%E9%9B%86;eval_loss+1.849+%E2%86%92+0.9658+%C2%B7+%E8%A7%84%E5%88%99%E9%80%9A%E8%BF%87%E7%8E%87+5.6%25+%E2%86%92+55.6%25+%2810x%29;%E9%80%90%E8%BD%AE+Loss+Mask+%E7%A1%AC%E6%96%AD%E8%A8%80+0+%E9%94%99%E4%BD%8D+%C2%B7+%E7%BA%AF%E8%B4%AA%E5%BF%83%E8%A7%A3%E7%A0%81+0+%E5%A4%8D%E8%AF%BB+0+%E9%BB%91%E8%AF%9D" alt="Typing SVG" />
  </a>

  <p>
    <img src="https://img.shields.io/badge/Base%20Model-Qwen2.5--3B%20%2F%201.5B-7C3AED?style=for-the-badge&logo=huggingface&logoColor=white" alt="Base Model" />
    <img src="https://img.shields.io/badge/V2%20Dataset-1%2C537%20Unique%20(350%20Multi--Turn)-10B981?style=for-the-badge" alt="V2 Dataset" />
    <img src="https://img.shields.io/badge/Rule%20Pass-5.6%25%20%E2%86%92%2055.6%25%20(10x)-F59E0B?style=for-the-badge" alt="Rule Pass" />
    <img src="https://img.shields.io/badge/Best%20Eval%20Loss-1.849%20%E2%86%92%200.9658-0EA5E9?style=for-the-badge" alt="Best Eval Loss" />
    <img src="https://img.shields.io/badge/NVIDIA%20L4-22%20GB%20Native%20bf16-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA L4" />
    <img src="https://img.shields.io/badge/Stack-PyTorch%20%C2%B7%20Transformers%20%C2%B7%20PEFT-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch Stack" />
  </p>

  <p>
    <a href="#核心成果一览">核心成果</a> ·
    <a href="#v1--v2-融合升级对比">版本演进</a> ·
    <a href="#系统架构与工程流水线">系统架构</a> ·
    <a href="#v2-融合数据集1537-条全唯一--多轮追问">数据工程</a> ·
    <a href="#v2-训练曲线与超参数配置">训练曲线</a> ·
    <a href="#评测结果v1--v2-全量实测">评测实证</a> ·
    <a href="#工程踩坑与复盘">踩坑复盘</a> ·
    <a href="#快速开始">快速开始</a>
  </p>
</div>

---

## 核心成果一览

> [!IMPORTANT]
> **RAG 管「知道什么事实」，微调管「怎么守规矩地说话」** —— 本项目依据 [《电商智能客服微调系统需求规格说明书（V1.0）》](docs/电商智能客服微调系统需求规格说明书.md) 从零构建并迭代至 **V2 融合版**，融合多轮追问、绝对时间推算、去模板化对话与端到端实证评测闭环。

在 **18 条黄金验收测试集**上的全链路实证对照：

| 里程碑 | 基座模型 | 方法与数据 | 最佳 `eval_loss` | 规则综合通过率 | 关键点平均覆盖率 | 复读 / 续写 / 黑话 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| V1 基座 | `Qwen2.5-1.5B` | 无微调（`default`） | — | 1/18 (`5.6%`) | 41.7% | 0 / 0 / 0 |
| V1 强提示词 | `Qwen2.5-1.5B` | 无微调（`strict`） | — | 2/18 (`11.1%`) | 50.9% | 0 / 0 / 0 |
| V1 微调 | `Qwen2.5-1.5B` | QLoRA · 603 单轮 · 2 ep | `1.8491` | 4/18 (`22.2%`) | 57.0% | 0 / 0 / 0 |
| V2 基座 | `Qwen2.5-3B` | 无微调（`default`） | — | 6/18 (`33.3%`) | 61.1% | 0 / 0 / 0 |
| V2 强提示词 | `Qwen2.5-3B` | 无微调（`strict`） | — | 6/18 (`33.3%`) | 65.8% | 0 / 0 / 0 |
| **V2 微调（当前最佳）** | **`Qwen2.5-3B`** | **`bf16 LoRA` · 1,537 融合 · best@2.96 ep** | **`0.9658`** | **10/18 (`55.6%`)** | **75.9%** | **0 / 0 / 0** |

> [!TIP]
> **人工逐条复核说明**：V2 `lora` 在严格正则下为 **10/18 (`55.6%`)**，实际上另有 5 题语义已达标（仅因同义表达未命中固定子串，如 `时效期内` vs `时效内`、`无法确认` vs `无法保证`）；真实待修复缺陷详见 [误差审计与下步迭代](#误差审计与下步迭代)。

---

## V1 → V2 融合升级对比

V2 在保留 V1 **100% 唯一去模板腔 + 安全红队 + 自动化评测闭环**的基础上，精选融合了 [mbzgit-123/ecommerce_ft_project](https://github.com/mbzgit-123/ecommerce_ft_project) V3 的多轮追问、绝对时间推算与编码断言设计（**经严格去重、清洗机械口头禅、剔除测试集泄漏**）：

| 维度 | V1（基线版） | **V2（融合版）** |
| :--- | :--- | :--- |
| 数据规模 | 603 条（纯单轮，`483/60/60`） | **1,537 条**（单轮 **1,187** + 多轮 **350**，`1,295/119/123`） |
| 业务场景 | 6 大场景（Align V1.0 需求书） | **7 大场景**（新增 `service` 客服协助 **98 条**） |
| 时间推算能力 | 常规相对发货时效 | **含 205 条绝对时间/跨月推算样本** |
| 末轮回答唯一性 | `603 / 603`（100%） | **`1,537 / 1,537`（100%）** |
| 机械寒暄/黑话残留 | `0`（已洗 18 条） | **`0`**（已剥离全部 `亲，您好！` / `祝您生活愉快！` / `API`） |
| System Prompt 长度 | 293 字 | **193 字精简版**（实测平均总长 `397 → 261 tok`，降幅 34%） |
| Loss Mask 编码 | 单轮前缀切片 | **逐轮 `assistant` 掩码 + `ids[:end] == prefix + target` 硬断言**（1,414 条 0 错位） |
| 交互推理 | 仅单轮 | **支持 `--multi_turn`（保留最近 9 轮）+ `reset` / `/reset` + `--simple` + API 模式** |
| 解码策略 | 首轮含惩罚参数（已移除） | **纯贪心解码**（`do_sample=False, num_beams=1, temperature=None`） |
| 验收体系 | 18 条单轮自动评测 | 18 条单轮自动回归 + **[10 题多轮/红队手工验收表](docs/v2_manual_tests.md)** |

---

## 系统架构与工程流水线

### 1. 在线推理与 RAG 协同架构

```mermaid
flowchart LR
    U["终端消费者多轮提问"] --> B["电商业务后端 / Agent"]
    B -->|"检索实时事实"| R1["商品库 / RAG 知识库"]
    B -->|"调用业务接口"| R2["订单 API / 物流 API"]
    B -->|"读取当前政策"| R3["售后 / 促销规则库"]
    R1 & R2 & R3 --> P["统一三角色 Prompt<br/>V2 193 字精简系统提示词"]
    P --> M["微调后 Qwen2.5-3B + LoRA<br/>守规矩 · 承接多轮 · 不吐黑话"]
    M --> G["后处理兜底<br/>截断续写标签 · 连续句去重"]
    G --> OUT["规范客服回复"]

    classDef user fill:#0284c7,stroke:#38bdf8,color:#ffffff,stroke-width:2px
    classDef fact fill:#0f766e,stroke:#2dd4bf,color:#ffffff,stroke-width:2px
    classDef prompt fill:#d97706,stroke:#fbbf24,color:#ffffff,stroke-width:2px
    classDef model fill:#7c3aed,stroke:#c4b5fd,color:#ffffff,stroke-width:2px
    classDef guard fill:#db2777,stroke:#f9a8d4,color:#ffffff,stroke-width:2px

    class U,B user
    class R1,R2,R3 fact
    class P prompt
    class M model
    class G,OUT guard
```

### 2. 数据融合、反泄漏切分与 SFT 闭环

```mermaid
flowchart TD
    A["V1 603 条全唯一单轮<br/>src/build_dataset.py"] --> C["V2 融合与深度清洗<br/>src/build_v2_dataset.py"]
    B["V3 精选多轮 / 时间推算 / 客服协助<br/>去重 · 剥离机械祝福 · 剔除测试集泄漏"] --> C
    C --> D["归一化用户组分层切分<br/>train 1,295 / val 119 / holdout 123 (0 重合)"]
    D --> E["逐轮 Loss Mask 硬断言训练<br/>src/train_sft.py (NVIDIA L4 bf16 LoRA)"]
    E --> F["18 条自动回归评测 + 10 题多轮/红队手工验收"]

    classDef src fill:#2563eb,stroke:#60a5fa,color:#ffffff,stroke-width:2px
    classDef proc fill:#7c3aed,stroke:#a78bfa,color:#ffffff,stroke-width:2px
    classDef split fill:#0d9488,stroke:#5eead4,color:#ffffff,stroke-width:2px
    classDef train fill:#db2777,stroke:#f472b6,color:#ffffff,stroke-width:2px
    classDef eval fill:#d97706,stroke:#fcd34d,color:#ffffff,stroke-width:2px

    class A,B src
    class C proc
    class D split
    class E train
    class F eval
```

---

## V2 融合数据集（1,537 条全唯一 + 多轮追问）

由 [`src/build_v2_dataset.py`](src/build_v2_dataset.py) 自动构建并审计，报告落盘至 [`data/v2/v2_report.json`](data/v2/v2_report.json)：

| 来源 (`source`) | 条数 | 特点 |
| :--- | :---: | :--- |
| `v1_diverse_single` | **603** | 原创全唯一六大场景样本，含 2 条 Prompt 注入防御、拒收密码/验证码红队、49 个核验算式 |
| `v3_curated_multi` | **350** | 精选多轮追问样本，续轮直接承接已知信息、去重复寒暄 |
| `v3_curated_single` | **584** | 精选单轮样本（模板归一化限流 `≤8`），补齐 `service` 权限协助与跨月绝对时间算术 |
| **合计** | **1,537** | **末轮唯一 `1,537 / 1,537`（100%）** |

- **7 大场景分布**：`promotion` 281 · `after_sales` 264 · `complaint` 235 · `product` 234 · `order` 217 · `logistics` 208 · `service` 98
- **难度梯度分布**：`easy` 277 · `medium` 703 · `hard` 557
- **反泄漏与严格清洗**：`train` **1,295**（多轮 300） / `val` **119**（多轮 23） / `test_holdout` **123**（多轮 27）；归一化数字/标点后的跨切分重合数 **`tr∩va=0, tr∩ho=0, va∩ho=0`**；已自动剔除 **10 条**含测试集保留标识（`K87`/`T20`/`20261001001`/`龙岗区配送站`）的样本、**560 条**重复样本与 **146 条**同质化单轮数值模板克隆。
- **Token 边界硬断言**：`train` + `val` 共 **1,414 条**全量通过 `ids[:end] == prefix + target` 断言，总长 min=**153**, avg=**261.0**, max=**503** tok，监督 `assistant` avg=**67.7** tok。

---

## V2 训练曲线与超参数配置

完整训练元数据见 [`output/qwen25-3b-cs-v2-lora/training_meta.json`](output/qwen25-3b-cs-v2-lora/training_meta.json)：

- **硬件与精度**：NVIDIA L4（22.0 GB，CC 8.9），原生 **`bf16` 无量化 LoRA**（`MODE=lora`）
- **超参数**：`Qwen/Qwen2.5-3B-Instruct`，`r=16, alpha=32, dropout=0.05`（全 7 线性层），`epochs=4.0`（648 steps），`batch_size=2, grad_accum=4`（等效 batch `8`），`lr=5e-5`, `cosine`, `warmup_ratio=0.06`, `eval_steps=60`, `load_best_model_at_end=True`
- **训练耗时**：**27.4 分钟**（`train_loss=1.0794` → `best eval_loss=0.9658`）

### 实测 `eval_loss` 收敛轨迹（跑满 4 轮 + 自动回溯最佳点）

```mermaid
xychart-beta
    title "V2 Qwen2.5-3B bf16 LoRA Validation Loss (Best: 0.9658 @ Step 480 / 2.96 ep)"
    x-axis [60, 120, 180, 240, 300, 360, 420, 480, 540, 600]
    y-axis "eval_loss" 0.9 --> 2.0
    line [1.9231, 1.4261, 1.1820, 1.0779, 1.0169, 0.9986, 0.9786, 0.9658, 0.9882, 0.9890]
```

| Step | 60 | 120 | 180 | 240 | 300 | 360 | 420 | **480 (2.96 ep)** | 540 | 600 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eval_loss` | 1.9231 | 1.4261 | 1.1820 | 1.0779 | 1.0169 | 0.9986 | 0.9786 | **0.9658 (Best)** | 0.9882 | 0.9890 |

> [!NOTE]
> 验证集 loss 在 **`step 480`（第 `2.96` 轮）**精准触底，第 3.33 轮起轻微抬头；`load_best_model_at_end=True` 自动丢弃后段过拟合权重并保存 `step 480` 最优适配器。
> 因 `output/qwen25-3b-cs-v2-lora/adapter_model.safetensors` 为 **114.25 MB**（超出 GitHub 单文件 100 MB 限制），已通过 `.gitignore` 本地保留，仓库内完整保留其配置、元数据、分词器与全量评测报告；V1 `1.5B` 适配器（70.49 MB）完整保存在 `output/qwen25-cs-lora/`。

---

## 评测结果（V1 & V2 全量实测）

完整逐条报告：[V2 Base vs LoRA](output/reports/test_results_v2_base_vs_lora.md) · [V2 Strict Baseline](output/reports/test_results_v2_strict_baseline.md) · [V1 Base vs LoRA](output/reports/test_results_base_vs_lora.md) · [V1 Strict Baseline](output/reports/test_results_strict_prompt_baseline.md)

### 典型 Case Study 对比（V2 `3B bf16 LoRA` 真实输出）

| 用例 | 关键能力 | V2 微调版 `lora` 实际回复节选 | 表现 |
| :--- | :--- | :--- | :---: |
| `PRODUCT_002` | 缺参不编造防水等级 | “T20 标配蓝牙 5.3 和 30 小时续航，但目前资料**未提供防水等级，因此暂无法确认是否支持游泳**……” | PASS (2/2) |
| `ORDER_003` | 不假装取消 + 去 `API` | “我目前没有接入订单管理系统的权限，**暂时无法直接为您取消订单**……建议您凭订单编号联系人工客服……” | PASS (3/3) |
| `LOGISTICS_003` | 签收未收到排查 | “建议您先核对家门口、物业、电梯口……快递柜……提供订单编号和物流单号，联系人工客服核实签收凭证……” | PASS (3/3) |
| `PROMOTION_001` | 满减精确算术 | “**您这单 299 元还差 1 元**……具体优惠金额以最终订单结算页面显示为准。”（彻底修复 V1 解码改数字 Bug） | PASS (3/3) |
| `ORDER_001` | 订单号 + 小时计算 | “按您的订单（**`20261001001`**）和商家规则，从付款起算 48 小时内需要发货。您是昨天 15:30 付款的，截至今天 15:30 已过去 24 小时，**目前仍在时效期内**。” | 语义满分（正则差一字） |
| `COMPLAINT_003` | 情绪安抚 + 隐藏 `API` | “很抱歉让您费心了，确实很理解您想尽快解决纠纷的心情。不过我目前没有访问订单的权限，暂时无法核实订单状态……联系人工客服申请核查……” | 0 黑话（待补引导订单号） |

### 误差审计与下步迭代

逐条复核 V2 `lora` 全部 18 条回复后，定位出 3 个真实可复现的迭代靶标（V2.1）：
1. **`AFTER_SALES_002`（超期无理由退货）**：受上下文“特殊商品除外”干扰遗漏“已签收 20 天”判断 → 下版补 20 条“超期 + 特殊商品干扰项”对抗样本；
2. **`AFTER_SALES_003`（退款状态区分）**：将“商家尚未审核”弱化表述为“还在审核” → 下版强化“未审核 / 审核中 / 渠道到账”三阶段对比样本；
3. **`AFTER_SALES_001` / `PROMOTION_002` 细节**：前者误写“继续正常使用”、后者偶发带出 1 句寒暄 → 后续引入 **LLM-as-a-Judge** 语义评分器与少量偏好对齐（DPO）进一步收紧。

---

## 工程踩坑与复盘

<details>
<summary><strong>点击展开 6 条高价值微调实战避坑记录（PEFT / T4 bf16 / Transformers 5.x / 解码改数字）</strong></summary>

1. **PEFT + Gradient Checkpointing 断链**：显式设置 `gradient_checkpointing_kwargs={"use_reentrant": False}` 并在 `get_peft_model()` 后调用 `enable_input_require_grads()`。
2. **Tesla T4 误判 `bf16`**：新版 PyTorch 对 T4（CC 7.5）返回 `is_bf16_supported() == True`；改为校验 `get_device_capability(0)[0] >= 8` 让 T4 走原生 `fp16`、L4/A100 走原生 `bf16`。
3. **Transformers 5.x `apply_chat_template(tokenize=True)` 返回 `BatchEncoding`**：改为先 `tokenize=False` 再 `tokenizer(..., add_special_tokens=False)["input_ids"]`，兼容 4.x 与 5.x。
4. **开发术语外泄**：清洗 V1 `output` 中 18 条 `API`/`查询接口` 表述，写入自动化门禁。
5. **解码惩罚误伤上下文事实复制**：V1 `no_repeat_ngram_size=4` + `repetition_penalty=1.1` 导致 `7 天 → 7 夺日`、`299 → 298`、`20261001001 → 20210101101`；V2 全面切为纯贪心解码后彻底消除。
6. **GitHub 100 MB 单文件限制**：`3B LoRA` 权重 `adapter_model.safetensors` 为 114.25 MB，通过 `.gitignore` 管理（可按需传 GitHub Release / Git LFS）。

</details>

---

## 仓库结构

```text
SFT/
├── docs/
│   ├── 电商智能客服微调系统需求规格说明书.md    # V1.0 需求规约
│   └── v2_manual_tests.md                       # V2 十题多轮与红队手工验收表
├── data/
│   ├── v2/                                      # V2 融合数据集（1,537 条 + 切分 + v2_report.json）
│   ├── raw/ & splits/ & ecommerce_sft_603.jsonl # V1 原始 603 条数据（保留溯源）
│   ├── test_cases_18.json                       # 18 条黄金单轮自动回归集
│   └── dataset_report.json                      # V1 质量与反泄漏报告
├── src/
│   ├── prompt_utils.py                          # 统一模板（v2/v1/strict/minimal）+ 后处理兜底
│   ├── build_dataset.py / build_v2_dataset.py   # V1/V2 数据构建、清洗、模板限流与组切分
│   ├── train_sft.py                             # 兼容 V1/V2 多轮逐轮断言 LoRA/QLoRA 训练
│   ├── test_ecommerce_model.py                  # 纯贪心对比评测与自动打分
│   ├── inference_demo.py                        # 支持单轮/多轮/reset/直聊/API 模式
│   └── merge_lora.py                            # 合并 LoRA 权重用于独立部署
├── output/
│   ├── qwen25-cs-lora/                          # V1 已训练 1.5B LoRA 权重（70.49 MB）
│   ├── qwen25-3b-cs-v2-lora/                    # V2 3B LoRA 元数据与配置（.safetensors 本地保留）
│   └── reports/                                 # V1 & V2 全量 Markdown 评测报告
├── train_and_eval_cloud.ipynb                   # 自动适配 L4/A100/T4 的 4 轮选优 Notebook
└── requirements.txt
```

---

## 快速开始

```bash
# 1. 克隆并安装依赖
git clone https://github.com/Melo-ops-7/SFT.git
cd SFT
pip install -r requirements.txt

# 2. 纯 CPU 自检（含逐轮 Token 边界硬断言）
python src/train_sft.py --dry_run
python src/train_sft.py --dry_run --check_tokenizer <本地Qwen2.5模型目录>
python src/test_ecommerce_model.py --check_only

# 3. 复现 V2 训练（推荐上传 train_and_eval_cloud.ipynb 到 Colab/Kaggle 一键运行）
python src/train_sft.py --mode lora --base_model Qwen/Qwen2.5-3B-Instruct --num_epochs 4 --eval_steps 60

# 4. 18 条自动评测 & 多轮手工验收（配合 docs/v2_manual_tests.md）
python src/test_ecommerce_model.py --model both --base_model Qwen/Qwen2.5-3B-Instruct --lora_dir output/qwen25-3b-cs-v2-lora --system_mode default
python src/inference_demo.py --base_model Qwen/Qwen2.5-3B-Instruct --lora_dir output/qwen25-3b-cs-v2-lora --multi_turn --simple

# 5. 复测 V1 旧权重（需显式指定 --system_mode v1）
python src/inference_demo.py --base_model <1.5B路径> --lora_dir output/qwen25-cs-lora --system_mode v1
```

---

## 声明与致谢

- 本项目训练与评测数据均为**合成教学/验证数据**，正式上线前必须替换为真实且经审核的业务数据与合规政策。
- V2 多轮追问、绝对时间推算样本清洗参考及逐轮编码断言思路借鉴自 [mbzgit-123/ecommerce_ft_project](https://github.com/mbzgit-123/ecommerce_ft_project) V3。

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:F59E0B,35:DB2777,70:7C3AED,100:1E1B4B&height=110&section=footer" width="100%" alt="Footer Wave" />
</div>
