# kAir_models 技术设计文档

## 1. 目标

`kAir_models` 只负责 **模型层**：
- 工具路由（tool routing）
- 工具参数抽取（argument extraction）
- 轻量排序 / 置信度 / 拒答
- 训练、评估、导出、部署产物管理

它不负责：
- 聊天主壳
- provider 接入细节
- execution surface UI
- 完整生态能力本身

该目录必须服务于当前 super app 主线：
- chat-first
- AI-first
- 问一句话 -> 系统给出 next step -> 用户一键执行 -> 回流会话
- 可评估、可替换、可学习

---

## 2. 总体结论

### 2.1 模型路线

不做自训基础模型。
做 **自有决策模型**，基于公开开放权重模型进行 LoRA / QLoRA 微调。

首选基座：
1. `Qwen3.5-0.8B`：主力候选
2. `Qwen3-1.7B` 或 `Qwen2.5-1.5B-Instruct`：更强备选
3. `FunctionGemma 270M`：超轻量 function-calling baseline

### 2.2 训练路线

主路线：
- Apple Silicon 本地训练：`MLX-LM`
- 训练形式：LoRA / QLoRA
- 数据：合成数据 + 后续真实回放数据
- 周期：按“分段训练 round”而不是“一次长跑”组织

备路线：
- 若需要更稳的 checkpoint/resume 语义：
  - `Transformers + TRL + PyTorch MPS`
  - 使用 `resume_from_checkpoint`

### 2.3 部署路线

统一采用“三层产物”策略：

1. **Canonical Train Artifact**
   - Hugging Face 格式基础权重
   - LoRA adapter
   - tokenizer / config

2. **Canonical Runtime Artifact**
   - fused safetensors
   - quantized GGUF

3. **Platform Packages**
   - iOS/macOS: GGUF + llama.cpp / 可选 Core ML
   - Windows: GGUF + llama.cpp 或 ONNX Runtime GenAI

结论：
**训练格式和部署格式分离。**
不要把训练过程绑死在单一运行时上。

---

## 3. 为什么这样设计

你的产品文档要求：
- 决策层是 app-wide matching layer
- 推荐链路必须可评估、可替换、可学习
- Phase 1 先打通主路径闭环
- Phase 3 才进入 learned ranking / orchestration

因此 `kAir_models` 的定位不能是“聊天模型项目”，只能是：

> 为 matching / routing / recommendation 提供一个可替换、可导出、可离线验证的模型子系统。

---

## 4. 开源基座与框架选型

### 4.1 基座模型

#### A. Qwen3.5-0.8B

用途：主力工具路由器

优点：
- 参数量合适，适合你本地训练
- 官方模型页明确支持 tool calling
- 后续可以做 GGUF、MLX、Transformers 多路径导出

适用：
- 单轮工具选择
- JSON 工具调用输出
- 中英混合请求

风险：
- 太小，复杂长上下文鲁棒性有限
- 不能承担完整 agent

#### B. Qwen3-1.7B / Qwen2.5-1.5B-Instruct

用途：更强的二期模型

优点：
- 比 0.8B 更稳
- 仍然在本地微调可承受范围内
- 对参数抽取、模糊意图判断更有余量

适用：
- 0.8B 达不到准确率时的升级

风险：
- 推理更重
- 手机上需要更 aggressive quantization

#### C. FunctionGemma 270M

用途：function-calling baseline / fallback

优点：
- 官方就是为 function calling 设计
- 轻量，适合做第一版上手机

风险：
- 太轻，泛化能力上限有限
- 更适合工具调用 syntax 和模式，不一定最强于复杂 intent

### 4.2 训练框架

#### 主路线：MLX-LM

作用：
- Apple Silicon 本地训练和微调
- LoRA / QLoRA
- 量化模型微调

为什么选它：
- 你的设备是 M4 Max
- MLX/MLX-LM 对 Apple Silicon 是一等公民
- 本地迭代成本最低

#### 备路线：Transformers + TRL + PyTorch MPS

作用：
- 更标准的 HF 训练循环
- 更稳的 checkpoint/resume
- 更丰富的训练控制

为什么保留：
- 你要求“18 天分段训练，每天训一部分再暂停”
- MLX 可做，但 resume 语义没有 HF Trainer 那么标准
- HF `resume_from_checkpoint` 更适合严格分段计划

### 4.3 推理运行时

#### 统一主运行时：llama.cpp

原因：
- 跨平台最好
- GGUF 成熟
- 官方提供 macOS / iOS / Windows 产物
- 支持 GBNF grammar，可约束 JSON 输出

#### Windows 备选：ONNX Runtime GenAI

原因：
- 微软官方跨平台 runtime
- Windows 生态整合好
- 支持生成式推理与 tool-calling grammar

#### Apple 专用优化：Core ML（可选）

只作为后续优化层，不作为首个统一 runtime。
原因：
- 对生成式 LLM 链路接入复杂
- 一旦你先绑 Core ML，Windows 路线会碎裂
- 第一阶段先保证统一接口和可运行

---

## 5. kAir_models 目录结构

```text
kAir_models/
  README.md
  pyproject.toml
  Makefile
  .env.example

  configs/
    global/
      paths.yaml
      tools.yaml
      labels.yaml
      platforms.yaml
    models/
      qwen35_08b_router.yaml
      qwen3_17b_router.yaml
      qwen25_15b_router.yaml
      functiongemma_270m_router.yaml
    training/
      lora_dev.yaml
      lora_full.yaml
      qlora_mobile.yaml
      curriculum_stage1.yaml
      curriculum_stage2.yaml
    eval/
      offline_router.yaml
      offline_tool_json.yaml
      replay_gate.yaml

  data/
    raw/
      synthetic/
      replay_exports/
      hand_curated/
    interim/
      cleaned/
      deduped/
      stratified/
    processed/
      train.jsonl
      val.jsonl
      test.jsonl
      hardcases.jsonl
    schemas/
      router_sample.schema.json
      tool_call.schema.json
      replay_case.schema.json

  prompts/
    synthetic/
      base_generation.txt
      hardcase_generation.txt
      tool_specific_generation.txt
    labeling/
      self_check.txt
      schema_repair.txt

  tools/
    definitions/
      core_tools.json
      ios_tools.json
      macos_tools.json
      windows_tools.json
    grammar/
      tool_call.gbnf
      tool_call_minimal.gbnf
      tool_call_strict.gbnf

  src/
    kair_models/
      __init__.py
      constants.py
      registry.py
      logging.py

      datasets/
        build_synthetic.py
        clean_dataset.py
        dedup.py
        split_dataset.py
        merge_replay_labels.py
        hardcase_miner.py

      training/
        train_mlx_lora.py
        train_hf_trl.py
        resume_round.py
        export_artifacts.py
        fuse_adapters.py

      inference/
        router.py
        constrained_decode.py
        confidence.py
        fallback.py
        schema_validator.py

      eval/
        eval_router.py
        eval_json_validity.py
        eval_latency.py
        eval_replay.py
        confusion_report.py
        slice_report.py

      runtimes/
        common/
          model_contract.py
          tool_schema.py
          result_types.py
        llama_cpp/
          gguf_runner.py
          grammar_loader.py
        onnx/
          ort_runner.py
        coreml/
          coreml_runner.py

      exporters/
        to_gguf.py
        to_onnx.py
        to_coreml.py
        bundle_ios.py
        bundle_macos.py
        bundle_windows.py

      serving/
        local_openai_api.py
        router_service.py
        healthcheck.py

  scripts/
    bootstrap.sh
    train_round.sh
    eval_round.sh
    export_mobile.sh
    export_windows.sh
    pack_release.sh

  artifacts/
    adapters/
    fused/
    gguf/
    onnx/
    coreml/
    reports/
    releases/

  tests/
    test_schema.py
    test_router_contract.py
    test_export_paths.py
    test_grammar_output.py
```

---

## 6. 统一模型接口设计

### 6.1 统一输入 Contract

```json
{
  "request_id": "uuid",
  "utterance": "给我放点轻松的歌",
  "context": {
    "recent_behavior": ["opened music", "dismissed route suggestion"],
    "active_surface": "chat",
    "daypart": "evening",
    "location_state": "Toronto",
    "motion_context": "stationary",
    "thread_depth": 2,
    "long_term_tags": ["likes mandopop", "commute by transit"]
  },
  "tool_candidates": [
    "music.search_play",
    "message.compose_send",
    "route.plan_navigate",
    "search.web",
    "answer.direct"
  ]
}
```

### 6.2 统一输出 Contract

```json
{
  "model_version": "router_qwen35_08b_v1",
  "tool": "music.search_play",
  "args": {
    "query": null,
    "mood": "relaxing",
    "genre": null,
    "artist": null,
    "activity": null,
    "play_now": true
  },
  "needs_clarification": false,
  "clarification_question": null,
  "confidence": 0.91,
  "reason_code": "playback_intent"
}
```

### 6.3 统一约束

- 输出必须是 JSON
- 必须通过 schema validation
- 若无法确定，必须返回 clarification，而不是瞎猜
- 不允许返回自然语言长段落

---

## 7. 训练目标

只训 3 件事：

1. **Tool Routing**
   - 选哪个工具
2. **Argument Extraction**
   - 参数结构化
3. **Clarification Decision**
   - 是否追问

不训：
- 聊天人格
- 长篇回答风格
- 通用知识问答
- 多步 agent 自我规划

---

## 8. 数据设计

### 8.1 样本格式

```json
{
  "id": "sample_000001",
  "utterance": "告诉他我晚点到",
  "context": {
    "recent_behavior": ["opened contact Alice", "viewed route to downtown"],
    "active_surface": "chat",
    "daypart": "afternoon",
    "location_state": "Ottawa",
    "motion_context": "transit",
    "thread_depth": 1,
    "long_term_tags": []
  },
  "label": {
    "tool": "message.compose_send",
    "args": {
      "recipient": null,
      "message_body": "我会晚点到",
      "send_now": false
    },
    "needs_clarification": true,
    "clarification_question": "你要发给谁？",
    "confidence": 0.77,
    "reason_code": "missing_recipient"
  }
}
```

### 8.2 数据来源顺序

1. **Synthetic v1**
   - 由大模型生成
   - 用于启动训练
2. **Hand-curated hard cases**
   - 手工补边界错误
3. **Replay exports**
   - 从真实交互和回放生成弱标注/强标注
4. **Production feedback**
   - accept / dismiss / completion 回流

### 8.3 数据集比例

首版建议：
- Synthetic 通用集：10k
- Hard cases：3k
- Tool-specific：每工具 1k
- Replay / human-reviewed：尽快补到 3k+

### 8.4 数据原则

- click 不是成功标签
- accept / completion 才能做强正样本
- dismiss / not aligned 做强负样本
- ambiguity 必须保留，不要全部“洗干净”

---

## 9. 训练计划：18 天分段训练

### 9.1 结论

可以做。
但不要理解成“一个训练进程跑 18 天，每天硬暂停”。
你应该做成 **18 个训练 round**。

每个 round 都是：
1. 读取最新 adapter/checkpoint
2. 在固定数据 shard 或固定步数上训练
3. 输出 adapter + report
4. 停止
5. 第二天从该 round 结果继续

### 9.2 推荐组织方式

- Round 01–03：synthetic easy
- Round 04–06：synthetic mixed
- Round 07–09：hard cases
- Round 10–12：tool-specific balance
- Round 13–15：replay weak labels
- Round 16–18：replay curated + calibration

### 9.3 每日训练单位

不要按“1/18 参数量”这种错误概念组织。
按以下任一单位组织：

- 固定 step 数，例如 500 / 1000 steps
- 固定 epoch 数，例如 1 epoch
- 固定数据 shard，例如一天一份 shard

推荐：
**固定 steps + 固定 eval**

### 9.4 每日执行流程

1. 拉取最新数据快照
2. 运行数据清洗和去重
3. 加载上一轮 adapter
4. 训练固定 steps
5. 跑离线 eval
6. 导出 round report
7. 满足门槛才晋级下一轮

### 9.5 Resume 规则

#### 主方案：MLX-LM round-based resume

- 只恢复 adapter
- 手动控制剩余 steps / 当前 round
- 把 round 当作最小恢复单元

这解决了“中断后状态不完全一致”的工程问题。
你不追求数学上完全连续，你追求工程上稳定推进。

#### 备方案：HF Trainer exact resume

若你需要更严格恢复：
- 使用 `resume_from_checkpoint`
- 保存 optimizer / scheduler / trainer state
- 代价是更慢、更重

---

## 10. 训练配置建议

### 10.1 Qwen3.5-0.8B 主配置

- 训练方式：LoRA 先行，QLoRA 次之
- 精度：4-bit / 8-bit 视稳定性
- LoRA rank：16 起步
- LoRA alpha：32
- target modules：q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- max sequence length：512 或 768
- batch：小 batch + grad accumulation
- learning rate：1e-4 到 2e-4 起试

### 10.2 1.5B / 1.7B 配置

- 仍然 LoRA 优先
- 上限更高，但首版不直接上
- 只有当 0.8B 无法达标时切换

### 10.3 FunctionGemma 配置

- 用于 baseline 或极轻量移动版
- 单独保留 tool token / formatting 模板

---

## 11. 评估体系

### 11.1 模型离线指标

必须看：
- tool selection accuracy
- macro F1
- clarification precision / recall
- argument exact match
- JSON schema validity
- latency

### 11.2 产品对齐指标

必须和产品文档对齐：
- Accepted-path Hit@K
- Completed-path Hit@K
- Same Task Family Alignment
- Not Aligned Rate
- Explicit Negative Feedback slice

### 11.3 晋级门槛

每一轮训练后必须满足：
- JSON validity >= 99%
- tool selection accuracy 持平或提升
- hard-case 集不退步
- replay gate 不恶化 not aligned

---

## 12. 导出策略

### 12.1 Canonical

保留：
- base model ref
- adapter
- config
- tokenizer
- eval report

### 12.2 Fused

输出：
- fused safetensors

用途：
- 后续转 GGUF / ONNX / Core ML

### 12.3 GGUF

输出：
- Q4_K_M
- Q5_K_M
- Q8_0（仅桌面验证）

用途：
- macOS 本地验证
- iOS 接入
- Windows 本地推理

### 12.4 ONNX

用途：
- Windows 原生整合
- ORT GenAI 路线

### 12.5 Core ML

用途：
- iOS/macOS 深度优化
- 第二阶段再做

---

## 13. 跨平台对接接口

### 13.1 不变接口

无论平台，应用层只看一个接口：

```ts
interface ToolRouter {
  route(input: RouterInput): Promise<RouterOutput>
}
```

### 13.2 平台适配层

- iOS: Swift wrapper -> llama.cpp / Core ML runner
- macOS: Swift / Python bridge -> llama.cpp / MLX validation runner
- Windows: C++/C#/Python wrapper -> llama.cpp / ONNX Runtime GenAI

### 13.3 版本命名

统一格式：
- `router_qwen35_08b_v1_round06`
- `router_qwen35_08b_v1_round12_q4km`
- `router_qwen3_17b_v2_replaycal`

---

## 14. iOS / macOS / Windows 部署策略

### 14.1 iOS

第一阶段：
- GGUF + llama.cpp iOS XCFramework
- grammar constrained JSON
- 只承担工具路由和参数抽取

第二阶段：
- 核心热路径评估 Core ML 转换

### 14.2 macOS

- 开发与验证首选 Mac 本地
- 训练：MLX-LM
- 推理验证：llama.cpp GGUF
- 对齐 iOS 行为

### 14.3 Windows

第一阶段：
- GGUF + llama.cpp

第二阶段：
- 若要和 Windows 原生栈深度对接，再补 ONNX Runtime GenAI

---

## 15. 首个里程碑

### 15.1 V0（3 天）

目标：目录和 contract 固化

交付：
- `kAir_models/` 目录建好
- tool schema 定稿
- RouterInput / RouterOutput 定稿
- 数据 schema 定稿
- 训练脚本空壳

### 15.2 V1（7 天）

目标：首版 synthetic 训练跑通

交付：
- 10k synthetic 数据
- FunctionGemma baseline 或 Qwen baseline
- 第一个 adapter
- 第一版 eval report

### 15.3 V2（14 天）

目标：Qwen3.5-0.8B 主力路由器

交付：
- round-based training 跑到 10+ 轮
- hard-case 集加入
- GGUF 导出成功
- macOS 本地推理打通

### 15.4 V3（18 天）

目标：手机准备版

交付：
- Q4 GGUF
- iOS 原型集成
- 统一 ToolRouter 接口
- replay offline gate 初步接通

---

## 16. 你现在就该执行的顺序

1. 建立 `kAir_models/` 目录
2. 先写 `tools.yaml`、`labels.yaml`、`router_sample.schema.json`
3. 再写 `RouterInput` / `RouterOutput`
4. 再写 synthetic dataset generator
5. 再接 MLX-LM LoRA 训练
6. 再做 round-based checkpoint 流程
7. 再导出 GGUF
8. 最后接 iOS/macOS 本地 runner

---

## 17. 当前不做

- 不做从零预训练
- 不做 7B 以上模型
- 不做多模型混合路由
- 不做先上 Core ML 再想 Windows
- 不做多步 agent
- 不做聊天风格微调
- 不做没有 replay gate 的训练

