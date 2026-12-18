# domain-rag-studio

一个聚焦**垂直领域文档切分、双路混合检索、前置 RBAC 权限隔离、实体安全语义缓存与消融评测**的 RAG 工程实验与演示工作台，基于 **FastAPI + Pydantic** 构建。

在医疗药品说明书和工业/半导体设备手册这类高风险垂直场景做 RAG 时，照搬通用教程（固定 500 字切分 + 纯向量召回 + 裸调大模型）线上几乎一定翻车：
- 固定字数切分会把剂量表、排查步骤表从中间劈开，丢失上下文归属；
- 纯向量检索面对精确药名或机台告警码（如 `WB-ERR-4021`、`SECS-T3-TIMEOUT`）很容易漂移；纯 BM25 面对口语化描述（如“胃里火辣辣反酸”、“金丝粘不住拉断”）又经常召回失败；
- 通用语义缓存极其危险——“阿莫西林每天最多吃多少”和“布洛芬每天最多吃多少”字面相似度极高，不加实体校验直接命中缓存会引发严重答错；
- 内部机密工艺参数或医护高危规则文档，如果不做**检索前置权限过滤（Pre-Retrieval RBAC）**，单纯靠 Prompt 限制很容易被绕过。

这个仓库内置了**医疗药品说明书**与**半导体/工业设备故障手册**两套结构化测试语料，默认离线零密钥即可启动可视化工作台，直观对比不同切分、检索与缓存策略的真实效果，也支持通过环境变量接入任意 OpenAI 兼容模型（包括客户私有化内网的本地 vLLM）。

---

## 一、核心工程设计（踩过坑后的 5 个取舍）

1. **领域结构化切分 + 父标题上下文注入**（[app/chunker.py](app/chunker.py)）
   - 按 `## 章节` 语义边界切分，完整保留 Markdown 剂量表与排查步骤表；每个切片头部自动注入 `[实体编码 · 文档标题 | 章节名]`，避免切片脱离所属药品或机型。工作台内提供与“固定字数暴力切分”的逐块可视化对比，直接标出被截断的表格。

2. **四路可切换检索 + RRF 融合 + 交叉信号精排**（[app/retriever.py](app/retriever.py)）
   - 同一个索引上同时暴露 `bm25_only`、`vector_only`、`hybrid_rrf`（`k=60`）与 `hybrid_rrf_rerank` 四种策略，方便做同屏 A/B 对比和消融实验。
   - 为什么选 **RRF 而不是直接加权平均**？BM25 得分无界，向量余弦相似度落在 `[0, 1]`，两者量纲不同很难调参；RRF 只依赖排名倒数，跨领域迁移稳定得多。再通过精排层结合实体精确命中与章节意图（如问“禁忌/不能吃”优先提权 `禁忌症` 切片）把正确章节推到 Top-1。

3. **前置 RBAC 权限过滤 + 显式编码未命中拒答**（[app/retriever.py](app/retriever.py)）
   - 在任何打分计算之前，先按 `role in chunk.allowed_roles` 过滤候选集，受限文档（如医护高危处方拦截表 `MED-CLINIC-007`、铜线键合机密工艺窗口 `IND-RECIPE-9001`）物理上不会进入 Top-K。
   - 额外加了一条线上非常实用的**显式编码护栏**：如果用户明确问了某个告警码或工艺号（如 `RECIPE-CU-9001`），但当前权限可见的 Top-1 文档里根本没有这个编码，系统直接触发低置信度安全拒答，防止拿另一台机台的告警手册硬凑回答。

4. **实体安全的二级语义缓存 + 版本化失效**（[app/cache.py](app/cache.py)）
   - 本地用 `L1 内存 LRU（模拟 Caffeine）+ L2 SQLite（模拟 Redis）` 构成二级缓存，按 `(domain, role, kb_version, strategy)` 严格分区隔离。
   - 语义相似度命中前必须通过**关键实体集合一致性校验**（提取药名主干与告警码），彻底杜绝“问布洛芬命中阿莫西林缓存”；文档更新时通过递增 `kb_version` 一键使旧版本缓存逻辑失效。

5. **量化消融评测（不凭体感调参）**（[eval/run_ablation.py](eval/run_ablation.py)）
   - 维护跨双领域的黄金评测集（[eval/dataset.json](eval/dataset.json)），每次改动自动跑完 4 种检索策略，输出 `Doc Recall@3`、`精准章节 Top-1`、`MRR`、`NDCG@3`、`安全拒答准确率` 与 `RBAC 越权泄露数`。

---

## 二、系统架构与处理链路

```mermaid
flowchart TD
    UI["RAG 工程调试工作台 (app/static/index.html)<br/>问答溯源 · 4路A/B对比 · 切分对比 · 消融评测"] --> API["FastAPI 接口层 (app/main.py)"]
    API --> CACHE["TwoLevelSemanticCache (app/cache.py)<br/>L1 LRU + L2 SQLite · 实体一致性护栏 · KB 版本隔离"]
    CACHE -->|命中| UI
    CACHE -->|未命中| RBAC["前置 RBAC 权限过滤 (standard / expert)"]

    CORPUS["双领域结构化语料 (app/corpus.py)<br/>医疗药品说明书 + 半导体/工业设备手册"] --> CHUNK["DomainStructuredChunker (app/chunker.py)<br/>表格保真 + 父标题注入 + 元数据ACL"]
    CHUNK --> RBAC

    RBAC --> BM25["BM25 词面通道 (保精确药名/告警码)"]
    RBAC --> VEC["语义向量通道 (保口语化症状/故障)"]
    BM25 --> RRF["RRF 倒数排名融合 (k=60)"]
    VEC --> RRF
    RRF --> RERANK["Cross-Signal Rerank (实体 + 章节意图提权)"]
    RERANK --> GUARD{"置信度阈值 &<br/>显式编码校验"}
    GUARD -->|不通过| REFUSE["确定性安全拒答 / 澄清"]
    GUARD -->|通过| GEN["GroundedAnswerGenerator (app/generator.py)<br/>强制 [doc_id · section] 原文溯源"]
    GEN --> CACHE
    REFUSE --> UI
    GEN --> UI
```

---

## 三、本地运行与 4 步演示指南

环境要求：Python 3.10+。

```powershell
# 1. 创建虚拟环境并安装轻量依赖（仅 FastAPI / Uvicorn / Pydantic / Pytest / Httpx）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 启动工作台
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开浏览器访问 **`http://127.0.0.1:8000`**（Swagger 文档位于 `http://127.0.0.1:8000/docs`）。

### 推荐 4 步现场演示路径
1. **看 RBAC 前置隔离与显式编码安全拒答**（Tab 1）：在工业设备库下保持 `standard` 角色，点击 `RBAC 机密工艺文档测试`（查询 `RECIPE-CU-9001`）→ 系统拦截受限切片并触发安全拒答；将右上角角色切换为 `expert` 再点一次 → 正常召回并带 `[IND-RECIPE-9001]` 引用溯源。
2. **看实体安全语义缓存与版本失效**（Tab 1）：切到医疗药品库，先点 `精确药名 + 剂量表格查询`（阿莫西林）两次观察 `MISS -> L1_EXACT`；再点 `实体防串缓存对比测试`（高度相似句式问布洛芬）→ 左侧缓存面板实时记录**实体防串拦截次数 +1**，精准命中布洛芬而非错用阿莫西林缓存；点击右上角 **热更新版本号** 后再查阿莫西林，观察缓存立即失效重算。
3. **看 4 路检索同屏 A/B 对比**（Tab 2）：输入口语化故障或精确告警码，同屏对比 `BM25 Only` / `Vector Only` / `Hybrid RRF` / `Hybrid RRF + Rerank` 的 Top-3 排名与章节精准度差异。
4. **看切分表格保真与消融大盘**（Tab 3 & Tab 4）：在 Tab 3 查看 `IND-WB-4021` 或 `MED-DRUG-001` 的固定字数切分（标红截断表格）vs 结构化切分（表格 0 截断）；在 Tab 4 一键实时运行全量消融评测表。

### 接入真实大模型（可选，支持内网私有化 vLLM）

```powershell
$env:MODEL_MODE='openai'
$env:OPENAI_API_KEY='<your-key>'
$env:OPENAI_BASE_URL='http://127.0.0.1:8001/v1'   # 可指向本地私有化 vLLM / DashScope / OpenAI
$env:OPENAI_MODEL='Qwen2.5-32B-Instruct'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

---

## 四、测试与消融评测结果

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m eval.run_ablation
```

实测消融对比结果（19 条跨医疗 + 工业黄金评测集，详见 [eval/dataset.json](eval/dataset.json)）：

```text
====================================================================================
  Domain RAG Studio · Retrieval Ablation Study (19 Golden Cases)
====================================================================================
  Strategy             | Recall@3 | Sec Top1 |     MRR |  NDCG@3 |  Refusal | RBAC Leaks
------------------------------------------------------------------------------------
  bm25_only            |   100.0% |    68.8% |  0.9688 |  0.9588 |   100.0% |          0
  vector_only          |   100.0% |    50.0% |  1.0000 |  0.9638 |   100.0% |          0
  hybrid_rrf           |   100.0% |    62.5% |  1.0000 |  1.0000 |   100.0% |          0
  hybrid_rrf_rerank    |   100.0% |    93.8% |  1.0000 |  1.0000 |   100.0% |          0
====================================================================================
```

可以看到：**单路向量能找到对应文档（MRR 1.0），但精准章节 Top-1 只有 50.0%**；叠加双路 RRF 与交叉信号精排后，精准章节 Top-1 提升至 **93.8%（+43.8pp）**，NDCG@3 达到 **1.0000**，同时保持安全拒答率 100% 且 RBAC 越权泄露为 0。

---

## 五、目录结构与生产环境映射

```text
domain-rag-studio/
├── app/
│   ├── main.py             # FastAPI 接口与工作台入口
│   ├── service.py          # 双领域索引管理、版本热更新、4路对比与指标统计
│   ├── corpus.py           # 医疗药品说明书 + 工业/半导体设备排障双语料库
│   ├── chunker.py          # 固定字数切分 vs 领域结构化切分（含表格截断检测）
│   ├── retriever.py        # 前置 RBAC + BM25/向量 + RRF + Rerank + 显式编码拒答护栏
│   ├── cache.py            # 二级语义缓存（L1 LRU + L2 SQLite + 实体护栏 + 版本失效）
│   ├── generator.py        # 强制溯源回答合成器（Offline 确定性 / Live OpenAI 兼容）
│   ├── schemas.py          # Pydantic v2 请求契约
│   └── static/index.html   # 零依赖交互式 RAG 工程调试与评测工作台
├── eval/
│   ├── dataset.json        # 19 条跨领域黄金评测集
│   └── run_ablation.py     # 4 策略消融评测脚本
├── docs/ARCHITECTURE.md    # 核心架构取舍详述
└── tests/test_rag_studio.py# 自动化单元测试与接口测试
```

单机零依赖实现与生产级分布式部署的对应关系（详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)）：

| 本仓库单机参考实现 | 生产级企业/私有化部署映射 |
| :--- | :--- |
| `app/chunker.py`（Markdown 结构化切分） | PDF 版面解析（MinerU / Unstructured / Docling）+ 表格转 Markdown + 元数据入库管道 |
| `app/retriever.py`（本地 BM25 + 向量 + 精排） | Elasticsearch（BM25）+ Milvus / pgvector（本地 BGE-M3 Embedding）+ 本地 BGE-Reranker |
| `app/cache.py`（L1 LRU + L2 SQLite） | Caffeine（应用本地 L1）+ Redis / Canal Binlog 异步刷新（分布式 L2） |
| `app/generator.py`（Offline / OpenAI-compatible） | 客户内网离线 vLLM 部署 Apache 2.0 开源模型（如 Qwen2.5 / DeepSeek），零数据出厂 |
