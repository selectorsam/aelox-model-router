# Aelox Model Router（模型路由器）

> 分类、路由、融合、优化 —— 一个能学习哪个模型最适合哪个查询的多模型代理。

由 [Aelox Holdings LLC](https://github.com/AeloxCom) 构建。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 为什么需要它？

在生产环境中运行 LLM，意味着要在**成本**和**质量**之间做出选择。只选一个模型，你要么为每个 "2+2等于几" 的问题烧钱用 Claude，要么在复杂问题上忍受差强人意的效果。

Aelox Model Router 通过一个**基于 bandit 算法优化的路由管道**来解决这个问题：它会识别查询意图，通过回退链分发请求，运行并行融合，并随着时间的推移从结果中学习。

## 快速开始

```bash
pip install -r requirements.txt

# 至少设置一个 API 密钥
export DEEPSEEK_API_KEY="sk-..."
# 或者
export OPENROUTER_API_KEY="sk-or-..."

python server.py
```

搞定。服务器运行在 `http://127.0.0.1:19002`。

## 工作原理

```
                   ┌─────────────┐
                   │  /chat POST  │
                   └──────┬──────┘
                          ▼
                ┌─────────────────┐
                │  IntentClassifier│  混合：关键词预过滤
                │  (15分类)        │     + 1-NN 嵌入匹配
                └────────┬────────┘
                         ▼
                ┌─────────────────┐
                │  Decomposer     │  将复杂查询拆解为子问题
                │  (可选)          │
                └────────┬────────┘
                         ▼
                ┌─────────────────┐
                │   ModelBandit   │  Thompson 采样
                │  + 路由链        │     带成本奖励
                └────────┬────────┘
                         ▼
            ┌────────────┼────────────┐
            ▼            ▼            ▼
        ┌────────┐  ┌────────┐  ┌────────┐
        │ 模型A  │  │ 模型B  │  │ 模型C  │  融合模式：
        │ (免费) │  │ (便宜) │  │ (最好) │     fallback / race / critical
        └───┬────┘  └───┬────┘  └───┬────┘
            └────────────┼───────────┘
                         ▼
               ┌──────────────────┐
               │ QualityDiscriminator│  相关性重排序
               + ConsensusReRanker   │     + 模型间共识
               └─────────┬──────────┘
                         ▼
               ┌──────────────────┐
               │   /chat 响应     │
               └──────────────────┘
```

## API 端点

| 端点 | 方法 | 用途 |
|----------|--------|---------|
| `/chat` | POST | 路由消息 —— 完整管道 |
| `/classify` | POST | 仅分类（不调用模型） |
| `/models` | GET | 列出可用模型及成本 |
| `/reload` | POST | 热重载 `routes.json` |
| `/feedback` | POST | 提交 👍/👎 反馈来训练 bandit |
| `/bandit` | GET | 查看每个分类的学习权重 |
| `/analytics` | GET | 各分类和模型的请求统计 |
| `/analytics/leaderboard` | GET | 哪个模型表现最好 |
| `/feedback/summary` | GET | 聚合反馈统计 |
| `/config` | GET | 当前完整配置 |

## 路由配置

编辑 `routes.json` 来为每个分类定义模型链：

```json
{
  "routes": {
    "code": {
      "chain": ["deepseek-flash", "deepseek-pro", "qwen-coder:free"],
      "fusion": "race",
      "cost_bonus": 0.3
    },
    "creative": {
      "chain": ["deepseek-flash", "glm-5.2", "claude-sonnet"],
      "fusion": "race",
      "cost_bonus": 0.4
    }
  }
}
```

编辑后执行：`curl -X POST http://127.0.0.1:19002/reload`

### 融合模式

- **`fallback`（回退）** — 先试 A，失败则试 B，再试 C。安全默认。
- **`race`（竞速）** — 并行启动前2个模型，返回最快响应。适合速度优先。
- **`critical`（关键）** — 并行启动前2个，鉴别器选择最佳。适合质量优先。
- **`decomposed`（分解）** — 拆分多部分查询，独立路由每个子问题。

### 成本奖励

Bandit 每条路由有一个 `cost_bonus`（0.0–1.0）。数值越高，便宜模型越容易被选中。设为 `0.0` 可优先保证质量，设为 `0.5` 则优先节省成本。

## 自动发现（Scout）

内置的 `scout.py` 会抓取 OpenRouter 的模型目录并自动添加：
- **免费模型**（$0/M tokens） — 添加到 `free-test` 竞速链
- **便宜模型**（< $0.50/M） — 添加到 `cheap-test` 链
- **新模型** — 在 scout 输出中标记，供手动审查

Bandit 通过 epsilon-greedy（15% 探索率）探索新模型，并提升表现好的模型。

```bash
python scout.py
# 建议定时任务：0 6 * * * (cd /path/to/model-router && python scout.py)
```

## 架构

```
model-router/
├── server.py          # FastAPI 服务器，13+ 个端点
├── router.py          # 核心路由：分类 → 分解 → bandit → 融合 → 鉴别器
├── classifier.py      # 混合关键词 + 1-NN 嵌入分类器（15个意图）
├── config.py          # JSON 配置加载器，支持热重载
├── routes.json        # 路由定义、模型成本、融合模式
├── providers/         # 提供商封装（DeepSeek, OpenRouter, Anthropic）
├── cache.py           # LRU + TTL 响应缓存
├── bandit.py          # Thompson 采样 bandit，带 epsilon-greedy 和成本奖励
├── discriminator.py   # 质量重排序器（相关性 + 共识 + 长度）
├── decomposer.py      # 多部分查询拆分器
├── analytics.py       # 基于 SQLite 的请求跟踪
├── scout.py           # OpenRouter 模型发现器
└── .env.example       # API 密钥模板
```

## 支持的提供商

- **DeepSeek** — 原生 API（最快、最便宜：约 $0.15/M）
- **OpenRouter** — 300+ 模型，统一计费
- **Anthropic** — Claude Sonnet，适合关键任务
- **自定义** — 在 `providers/__init__.py` 中添加你自己的提供商

API 密钥从环境变量加载（`DEEPSEEK_API_KEY`、`OPENROUTER_API_KEY` 等）

## 学习优化

Bandit 使用 Thompson 采样跟踪每个分类的性能。当你提交反馈时：

```
POST /feedback
{
  "request_id": "chatcmpl-router-1234",
  "score": 1      // 1 = 👍, 0 = 👎
}
```

...bandit 会更新其先验分布。随着时间的推移，便宜但表现好的模型会在每个分类中上升，而表现不佳的昂贵模型则会下降。分析数据存储在 SQLite 中（`data/analytics.db`）。

## 许可证

MIT
