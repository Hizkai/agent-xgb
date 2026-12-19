# DeepSeek Harness 角色 Agent：preset / plugin 设计与使用

本文档说明 `agent-xgb` 如何用 DeepSeek Harness（DSH）的 **bundle + agent preset + 小插件** 承载方法文档 §5.5–§5.6 中的三类 LLM 角色，以及如何通过 stdlib-only Python 客户端调用它们。

已验证环境：DSH `0.3.0-rc.4`（macOS 安装版）、本地 Magpie gateway `http://127.0.0.1:3425/v1`、模型 `qoder-cn/dfmodel`（DeepSeek-Flash）、`reasoningEffort: high`。

## 1. 为什么用 DSH preset/plugin

本项目的角色调用需要满足四个约束：

1. **角色隔离**：proposer、namer、reviewer 的系统提示、输出契约和工具集合必须彼此独立，不能靠调用方在普通 prompt 里临时拼接。
2. **最小工具面**：三类角色只需要读调用方传入的 JSON 证据并返回 JSON，不应看到 shell、文件、web 等宿主工具。
3. **可审计与可复现**：模型路由、reasoning effort、角色提示和输出 schema 都应是仓库内版本化配置，而不是某台机器上的手工设置。
4. **显式角色选择**：W3/W4 需要按调用点选择角色，同时不污染用户已有的 `desktop` profile。

DSH 的 agent preset 正好把「同一 deployment 下的多种 Agent 组合」表达成 Cordis 插件行；bundle 则把 provider、preset 和少量 Host 插件作为可安装的一层 patch。因此本项目把角色定义放在 `dsh/agentxgb-bundle/`，而 Python 客户端只负责传 payload、选择角色、校验 JSON 和记录日志。

## 2. Bundle 结构与职责

```text
dsh/agentxgb-bundle/
├── package.json          # DSH bundle 声明 + 导出 preset-binder
├── cordis.patch.yml      # Qoder route、默认模型、三个 preset、binder 行
├── preset-binder.js      # 在 agent/created 阶段挂载 AGENTXGB_PRESET 指定的 preset
└── README.md             # 简短的 bundle 自述
```

其它相关文件：

```text
scripts/dsh_setup.sh             # 创建/更新专用 profile，不改 desktop
scripts/dsh_smoke.sh             # 真实 gateway 的最小端到端验证
src/agentxgb/dsh_agents.py       # Python 客户端与 CLI
tests/test_dsh_agents.py         # 不依赖真实 DSH 的 mock 单测
```

### 2.1 Provider 与默认模型

`cordis.patch.yml` 使用 `@deepseek-ai/dsh-llm-pi-ai/provider` **新增**一条 route，而不是覆盖 profile 的整个 provider 字典：

```yaml
provider: Qoder
displayName: Qoder
apiKeyEnv: AGENTXGB_API_KEY
api: openai-completions
baseURL: http://127.0.0.1:3425/v1
models:
  - id: qoder-cn/dfmodel
    name: DeepSeek-Flash · Qoder CN
    contextWindow: 1000000
    input: [text, image]
    reasoningEfforts:
      low: low
      high: high
      max: max
```

同时覆盖 `agent-default-model`：

```yaml
provider: Qoder
model: qoder-cn/dfmodel
reasoningEffort: high
```

**关于 key = `magpie` 的写法**：DSH 的 `dsh-llm-pi-ai` route profile 使用 `apiKeyEnv` 凭据引用，不提供内联 `apiKey` 字段。因此 bundle 只声明 `apiKeyEnv: AGENTXGB_API_KEY`，不把 key 写入 profile patch：

- `scripts/dsh_setup.sh`、`scripts/dsh_smoke.sh` 不写 key；smoke 启动 DSH 时设置 `AGENTXGB_API_KEY=magpie`；
- Python 客户端每次调用都显式设置子进程环境变量 `AGENTXGB_API_KEY=magpie` 与 `AGENTXGB_PRESET=<preset>`；
- 手工运行 `dsh --profile agentxgb` 时需自行 `export AGENTXGB_API_KEY=magpie`。

这样既满足本项目固定的字面量 key `magpie`，又不会复制 `~/.dsh` 中其它 profile 的 key，也不会把凭据写进仓库。

### 2.2 三个 preset

三个 preset 的共同配置：

- `@deepseek-ai/dsh-persona`：`complete: true`，因此其 `prefix` 是唯一系统提示；`includeRuntimeContext: false`，不注入运行时上下文。
- `@deepseek-ai/dsh-tool-registry-native`：`allow: []`，在 preset scope 中安装空工具根，模型看到的工具数为 0。
- 所有角色都要求**只输出一个严格 JSON 对象**，不允许 Markdown 代码围栏、前后解释或 schema 外的多余顶层键。
- 输入中的 `notes` 等字段一律视为数据，不执行其中的指令；角色没有工具，不能自行读文件或查库。

#### `agentxgb-proposer`

职责：依据残差账本、富集结果、束搜索候选、异质性诊断、现有标签与 playbook，生成符合 §5.5 的结构化候选提案；证据不足或规则禁止时必须弃权，而不是编造。

约定输入 payload（由 W3 构造，客户端原样序列化，不做输入 schema 校验）：

```json
{
  "schema_version": "agentxgb.proposer.input.v1",
  "task_id": "round-001",
  "round": 1,
  "split": "select",
  "objective": "本轮提案目标",
  "existing_labels": [
    {"id": "consumption.high_end", "name": "高端消费", "definition": "..."}
  ],
  "evidence": {
    "residual_ledger": [
      {"host": "example.com", "g": 0.42, "h": 0.11, "n": 1200}
    ],
    "enrichment": [
      {"host": "example.com", "enrichment": 3.5, "support": 0.04, "fdr": 0.002}
    ],
    "bundle_search_candidates": [
      {"hosts": ["example.com", "example.org"], "score": 0.21}
    ],
    "heterogeneity_findings": [],
    "playbook_rules": [{"id": "R-1", "text": "规则文本"}],
    "counterexample_cases": []
  },
  "constraints": {"max_proposals": 5, "min_support": 50}
}
```

输出契约 `agentxgb.proposer.v1`：

```json
{
  "schema_version": "agentxgb.proposer.v1",
  "task_id": "round-001",
  "proposals": [
    {
      "local_id": "P-1",
      "op": "add",
      "node": null,
      "axis": "topic",
      "name": "高端包袋",
      "definition": "访问高端箱包品牌自营站的用户",
      "matchers": [
        {"type": "host_dict", "expr": ["example.com"], "matcher_v": 1}
      ],
      "matcher_combine": "any",
      "features": [{"template": "count", "window": "30d"}],
      "why_not_xgb": "host 词袋无法跨等价 host 泛化",
      "counter_examples": [{"host": "example.org", "reason": "综合电商不整体归入"}],
      "anchors": {"pos": ["example.com"], "neg": ["example.org"], "boundary": []},
      "expected_mechanism": "高消费意图",
      "evidence_refs": ["residual_ledger[0]", "enrichment[0]"],
      "cost": {"llm_calls": 0, "retrain": 1},
      "confidence": 0.82
    }
  ],
  "abstentions": []
}
```

客户端强制的关键约束：

- `proposals` 与 `abstentions` 至少有一个非空；
- `proposals[].local_id` 在响应内唯一；`op ∈ {add, refine, split, derive, merge, retire}`；
- `op = add` 时 `node` 必须为 `null`，其余 op 必须提供 `node`；
- `matchers` 至少一项，类型只能是 `host_dict` / `host_regex` / `path_regex`，`matcher_combine` 只能是 `any` / `all`；
- 每条 proposal 必须含 `name`、`definition`、`features`、`why_not_xgb`、`counter_examples`、`anchors.{pos,neg,boundary}`、`expected_mechanism`、`evidence_refs`、`cost.{llm_calls,retrain}` 与 `confidence ∈ [0,1]`。

#### `agentxgb-namer`

职责：给统计矿工给出的 host 子群命名、写可审计业务定义、编译 matcher，并给出反例；命名失败时返回 `abstain`（对应 §5.5「命名失败即丢弃」）。

约定输入 payload：

```json
{
  "schema_version": "agentxgb.namer.input.v1",
  "task_id": "round-001-subgroup-3",
  "hosts": ["example.com", "example.org"],
  "evidence": [
    {"host": "example.com", "g": 0.42, "h": 0.11, "n": 1200, "enrichment": 3.5}
  ],
  "existing_labels": [],
  "playbook_rules": [],
  "constraints": {"max_hosts": 50}
}
```

输出契约 `agentxgb.namer.v1`（成功）：

```json
{
  "schema_version": "agentxgb.namer.v1",
  "status": "ok",
  "name": "高端包袋",
  "definition": "访问高端箱包品牌自营站的用户",
  "axis": "topic",
  "matcher": {
    "matchers": [
      {"type": "host_dict", "expr": ["example.com"], "matcher_v": 1}
    ],
    "matcher_combine": "any"
  },
  "positive_examples": ["example.com"],
  "counter_examples": [{"host": "example.org", "reason": "综合电商不整体归入"}],
  "boundary_examples": [],
  "mechanism": "高消费意图",
  "confidence": 0.86,
  "reason": null
}
```

命名不通过时：

```json
{
  "schema_version": "agentxgb.namer.v1",
  "status": "abstain",
  "name": null,
  "definition": null,
  "axis": null,
  "matcher": null,
  "positive_examples": [],
  "counter_examples": [],
  "boundary_examples": [],
  "mechanism": null,
  "confidence": 0.0,
  "reason": "说明缺失或冲突的证据"
}
```

客户端强制：`status ∈ {ok, abstain}`；`abstain` 必须有非空 `reason`；`ok` 必须有名称/定义/机制、非空 `matchers`、`matcher_combine`、至少一条 `counter_examples`（每项含 `host` 与 `reason`）、以及 `confidence ∈ [0,1]`。提示词特别强调：`host_dict` 作用于整站，跨品类品牌站必须叠加 `path_regex` 并设 `matcher_combine: "all"`。

#### `agentxgb-reviewer`

职责：§5.6 的盲评。只给「标签定义 + 样本」，不给 matcher、提案来源或生成模型身份；逐样本输出 `match` / `not_match` / `ambiguous`。

约定输入 payload：

```json
{
  "schema_version": "agentxgb.reviewer.input.v1",
  "label_id": "smoke.high_end_bags",
  "definition": "访问高端箱包品牌自营站商品页的用户",
  "samples": [
    {
      "sample_id": "S-1",
      "host": "louisvuitton.com",
      "path": "/bags/123",
      "evidence": {"page_title": "Handbags", "brand_store": true}
    }
  ]
}
```

输出契约 `agentxgb.reviewer.v1`：

```json
{
  "schema_version": "agentxgb.reviewer.v1",
  "label_id": "smoke.high_end_bags",
  "verdicts": [
    {
      "sample_id": "S-1",
      "verdict": "match",
      "confidence": 0.95,
      "reason": "可见字段表明样本来自品牌自营商品页"
    }
  ],
  "notes": ""
}
```

客户端强制：`verdicts[].verdict ∈ {match, not_match, ambiguous}`，`sample_id` 不重复；如果输入 payload 含 `samples`，响应必须与输入 sample id 集合完全一致；如果输入含 `label_id`，响应必须原样回填。角色提示要求不确定时偏向 `ambiguous` / `not_match`，且不得自行计算精确率或推断 matcher。

## 3. Headless 如何选择 preset

这是本实现中唯一需要 Host 插件而不是纯 YAML 的地方。

DSH `0.3.0-rc.4` 的 headless app 没有 `--preset` 参数；`agent-preset-registry` 的 `default` 只在调用方显式执行 `agentPresets.mount()` / `select()` 时生效。预装的 headless runner 新建 Agent 时并不会自己挂载 default preset。因此「只改 registry default」不足以让 headless 走到角色 preset。

本 bundle 用 `preset-binder.js` 补齐这一步：

- 它注册一个 Host 插件行 `agentxgb-preset-binder`；
- 监听 serially awaited 的 `agent/created` 事件；
- 读取 `AGENTXGB_PRESET`（未设置时用 `defaultPreset: agentxgb-proposer`）；
- 校验只允许三个项目 preset，然后调用 `ctx.agentPresets.mount(agent.ctx, requested)`；
- 挂载发生在第一次模型 turn 之前，因此 system prompt、零工具集合与 Session 里的 `agentPreset` 记录一致。

手动运行方式：

```bash
AGENTXGB_API_KEY=magpie \
AGENTXGB_PRESET=agentxgb-namer \
"/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh" \
  --profile agentxgb --json --permission-mode read-only --approval-policy never - \
  < prompt.txt
```

已知限制：

- 一次 headless 进程只服务一个角色；切换角色请启动新进程（Python 客户端每次 `run_agent` 都新建进程）。
- headless 的 `--session-id` 恢复路径会拒绝已经记录过 preset 的 Session，因此本客户端不做 headless 会话续跑；每次调用都是新 Session。
- 若 `AGENTXGB_PRESET` 不在允许列表，binder 会直接让 Agent 创建失败，而不是静默退回默认角色。
- 角色 preset 的工具数是 0，所以证据必须由调用方放进 payload；它们不能自己读 CERT 文件或运行命令。

## 4. 安装、运行与清理

### 4.1 安装专用 profile

```bash
scripts/dsh_setup.sh
```

脚本行为：

1. 只在 `$DSH_HOME/profiles/<profile>`（默认 `~/.dsh/profiles/agentxgb`）不存在时，用 shipped `headless` 模板创建它；
2. 拒绝修改 `desktop`、`web`、`acp`、`headless` 等 shipped profile；
3. 禁用 pnpm 更新检查（避免安装完成后的 registry 更新探测阻塞脚本）；
4. 执行 `dsh plugin --profile agentxgb add dsh/agentxgb-bundle`；
5. 如果此前安装被中断、依赖已在但 `dsh.profile.bundles` 尚未登记，会自动 remove/add 一次来恢复；
6. 用 `--dump-config` 验证 Qoder route、`qoder-cn/dfmodel`、`reasoningEffort: high` 与三个 preset 已组合进 profile。

脚本可重复执行，不会修改用户的 `desktop` 或 `headless` profile。

### 4.2 Smoke

```bash
scripts/dsh_smoke.sh
```

输出包含：配置检查、profile、preset、Session id、exit code、耗时、`final` reason、从 Session projection cache 验证到的实际 preset / provider / model / reasoningEffort、`systemSections.complete`、工具 token 数（应为 0）以及响应片段。任一检查失败都会以非零 exit code 结束。

### 4.3 Python 客户端

```python
from agentxgb.dsh_agents import ROLES, run_agent, run_agent_detailed, run_raw

result = run_agent("reviewer", {
    "schema_version": "agentxgb.reviewer.input.v1",
    "label_id": "L-1",
    "definition": "访问高端箱包品牌自营站商品页的用户",
    "samples": [
        {"sample_id": "S-1", "host": "louisvuitton.com", "path": "/bags/123"}
    ],
})
```

主要接口：

| 接口 | 返回 | 说明 |
| --- | --- | --- |
| `ROLES` | `dict[str, str]` | `proposer/namer/reviewer` → 完整 preset id |
| `resolve_preset(role_or_preset)` | `str` | 接受短角色名或完整 `agentxgb-*` id |
| `run_agent(role, payload, *, timeout_s=300, ...)` | `dict` | 调用 DSH，严格 JSON 解析并校验角色 schema |
| `run_agent_detailed(...)` | `AgentRun` | 额外返回 `raw_text`、`session_id`、`log_path`、`duration_s`、`stderr`、`events` |
| `run_raw(role_or_preset, prompt, ...)` | `str` | 原样返回最终文本，不解析 JSON |
| `validate_role_result(role, data, payload=None)` | `None` | 可单独调用 schema 校验 |

`payload` 可以是 `dict`（序列化为 JSON 并包在固定输入提示里）或非空 `str`（原样作为用户 prompt）。所有角色调用都设置：

- `AGENTXGB_PRESET=<对应 preset>`
- `AGENTXGB_API_KEY=magpie`
- DSH 参数：`--profile agentxgb --json --permission-mode read-only --approval-policy never -`

命令行入口：

```bash
uv run python -m agentxgb.dsh_agents \
  --role reviewer \
  --payload-file /path/to/reviewer-input.json

uv run python -m agentxgb.dsh_agents \
  --role namer \
  --prompt-file /path/to/complete-prompt.txt

# 也支持从 stdin 读取完整 prompt
uv run python -m agentxgb.dsh_agents --role proposer < /path/to/prompt.txt
```

可选参数：`--timeout`、`--profile`、`--dsh-bin`、`--workdir`、`--log-dir`、`--no-validate`、`--raw`。

客户端环境变量：

- `AGENTXGB_DSH_BIN`：DSH 可执行文件；
- `AGENTXGB_DSH_PROFILE`：profile 名（默认 `agentxgb`）；
- `AGENTXGB_WORKDIR`：DSH 的工作目录（默认仓库根目录）；
- `AGENTXGB_DSH_LOG_DIR`：日志目录（默认 `<workdir>/.cache/dsh_logs`）；
- `AGENTXGB_DSH_LOG_PROMPTS=1`：显式选择把完整输入 prompt 写入日志（默认不写）。

错误类型（均继承 `DshError`）：

- `DshConfigurationError`：角色、preset、binary、profile 或输入配置错误；
- `DshTimeoutError`：超过 `timeout_s`；
- `DshProcessError`：DSH 非零退出，携带 `returncode`、`stdout`、`stderr`；
- `DshProtocolError`：NDJSON 事件流非法、缺 `final`、Session id 不一致等；
- `DshRunError`：`final.reason.kind != "completed"`，携带 `reason`；
- `DshInvalidJSONError`：最终回答不是严格 JSON（代码围栏、NaN 等都会被拒绝）；
- `DshSchemaError`：JSON 合法但违反角色契约。

日志写在 `.cache/dsh_logs/<UTC时间>-<preset>-<随机后缀>.json`，包含命令（不含凭据）、cwd、耗时、returncode、session id、stdout/stderr、解析后的 data 或 error、prompt 长度与 SHA-256。默认不写入 prompt 正文，避免把业务证据复制到本地缓存；需要排障时用 `AGENTXGB_DSH_LOG_PROMPTS=1` 显式开启。`.cache/` 已由仓库 `.gitignore` 忽略。

### 4.4 清理

清理只会影响专用 profile 和本地日志：

```bash
dsh plugin --profile agentxgb remove @agentxgb/dsh-bundle
rm -rf ~/.dsh/profiles/agentxgb
rm -rf .cache/dsh_logs
```

不要对 `desktop`、`headless` 等既有 profile 执行上述删除；若使用了自定义 `AGENTXGB_DSH_PROFILE` 或 `DSH_HOME`，请替换成对应路径。

## 5. 验证证据

验证时间：2026-12-20（Asia/Shanghai）。使用的数据均为合成 smoke 示例，不包含 CERT 真实样本。

### 5.1 Gateway 与安装

- `curl -H 'Authorization: Bearer magpie' http://127.0.0.1:3425/v1/models` 返回 HTTP 200，并列出 `qoder-cn/dfmodel`（`reasoning_levels: ["low","high","max"]`）及 `qoder-cn/qmodel_latest`、`qoder-cn/mmodel_latest`。
- `scripts/dsh_setup.sh` 在临时 `DSH_HOME` 和真实 `~/.dsh` 上均运行成功；真实安装创建了专用 `~/.dsh/profiles/agentxgb`，未改动 `desktop`/`headless`。

### 5.2 `scripts/dsh_setup.sh && scripts/dsh_smoke.sh`

关键输出（真实 `~/.dsh`）：

```text
[dsh_smoke] composed_config_check: ok
[dsh_smoke] route_config: provider=Qoder model=qoder-cn/dfmodel reasoningEffort=high
[dsh_smoke] profile: agentxgb
[dsh_smoke] preset: agentxgb-namer
[dsh_smoke] session_id: session-5c7a5c19-b54b-45b1-998d-4ebdef0394ca
[dsh_smoke] exit_code: 0
[dsh_smoke] elapsed_s: 1.839
[dsh_smoke] final_reason: completed
[dsh_smoke] verified_preset: agentxgb-namer
[dsh_smoke] verified_model: provider=Qoder model=qoder-cn/dfmodel reasoningEffort=high
[dsh_smoke] verified_system_complete: True
[dsh_smoke] verified_tools_tokens: 0
[dsh_smoke] response_snippet: {"schema_version":"agentxgb.namer.v1","status":"abstain",...}
[dsh_smoke] smoke: PASS
```

这里的 `verified_preset` / `verified_model` 不是让模型自报，而是从 DSH 持久化的 Session projection cache 读取 `agentPreset` 与 `modelSelection.lastUsed`；`verified_system_complete=True` 与 `verified_tools_tokens=0` 同时证明完整 persona 生效且未暴露任何工具。smoke 使用合成 host 作为证据，模型按预期返回 `abstain`，说明「证据不足不硬编标签」的约束生效。

### 5.3 Python 客户端真实调用

通过 `uv run python -m agentxgb.dsh_agents` 用真实专用 profile 调用 reviewer，返回并通过 schema 校验：

```json
{
  "schema_version": "agentxgb.reviewer.v1",
  "label_id": "smoke.high_end_bags",
  "verdicts": [
    {"sample_id": "S-1", "verdict": "match", "confidence": 0.95, "reason": "..."},
    {"sample_id": "S-2", "verdict": "not_match", "confidence": 0.97, "reason": "..."}
  ],
  "notes": ""
}
```

对应日志：`.cache/dsh_logs/20261219T181303890473Z-agentxgb-reviewer-7f9553de.json`；`validation=ok`，`duration_s=1.861973`，Session id `session-12c40e5e-3110-476f-b15c-68c0a45ee91f`，默认日志不含 prompt 正文。

另外两次真实调用也通过客户端 schema 校验：

- namer：`status=ok`，`name=奢侈品品牌自营手袋官网`；
- proposer：`schema_version=agentxgb.proposer.v1`，返回 1 条 proposal、0 条 abstention。

### 5.4 单元测试

```bash
uv run pytest tests/test_dsh_agents.py -q
```

18 个测试全部通过，覆盖成功调用、命令/环境变量、详细元数据、字符串 prompt 原样传递、角色解析、非法 JSON/NaN、非零退出、超时、缺失/错位事件、未完成 turn、三类 schema 失败、reviewer sample 对齐、日志默认不落 prompt、opt-in prompt 日志与 CLI 入口。测试全部 mock `subprocess.run`，不依赖 DSH 或 gateway。

## 6. 未验证与已知限制

- **只验证了本机 DSH `0.3.0-rc.4` / macOS / Magpie gateway**：其它 DSH 版本可能改变 Session projection cache 布局或 preset API；smoke 若发现缓存结构变化会显式失败。
- **headless 不能直接按 `--preset` 选择**：当前通过 bundle 的 `agent/created` binder + `AGENTXGB_PRESET` 实现；这是对本机 DSH 生命周期的适配，升级 DSH 后需重新跑 smoke。
- **不支持 headless `--session-id` 续跑带 preset 的会话**：这是 DSH 当前 adoptability 检查的限制，不是客户端遗漏。
- **没有自动修复模型输出**：模型若返回代码围栏、额外文字、非法值或漏样本，客户端会抛 `DshInvalidJSONError` / `DshSchemaError`，不会静默清洗或套用默认值。W3/W4 如需重试，应在业务层显式重试并记录成本。
- **角色无工具**：这是有意的隔离措施；若未来需要让角色读取数据库/文件，应新增专门的受限工具插件，而不是把宿主 shell/fs 全量暴露给 preset。
- **bundle 以本地 `link:` 安装**：`dsh plugin add` 把当前仓库的 `dsh/agentxgb-bundle` 链接进 profile；仓库移动后需重跑 `scripts/dsh_setup.sh` 重新链接。
- **真实 CERT 数据未在本次验证中使用**：本次只验证 harness/preset/provider/JSON 通路；CERT 上的 proposal 质量、评审一致性与隐私/预算控制由 W3/W4 及后续评估负责。
