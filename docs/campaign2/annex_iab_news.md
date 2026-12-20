# Annex C — IAB News（`mdonigian/iab-news-classification`）预注册附件（轻量版）

> 状态：**预注册 · commit 即生效，先于 IAB News 一切实验**；母协议 V3（`5354291`）；共享机器继承 `annex_curlie.md` §5/§8/§9/§7；本文只写差异与明确判据。
> 版本：annex-iab-v1 · 2026-12-20 · 作者：C1。test 读取预算 = 1；账本同 V3。

## 1. 数据卡与划分（无原生 split → 预注册切分算法）

- **来源**：HF `mdonigian/iab-news-classification`；**MIT**；106,280 行；字段 `url`, `domain`, `maintext`, `iab_category`（35 个 IAB Content Taxonomy 3.1 Tier-1 类目）。
- **标签来源披露（硬）**：类目由 **GPT-5-nano 生成，非人工核验**（README 明示）→ 本数据集是 **LLM 弱监督 benchmark**；一切宣称限定于此（§6）。可选人工抽检 100 条估计噪声率（C2/C3，发现前）；**抽检噪声率 > 15% → IAB 降级为描述性数据集，不作 P2 复现伙伴**（预注册决定规则）。
- **文本政策（预注册）**：maintext 截断 **512 词**（确定性，所有模型对称）；url/domain 特征允许；归一化小写、去 www。
- **切分（预注册，seed 42，冻结哈希）**：
  1. **主算法 = 域名组不相交 80/10/10**（group = `domain` 小写去 www；域名级 RNG shuffle 后按行数配额分配 train/val/test）——防「域名记忆」捷径（fodors.com→Travel 类），满足 H5 实体不相交。
  2. **可行性修复（确定性）**：主类（§2）任一在 val/test < 50 行 → 按域名组行数升序从 train 移组补齐至 ≥50；记录移动。
  3. **回退（预注册）**：若某主类域名组 < 3 个无法修复 → 回退**行级分层 80/10/10**（stratify=iab_category, seed 42），**全量披露域名跨 split 重叠率** + 近重复审计，且 IAB 降级为描述性/第二梯队（不作干净 P2 伙伴），除非协调者书面接受重叠披露。
  4. 切分结果（行/域名/类目计数 + 哈希）落 `results/campaign2/datasets.json`；**test 锁定 + 门禁**；近重复文章（ syndication）跨 split 抽样审计（minhash，C2）。
- **角色**：train 拟合；val 发现/选择/阈值；test pristine 1 读；终拟合 = train only。

## 2. 指标与阈值

- **主指标 = macro-F1（主类子集）**：主类 = 全量实例数 **≥ 1,000** 的类目（清单在切分时冻结，预计 ~15–20 类；Politics/Sports/Business and Finance/Entertainment/Medical Health/Crime/Technology & Computing/Food & Drink/Science/Travel/Home & Garden/Pop Culture…）。稀有类（Careers 515 / Communication 376 / Holidays 199 等）**单独报 per-class F1/召回，只作 suggestive**，不入主裁决。
- 辅：全 35 类 macro-F1、micro-F1、accuracy、per-class、mAP（OvR）；阈值政策同 annex A §2.1（val 逐类 F1 最大化，网格 0.05–0.95，冻结，全模型对称）。
- 重采样单位 = 行（文章）；域名组不相交时行 = 独立实体；B/seed/CI/MDE 机器同 annex A。

## 3. 基线族与候选

- B_maj；B_tfidf（maintext 截断词 TF-IDF 1–2 gram + LR，C ∈ {0.1,1,10}）；B_urldomain（url/domain 结构特征 + XGB 小网格）；B_comb（TF-IDF + 结构并集 + LR/XGB）；**B_emb 参考线**（冻结句编码器 + LR；新闻文本上预期强，强制披露）。最强经典 = val 主指标最高者，冻结。
- headroom 未实测（C2 maintext 未全量下载）→ **基线冻结时复核 H1'/H2'**（annex A §1.4 量纲）：最强经典 macro-F1 ≤ 0.85 且 ≥ 0.15；若饱和 → IAB 降级/弃用（预注册）。
- 候选 = 冻结最强经典 base + agent 语义残差层（annex A §5 同构）；语义方向：IAB 类目先验谓词、标题/正文主题词、域名行业词、长尾类目覆盖（provenance 四分类）。

## 4. 功效 / MDE（估计，待实测）

- test ≈ 10,628 行；主类每类 test 正例 ≥ ~100（大类 ≥1,000）：逐类 F1 SE ≈ 0.01–0.05（小主类主导）→ **macro-F1 SE ≈ 0.004–0.008**；配对 SE_Δ ≈ 0.002–0.005 → **MDE80 ≈ 0.006–0.015**（功效低于 Curlie ~5×）。
- **最小意义效应 = Δmacro-F1 ≥ 0.02**（≈1.3–3× MDE；门 = max(0.02, 实测 MDE80)）；val 发现可分辨 Δ ≥ ~0.01。
- 稀有类（test 正例 <100）per-class 只作 descriptive。

## 5. 成功判据（明确）

- **P1**：test 一次读取，冻结候选 − 冻结最强经典基线，**Δ主类-macro-F1 CI 下界 > 0 且 Δ ≥ max(0.02, 实测 MDE80)**；护栏：micro-F1 Δ CI 下界 ≥ −0.01、全 35 macro-F1 Δ CI 下界 ≥ −0.01。
- **P2**：与 Curlie（域名主题）或 Civil Comments（风险语义）构成 ≥2 任务族复现，**同一方法哈希**；IAB 作复现伙伴的前提 = 组不相交切分成功 + 标签抽检噪声 ≤15%（否则降级，复现由 Curlie+Civil 承担）。
- **P3**：消融 + 同预算词法对照（硬门）+ placebo/同支撑随机（annex A 同构）。
- **P4**：seeds {42,43,44} ≥2/3 正 + 均值 > 0；审计零未决；计数/账本 1/1。
- 档位/失败分支同 annex A §7 / V3 §4.5。

## 6. 退化审计与特定披露

1. **LLM 标签噪声**（GPT-5-nano，非人工）：抽检噪声率 + 全部宣称限定「LLM 标注 benchmark」；不得表述为人工真值分类。
2. 域名捷径：组不相交切分消除域名记忆；TLD/域名词泛化信号合法保留；切法/重叠率/修复记录全披露。
3. 近重复/syndication 跨 split 审计（抽样 minhash）；精确重复 > 0.1% → 去重规则（train 优先）+ 披露。
4. 35 类长尾：主类子集裁决 + 稀有类 suggestive 分离；禁止只看 accuracy。
5. maintext 512 词截断对长文信息损失 → 披露；全模型对称。
6. 外部效度：LLM 标注新闻 benchmark，不外推真实内容审核系统。

## 7. 生效

- [x] commit 预注册；[ ] C2 全量下载/切分冻结/哈希/审计/抽检；[ ] 基线冻结（val）+ headroom 复核；[ ] 发现 → 冻结 → test 1 读 → 裁决。