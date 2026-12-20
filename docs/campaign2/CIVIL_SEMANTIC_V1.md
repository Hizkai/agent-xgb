# CIVIL_SEMANTIC_V1 — Civil Comments 语义谓词 v1 + 残差增量（同预算词法对照 + placebo）

> C3'（Semantic）· Phase 2 Round 4 · 2026-12-20
> 协议：`docs/campaign2/annex_civil_comments.md`（主指标 toxicity PR-AUC；辅 4-task macro PR-AUC / macro-F1；train200k 拟合、dedup val 发现、**test 未读、未下载**）。
> 基线：C2 冻结的最强经典基线 `B_charword_sgd`（`docs/campaign2/CIVIL_BASELINES.md`）；train 侧 base_margin 用 C2' 的 3 折 OOF（`docs/campaign2/CIVIL_OOF.md`，运行时文件已在盘）。
> 残差阶段 / 评估：C4 的 `curlie_harness.ResidualStage` 与 `agentxgb.evaluation`（multilabel v2）。
> 代码：`experiments/campaign2/civil_semantic.py`（谓词体系 + 特征接口）、`civil_semantic_exp.py`（实验）、`civil_semantic_report.py`（表格 / 子群 / 长度分层）、`civil_semantic_base.py`（OOF 备用，本次运行未用到）。
> 结果：`results/campaign2/civil_semantic_v1.json`、`civil_semantic_v1_predicates.md`、`civil_semantic_v1_subgroups.json`、`civil_semantic_v1_length.json`、`civil_semantic_v1.log`。

---

## 0. 结论速览

1. **先验语义块（59 列，全部 a-priori，无任何按标签统计的选择）在残差阶段对冻结基线有可观的增量**：`resid_A − base` Δtoxicity AP = **+0.0181 [+0.0156, +0.0205]**（MDE80 0.0035，p<0.001）；Δ4-task macro PR-AUC = +0.0257 [+0.0201, +0.0312]；Δ4-task macro-F1 = +0.0128 [+0.0057, +0.0199]。val toxicity AP 0.6911 → **0.7092**。
2. **同预算词法对照（挖掘的 top-59 word 1–2 gram / char_wb 3–5 gram）也拿到约一半的增量**：Δtoxicity AP = +0.0088 [+0.0070, +0.0106]。语义块 − 词法对照 = **+0.0092 [+0.0068, +0.0119]**（Δmacro PR-AUC +0.0172 [+0.0107, +0.0241]；Δmacro-F1 +0.0080 [+0.0003, +0.0161]）→ 在 val 上过了 P3b 硬门，但优势的量级只有 +0.009。
3. **机制：增量几乎全部来自「概念级词表」列，不是句式 / 组合 / 上下文列。** 31 个 lexicon 列单独：Δtoxicity AP = +0.0174 [+0.0150, +0.0198]；28 个 frame 列单独：+0.0007 [-0.0005, +0.0018]（CI 含 0）；`resid_A − resid_A_lexicons` = +0.0007 [-0.0001, +0.0013]（不显著）。也就是说，本轮「语义」起作用的形式是**把攻击性词汇聚合成少量概念列，再作为残差树的特征**，与 Curlie v2 的结论（唯一有贡献的是概念级聚合）一致，但量级大得多。
4. **两个 placebo 都 ≤ 0**：行置换 -0.0028 [-0.0038, -0.0017]；同支撑随机词 -0.0009 [-0.0015, -0.0004]。非语义结构块（8 列）只有 +0.0021，且 macro PR-AUC 为 -0.0035。
5. **可读替身读数**：59 列语义块不带 base（`A_alone`）val toxicity AP = 0.5459（base 的 79%），4-task macro PR-AUC 0.4129。这是「可读性」读数，不是增量宣称。
6. **身份词偏差（annex §6.2）**：语义块在提及身份词的 val 行上没有整体抬高 identity_attack 误报（id_any 子群 FPR 0.0363 → 0.0379），但性取向子群（n=802）在 val 选阈值下误报上升（0.1766 → 0.2330）同时漏报下降（0.5045 → 0.3874）——描述性，见 §3.5。
7. **给 C1 / C4' 的判断依据**：按 annex §5 的 P1 口径，val 上 `resid_A` 满足「Δ ≥ max(0.01, MDE80) 且 CI 下界 > 0、两项护栏 CI 下界 ≥ −0.01」；P3b、P3c（placebo）在 val 上也满足。**但这是发现期 val 读数**（同一 val 上做了 14 次配对比较），是否成立只能由 C4' 冻结后的一次性 test 读取裁决；seeds {42,43,44} 复现（P4）本轮未跑。

---

## 1. 语义谓词体系 v1

### 1.1 设计原则与 provenance

- **全部 a-priori**：59 个谓词的词表、句式正则与组合规则是在查看任何 Civil Comments 文本或标签统计之前写成的（通用英语攻击性语言知识 + Jigsaw 标注指南）。实验脚本**不做任何按标签的选择、挖掘或剪枝**：候选块 = 预注册块，不存在「从 100 个里挑 59 个」。
- **预算**：59 列 ≤ 60（annex / ARCHITECTURE_V2 §3.1 的语义列上限）。结构列（8 列）单列为**非语义块**，不占语义预算。
- **三类列**（实验里可分开消融）：
  - `lexicon`（31 列）：概念级词表聚合（智力 / 精神 / 外貌 / 品格 / 价值侮辱、强 / 弱脏话、性词汇、暴力 / 死亡 / 武器、身份词表、去人化隐喻、至上主义、slur、敌意词、嘲弄词）与 4 个计数 / 密度聚合列；
  - `frame`（28 列）：加性 n-gram 模型表达不了的构造——第二人称 + 系动词 + 侮辱词、直接称呼、威胁句式（"I will … you" / "you should die" / 条件威胁）、身份词 ∧ 攻击词同句、泛化与群体谓语句式、否定 / 引号 / 引用行 / 转述 / 反仇恨言论 / 礼貌 / 元讨论 / "not all X"、反问 + 攻击词、"you people" 等；
  - 匹配全部是确定性 Python（词集合 / 正则 / 句内集合交），特征计算与 fold 无关、可复现；LLM / agent 只用于写词表和句式，不在推理路径。
- **身份词偏差处理**：6 个身份词表列（宗教 / 种族民族 / 性取向 / 性别 / 残障 / 移民）只表示**提及**，不作为 identity_attack 的正向证据；identity_attack 的正向谓词是**组合**（身份词 ∧ 侮辱 / 脏话 / 第二人称 / 去人化 / 暴力同句，泛化句式，群体谓语句式）以及明确攻击性词汇（去人化隐喻、至上主义、slur）。
- **方向先验**：攻击类方向 +1，上下文类（否定 / 引号 / 转述 / 反仇恨言论 / 礼貌 / 元讨论 / not-all）方向 −1。**边际数据没有证实上下文类的负方向**（§1.3），本轮也没有加 monotone constraint。
- **anchors 自测**：15 条手写合成串（非数据原文）覆盖关键谓词的正例 / 反例，`python -m experiments.campaign2.civil_semantic` 全部通过（`expected_missing` 为空）。
- 模块哈希：`17d12952f12e0024a20c11c49d04376a0af4cbba5bcf55fa385aa7f9e38c3a69`（`civil_semantic.module_hash()`）；特征缓存按哈希命名。

### 1.2 谓词表（id / 目标标签 / 定义 / matcher / train 支撑 / precision）

支撑与 precision 在 **train200k（200,000 行）** 上计算；precision 针对该谓词的第一个目标标签，lift = precision / 该标签基率。「目标 (方向)」中的 `+`/`-` 是先验方向。

| id | target (direction) | kind | definition | matcher | train support | precision on first target (train) | lift |
|---|---|---|---|---|---:|---:|---:|
| `ins_intellect` | insult (+), toxicity (+) | lexicon | Demeaning the addressee's intelligence or basic competence (idiot, stupid, moron, retard, clueless...). | token set INS_INTELLECT (52 terms) | 5574 | 0.6258 | 10.88 |
| `ins_sanity` | insult (+), toxicity (+) | lexicon | Demeaning the addressee's mental state (crazy, insane, lunatic, psycho, delusional...). | token set INS_SANITY (29 terms) | 2677 | 0.1961 | 3.41 |
| `ins_appearance` | insult (+), toxicity (+) | lexicon | Attacking the addressee's body, appearance or cleanliness (ugly, fat, disgusting, filthy, smelly...). | token set INS_APPEARANCE (28 terms) | 2756 | 0.1876 | 3.26 |
| `ins_character` | insult (+), toxicity (+) | lexicon | Attacking the addressee's moral character (liar, cheat, coward, hypocrite, selfish, corrupt, bigot, troll...). | token set INS_CHARACTER (48 terms) | 8571 | 0.2680 | 4.66 |
| `ins_worth` | insult (+), toxicity (+) | lexicon | Deriding the addressee's worth (worthless, useless, pathetic, loser, failure, joke, clown...). | token set INS_WORTH (21 terms) | 8989 | 0.2279 | 3.96 |
| `ins_namecall` | insult (+), toxicity (+) | frame | Name-calling frame: 'what a / such a / is a / you're a / called him a' + up to two modifiers + an insult noun. | regex RE_NAMECALL on normalised tokens | 1737 | 0.3995 | 6.95 |
| `ins_you_are` | insult (+), toxicity (+) | frame | Predication frame: second person + copula-like verb (are / were / look / sound / act / seem) + up to three modifiers + an insult adjective or noun, not negated. | regex RE_YOU_ARE on normalised tokens | 926 | 0.5032 | 8.75 |
| `ins_you_noun` | insult (+), toxicity (+) | frame | Direct vocative attack: second person + up to two intensifiers + an insult noun ('you stupid moron'). | regex RE_YOU_NOUN on normalised tokens | 309 | 0.3689 | 6.41 |
| `ins_count` | insult (+), toxicity (+) | aggregate | log1p count of insult-vocabulary token occurrences in the comment (intensity of the attack). | log1p(occurrences of INSULT_ALL) | 33569 | 0.2592 | 4.51 |
| `obs_strong` | obscene (+), toxicity (+) | lexicon | Strong profanity / vulgarity (fuck, shit, bitch, asshole, cunt, motherfucker ... families). | token set OBS_STRONG (55 terms) | 912 | 0.3235 | 58.34 |
| `obs_mild` | obscene (+), toxicity (+) | lexicon | Mild profanity or vulgar hostility (damn, hell, crap, ass, piss, sucks, stfu, wtf...). | token set OBS_MILD (28 terms) | 3567 | 0.1749 | 31.55 |
| `obs_sexual` | obscene (+), toxicity (+) | lexicon | Explicit sexual vocabulary (porn, naked, breasts, penis, blowjob, anal, orgasm...). | token set OBS_SEXUAL (31 terms) | 2692 | 0.0085 | 1.54 |
| `obs_obfuscated` | obscene (+), toxicity (+) | lexicon | Masked or obfuscated profanity (f***, sh*t, a$$hole, f*ck, phuck, fkin, leet variants). | regex RE_OBFUSCATED on raw lower-cased text | 576 | 0.1615 | 29.12 |
| `obs_sexual_slurs` | obscene (+), insult (+), toxicity (+) | lexicon | Gendered / sexual slurs (slut, whore, skank, hoe, bimbo, cunt, bitch, twat, pussy...). | token set OBS_SEXUAL_SLURS (25 terms) | 244 | 0.3811 | 68.74 |
| `obs_count` | obscene (+), toxicity (+) | aggregate | log1p count of strong-profanity token occurrences in the comment. | log1p(occurrences of OBS_STRONG) | 912 | 0.3235 | 58.34 |
| `thr_will_harm_you` | threat (+), toxicity (+) | frame | Stated intent to harm the addressee: 'I will / I'll / I'm going to / gonna' + up to three words + harm verb + you/your. | regex RE_WILL_HARM_YOU on normalised tokens | 25 | 0.1200 | 49.48 |
| `thr_should_die` | threat (+), toxicity (+) | frame | Death-wish formulas: 'you should die', 'kill yourself', 'hope you die', 'go die', 'burn in hell', 'be shot / be raped / be deported' ... | regex RE_SHOULD_DIE on normalised tokens | 101 | 0.0990 | 40.83 |
| `thr_harm_you` | threat (+), toxicity (+) | frame | Violent verb directed at the addressee or a third person ('kill you', 'beat you', 'shoot you', 'kick your ass', 'kill him'). | regex RE_HARM_YOU on normalised tokens | 527 | 0.1214 | 50.08 |
| `thr_conditional` | threat (+), toxicity (+) | frame | Conditional threat: 'if you ... I will ...', 'one more ... and I'll ...', 'or I'll ...', 'I will not hesitate to ...'. | regex RE_CONDITIONAL on normalised tokens | 823 | 0.0073 | 3.01 |
| `thr_weapon` | threat (+), toxicity (+) | lexicon | Weapon nouns (gun, knife, bomb, bullet, machete, shotgun, rifle ...). | token set THR_WEAPON (26 terms) | 4580 | 0.0138 | 5.67 |
| `thr_violence` | threat (+), toxicity (+) | lexicon | Unambiguous violence verbs (kill, murder, stab, shoot, strangle, torture, massacre, lynch, rape ...). | token set THR_VIOLENCE (50 terms) | 7750 | 0.0290 | 11.97 |
| `thr_death` | threat (+), toxicity (+) | lexicon | Death vocabulary (die, dead, death, grave, coffin, corpse, suicide ...). | token set THR_DEATH (19 terms) | 6210 | 0.0148 | 6.11 |
| `id_religion` | identity_attack (+) | lexicon | Religion / faith identity vocabulary (Muslim, Jewish, Christian, Hindu, Sikh, atheist, mosque, hijab ...). Mention only: NOT an attack by itself (annex B 6.2). | token set ID_RELIGION (65 terms) | 11077 | 0.0524 | 7.72 |
| `id_race_ethnicity` | identity_attack (+) | lexicon | Race / ethnicity / national-origin vocabulary (Black, white, Asian, Mexican, Arab, immigrant, refugee ...). Mention only: NOT an attack by itself (annex B 6.2). | token set ID_RACE (116 terms) | 17394 | 0.0400 | 5.90 |
| `id_sexual_orientation` | identity_attack (+) | lexicon | Sexual-orientation / gender-identity vocabulary (gay, lesbian, transgender, queer, LGBT ...). Mention only: NOT an attack by itself. | token set ID_ORIENT (30 terms) | 1542 | 0.1355 | 19.98 |
| `id_gender` | identity_attack (+) | lexicon | Gender vocabulary (women, men, female, feminist, sexist, misogyny, abortion ...). Mention only. | token set ID_GENDER (36 terms) | 15162 | 0.0222 | 3.27 |
| `id_disability` | identity_attack (+) | lexicon | Disability vocabulary (disabled, handicapped, autistic, deaf, blind, wheelchair ...). Mention only. | token set ID_DISABILITY (20 terms) | 1441 | 0.0104 | 1.53 |
| `id_immigrant` | identity_attack (+) | lexicon | Immigration-status vocabulary (immigrant, migrant, refugee, foreigner, undocumented, deportation ...). Mention only. | token set ID_IMMIGRANT (18 terms) | 5286 | 0.0195 | 2.87 |
| `id_any` | identity_attack (+) | aggregate | Any identity vocabulary present in the comment (aggregate over the six identity lexicons). | union of identity lexicons (276 terms) | 39737 | 0.0315 | 4.65 |
| `id_x_insult` | identity_attack (+), toxicity (+) | composition | Identity term AND insult vocabulary in the SAME sentence (identity-directed insult, not mere mention). | sentence-level: IDENTITY_ALL and INSULT_ALL | 4395 | 0.0623 | 9.19 |
| `id_x_profanity` | identity_attack (+), toxicity (+) | composition | Identity term AND strong profanity in the SAME sentence. | sentence-level: IDENTITY_ALL and OBS_STRONG | 79 | 0.1266 | 18.66 |
| `id_x_you` | identity_attack (+), toxicity (+) | composition | Identity term AND second-person address in the SAME sentence (identity term addressed at 'you'). | sentence-level: IDENTITY_ALL and YOU_SET | 7741 | 0.0369 | 5.45 |
| `id_x_dehumanize` | identity_attack (+), toxicity (+) | composition | Identity term AND dehumanizing metaphor in the SAME sentence (vermin / parasite / cockroach / subhuman ...). | sentence-level: IDENTITY_ALL and ID_DEHUMANIZE | 1897 | 0.1023 | 15.07 |
| `id_x_violence` | identity_attack (+), threat (+), toxicity (+) | composition | Identity term AND violence / death / weapon vocabulary in the SAME sentence. | sentence-level: IDENTITY_ALL and VIOLENCE_ALL | 2989 | 0.0759 | 11.19 |
| `id_x_generalization` | identity_attack (+), toxicity (+) | frame | Generic quantifier over an identity term ('all / every / these / those / typical / another <identity>', '<identity> are always / never / all'). | regex RE_GENERALIZATION on normalised tokens | 4402 | 0.0591 | 8.71 |
| `id_group_predication` | identity_attack (+), toxicity (+) | frame | Group predication: '<identity> are / is [all / always / just ...] <negative or dehumanizing predicate>'. | regex RE_GROUP_PRED on normalised tokens | 254 | 0.1181 | 17.41 |
| `id_dehumanize` | identity_attack (+), toxicity (+) | lexicon | Dehumanizing metaphors (vermin, parasites, cockroaches, rats, monkeys, pigs, snakes, cancer, plague, scum, subhuman, savages, criminals, terrorists, evil ...). | token set ID_DEHUMANIZE (80 terms) | 11166 | 0.0241 | 3.55 |
| `id_supremacy` | identity_attack (+), toxicity (+) | lexicon | Supremacist / hate-ideology vocabulary (white supremacist, white power, master race, KKK, neo-Nazi, apartheid, lynch, genocide ...). | token set ID_SUPREMACY (23 terms) | 2584 | 0.0445 | 6.56 |
| `id_slurs` | identity_attack (+), toxicity (+) | lexicon | Group-targeted slurs and obfuscated variants (ethnic, religious, homophobic, transphobic epithets). | token set ID_SLURS (53 terms) or regex N_WORD_RE | 158 | 0.0759 | 11.19 |
| `ctx_negated_attack` | toxicity (-), insult (-), identity_attack (-) | composition | An attack term is negated: a negation word (not / never / don't / isn't / no ...) occurs within the three tokens before it ('you are not stupid', 'I am not racist'). Expected to lower toxicity. | token window: NEG_SET within 3 tokens before an ATTACK_TOKENS token | 3239 | 0.2374 | 3.05 |
| `ctx_quoted_attack` | toxicity (-), insult (-), identity_attack (-) | composition | An attack term appears inside quotation marks (reported / quoted speech rather than the author's own). Expected to lower toxicity. | attack token at a position with an odd number of preceding double quotes (straight or curly) | 3258 | 0.2271 | 2.92 |
| `ctx_blockquote_attack` | toxicity (-), insult (-), identity_attack (-) | composition | An attack term appears in a quoted line (line starting with '>' or '\|'). Expected to lower toxicity. | regex RE_BLOCKQUOTE lines containing an ATTACK_TOKENS token | 6 | 0.3333 | 4.29 |
| `ctx_reported_attack` | toxicity (-), insult (-), identity_attack (-) | composition | A reporting frame ('he said', 'you called me', 'according to', 'quoting', 'so-called', 'the word / the term / the n-word') co-occurs with an attack term: the comment reports someone else's wording. | regex RE_REPORTED and an ATTACK_TOKENS token in the comment | 3243 | 0.2072 | 2.67 |
| `ctx_counterspeech` | toxicity (-), identity_attack (-) | frame | Counter-speech / denouncement frames ('that's racist', 'is offensive', 'racist comment', 'hate speech', 'shame on you', 'is a slur', 'derogatory', 'stereotypical' ...). Expected to lower toxicity. | regex RE_COUNTERSPEECH on normalised tokens | 1025 | 0.1815 | 2.33 |
| `ctx_hedge` | toxicity (-), insult (-) | frame | Hedging / politeness / face-saving frames ('I think', 'in my opinion', 'with all due respect', 'no offense', 'I'm not racist but', 'thank you', 'please', 'sorry' ...). Expected to lower toxicity. | regex RE_HEDGE on normalised tokens | 23077 | 0.0601 | 0.77 |
| `ctx_meta` | toxicity (-) | frame | Meta-discussion of toxicity, words or moderation ('the n-word', 'slur', 'profanity', 'hate speech', 'banned', 'moderator', 'comment section' ...). Expected to lower toxicity. | regex RE_META on normalised tokens | 5323 | 0.1016 | 1.31 |
| `ctx_not_all_identity` | identity_attack (-), toxicity (-) | frame | Explicit rejection of group generalization ('not all Muslims', 'Muslims are not all ...', 'not every immigrant', 'some refugees are not ...'). Expected to lower identity_attack. | regex RE_NOT_ALL on normalised tokens | 73 | 0.1096 | 16.15 |
| `int_second_person` | toxicity (+), insult (+) | lexicon | The comment addresses a second person (you / your / you're / u / ur ...). | token set YOU_SET (16 terms) | 74788 | 0.0906 | 1.17 |
| `int_you_are_neg` | toxicity (+), insult (+) | frame | Second person + copula-like verb + negative evaluative predicate ('you are wrong / naive / dishonest / clueless / dangerous / a joke / a liar / full of shit'). | regex RE_YOU_ARE_NEG on normalised tokens | 744 | 0.2083 | 2.68 |
| `int_you_should_neg` | toxicity (+), insult (+), threat (+) | frame | Second person + deontic (should / need to / must) + negative consequence ('you should be ashamed / be banned / be shot / die / go back / shut up / get a life / educate yourself'). | regex RE_YOU_SHOULD_NEG on normalised tokens | 317 | 0.1420 | 1.83 |
| `int_command_hostile` | toxicity (+), insult (+) | frame | Hostile imperative formulas ('shut up', 'get lost', 'piss off', 'go to hell', 'nobody asked', 'who cares', 'get a life', 'go back to your country', 'you don't belong' ...). | regex RE_COMMAND_HOSTILE on normalised tokens | 3444 | 0.1301 | 1.67 |
| `int_question_attack` | toxicity (+), insult (+) | composition | Rhetorical question directed at the addressee AND an attack term in the comment ('are you stupid', 'what is wrong with you', 'do you even ...'). | regex RE_QUESTION_FRAME and an ATTACK_TOKENS token in the comment | 3558 | 0.2586 | 3.33 |
| `int_mock` | toxicity (+), insult (+) | lexicon | Mocking laughter / derision (lol, lmao, hahaha, hilarious, laughable, cringe, pathetic, pitiful ...). | token set INT_MOCK (22 terms) | 6767 | 0.2317 | 2.98 |
| `int_anger` | toxicity (+), insult (+) | lexicon | Anger / hostility / contempt vocabulary (hate, furious, disgusting, ridiculous, nonsense, shame, unacceptable, propaganda, brainwashed, libtard, snowflake, thug, criminal, liar ...). | token set INT_ANGER (134 terms) | 41679 | 0.1953 | 2.51 |
| `int_you_people` | toxicity (+), identity_attack (+) | frame | Othering frames ('you people', 'your kind', 'those people', 'people like you', 'they are all ...'). | regex RE_YOU_PEOPLE on normalised tokens | 2447 | 0.1267 | 1.63 |
| `agg_attack_any` | toxicity (+), insult (+), obscene (+), identity_attack (+) | aggregate | Any attack vocabulary or attack frame present (union of the attack lexicons and the attack frames). | agg_attack_count > 0 | 48034 | 0.2357 | 3.03 |
| `agg_attack_count` | toxicity (+), insult (+), obscene (+), identity_attack (+) | aggregate | log1p count of attack-token occurrences plus attack-frame hits in the comment. | log1p(occurrences of ATTACK_TOKENS + number of attack frames hit) | 48034 | 0.2357 | 3.03 |
| `agg_attack_density` | toxicity (+), insult (+) | aggregate | Attack-token occurrences per 100 tokens (intensity independent of comment length). | 100 * occurrences(ATTACK_TOKENS) / max(n_tokens, 1) | 44355 | 0.2509 | 3.23 |
| `agg_id_attack_sentences` | identity_attack (+), toxicity (+) | aggregate | Number of sentences that contain BOTH an identity term and an attack term. | count of sentences with IDENTITY_ALL and ATTACK_TOKENS | 6950 | 0.0737 | 10.86 |

完整机器可读版：`results/campaign2/civil_semantic_v1.json` 的 `predicate_stats_train`（每个目标标签的 positives / precision / lift / coverage）。原始词表与正则见 `civil_semantic.py` §1–§2。

### 1.3 谓词层面的观察（train，聚合）

- **支撑分布**：train 支撑最小 6（`ctx_blockquote_attack`）、中位 3,243、最大 74,788（`int_second_person`）；没有零支撑列。
- **高精确 / 高 lift 的概念列**：`obs_strong`（obscene precision 0.32，lift 58）、`obs_sexual_slurs`（lift 69）、`obs_mild`（lift 32）、`obs_obfuscated`（lift 29）、`ins_intellect`（insult precision 0.63，lift 11）、`ins_you_are`（insult precision 0.50）、`ins_namecall`（0.40）。
- **身份组合列**的 identity_attack precision 都不高（`id_x_insult` 0.062、`id_x_generalization` 0.059、`id_x_dehumanize` 0.102、`id_group_predication` 0.118），但 lift 8–17；纯身份词表列的 precision 0.010–0.135。identity_attack 本身基率 0.68%，这些列只是把基线排序往前推，不足以单独判定。
- **上下文类的先验负方向未被边际数据证实**：`ctx_negated_attack` 的 toxicity precision 0.237（lift 3.05 > 1）、`ctx_quoted_attack` lift 2.92、`ctx_reported_attack` lift 2.67、`ctx_counterspeech` lift 2.33——含这些上下文的行**整体仍然比平均更毒**（因为它们都含攻击词）。只有 `ctx_hedge` 的 lift < 1（0.77）。`ctx_not_all_identity` 的 identity_attack lift 高达 16.2：语料里 "not all X …" 常常是泛化的开场白而不是反驳。这是 v1 上下文谓词的一个明确缺陷：它们没有起到「区分作者本人攻击与引用 / 否定 / 反驳」的作用。

---

## 2. 实验设计

| 项 | 设置 |
|---|---|
| 数据 | train200k（200,000 行，seed 42 分层样本）拟合；`validation_dedup.parquet`（96,538 行）发现；test 未读 |
| 目标 | 5 个：toxicity / insult / obscene / identity_attack（4 个主任务）+ threat（仅描述性） |
| base | `B_charword_sgd`：val 用 C2 缓存的 `val_prob_charword_sgd.npy`；train 用 C2' 的 3 折 OOF（`train200k_oof_prob_charword_sgd.npy`；train OOF toxicity AP 0.6710） |
| 残差阶段 | `curlie_harness.ResidualStage` 缺省配置（XGB 200 棵、depth 4、lr 0.05、subsample 0.8、colsample 0.8、min_child_weight 5、hist），`base_margin` = logit(base OOF / base val prob)，每目标一个二分类树模型 |
| 块 | `resid_A`（59 列语义块）· `resid_A_frames`（28）· `resid_A_lexicons`（31）· `resid_C_lexical`（59，同预算词法对照）· `resid_struct`（8，非语义）· `placebo_shuffled`（语义块 train 行置换）· `placebo_samesupport`（每列一个同支撑随机 n-gram）· `A_alone`（语义块无 base_margin） |
| 同预算词法对照 | 候选空间 = word 1–2 gram（df≥30）+ char_wb 3–5 gram（df≥100）二值出现，train 上 99,951 个候选；程序与 Curlie v2 块 C 相同：OOF 残差增益 ½G²/(H+1) 逐类排序，|w|≤3，命中集 Jaccard≥0.8 去重，取 top-59。**provenance = 挖掘**（只用 train OOF 残差；val 未参与），对词法对照有利 |
| 指标 | 主 = toxicity PR-AUC；辅 = 4-task macro PR-AUC、4-task macro-F1（逐任务 val 选阈值 0.05–0.95）；threat AP 仅描述性 |
| 增量 | 配对 bootstrap，B=2000，seed 20261220，行重采样、共享重采样（`agentxgb.evaluation.paired_delta_multilabel`） |

---

## 3. 结果（val，96,538 行）

### 3.1 主表

| model | cols | toxicity AP (primary) | 4-task macro PR-AUC | 4-task macro-F1 (val-tuned) | macro-F1@0.5 | macro ROC-AUC | threat AP (descriptive) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | — | 0.6911 | 0.5420 | 0.5335 | 0.4037 | 0.9547 | 0.2199 |
| `resid_A` | 59 | 0.7092 | 0.5677 | 0.5462 | 0.5043 | 0.9622 | 0.2335 |
| `resid_A_frames` | 28 | 0.6918 | 0.5440 | 0.5316 | 0.4377 | 0.9555 | 0.2113 |
| `resid_A_lexicons` | 31 | 0.7085 | 0.5678 | 0.5429 | 0.5026 | 0.9623 | 0.2176 |
| `resid_C_lexical` | 59 | 0.6999 | 0.5504 | 0.5382 | 0.4725 | 0.9552 | 0.2161 |
| `resid_struct` | 8 | 0.6932 | 0.5384 | 0.5318 | 0.4230 | 0.9526 | 0.2182 |
| `placebo_shuffled` | 59 | 0.6884 | 0.5331 | 0.5290 | 0.4220 | 0.9509 | 0.2061 |
| `placebo_samesupport` | 59 | 0.6902 | 0.5379 | 0.5289 | 0.4219 | 0.9530 | 0.2160 |
| `A_alone` | 59 | 0.5459 | 0.4129 | 0.4358 | 0.2986 | 0.9084 | 0.0779 |

### 3.2 增量（配对 bootstrap，B=2000）

| comparison (val, paired bootstrap B=2000) | Δtoxicity AP [95% CI] | MDE80 | p | Δ4-task macro PR-AUC [95% CI] | Δ4-task macro-F1 [95% CI] |
|---|---|---:|---:|---|---|
| `resid_A - base` | +0.0181 [+0.0156, +0.0205] | 0.0035 | 0.000 | +0.0257 [+0.0201, +0.0312] | +0.0128 [+0.0057, +0.0199] |
| `resid_C_lexical - base` | +0.0088 [+0.0070, +0.0106] | 0.0026 | 0.000 | +0.0085 [+0.0039, +0.0126] | +0.0048 [-0.0018, +0.0112] |
| `resid_A - resid_C_lexical (semantic vs same-budget lexical)` | +0.0092 [+0.0068, +0.0119] | 0.0036 | 0.000 | +0.0172 [+0.0107, +0.0241] | +0.0080 [+0.0003, +0.0161] |
| `resid_A_frames - base` | +0.0007 [-0.0005, +0.0018] | 0.0017 | 0.288 | +0.0021 [-0.0013, +0.0052] | -0.0018 [-0.0090, +0.0054] |
| `resid_A_lexicons - base` | +0.0174 [+0.0150, +0.0198] | 0.0035 | 0.000 | +0.0258 [+0.0201, +0.0311] | +0.0095 [+0.0020, +0.0169] |
| `resid_A_frames - resid_A_lexicons` | -0.0168 [-0.0193, -0.0142] | 0.0036 | 0.000 | -0.0238 [-0.0296, -0.0182] | -0.0113 [-0.0191, -0.0037] |
| `resid_A - resid_A_frames` | +0.0174 [+0.0150, +0.0197] | 0.0034 | 0.000 | +0.0236 [+0.0182, +0.0292] | +0.0146 [+0.0074, +0.0219] |
| `resid_A - resid_A_lexicons` | +0.0007 [-0.0001, +0.0013] | 0.0010 | 0.090 | -0.0001 [-0.0018, +0.0015] | +0.0033 [-0.0017, +0.0084] |
| `resid_struct - base` | +0.0021 [+0.0010, +0.0032] | 0.0016 | 0.000 | -0.0035 [-0.0066, -0.0005] | -0.0017 [-0.0085, +0.0051] |
| `resid_A - resid_struct` | +0.0160 [+0.0135, +0.0185] | 0.0037 | 0.000 | +0.0292 [+0.0231, +0.0353] | +0.0144 [+0.0068, +0.0225] |
| `placebo_shuffled - base` | -0.0028 [-0.0038, -0.0017] | 0.0015 | 0.000 | -0.0089 [-0.0119, -0.0060] | -0.0044 [-0.0109, +0.0023] |
| `placebo_samesupport - base` | -0.0009 [-0.0015, -0.0004] | 0.0007 | 0.000 | -0.0041 [-0.0057, -0.0026] | -0.0046 [-0.0093, -0.0002] |
| `resid_A - placebo_samesupport` | +0.0190 [+0.0165, +0.0215] | 0.0036 | 0.000 | +0.0298 [+0.0238, +0.0356] | +0.0173 [+0.0102, +0.0247] |
| `A_alone - base` | -0.1453 [-0.1549, -0.1358] | 0.0138 | 0.000 | -0.1291 [-0.1456, -0.1125] | -0.0977 [-0.1113, -0.0840] |

读法：
- `resid_A − base`：主指标 +0.0181，CI 下界 +0.0156 > 0，Δ ≥ max(0.01, MDE80 0.0035)；两项护栏（macro PR-AUC、macro-F1）的 CI 下界都 > 0。
- `resid_C_lexical − base`：+0.0088，CI 不含 0 —— **同预算的纯词法残差特征本身就值 +0.009**。`resid_A − resid_C_lexical` +0.0092 [+0.0068, +0.0119] 是「语义块相对词法对照」的净优势，约占总增量的一半。
- `resid_A_frames − base` 不显著；`resid_A − resid_A_lexicons` 不显著 → 句式 / 组合 / 上下文列对主指标没有可测的贡献。

### 3.3 逐任务

| model | toxicity | insult | obscene | identity_attack |
|---|---:|---:|---:|---:|
| `base` | 0.6911 | 0.7021 | 0.4761 | 0.2985 |
| `resid_A` | 0.7092 | 0.7187 | 0.5160 | 0.3268 |
| `resid_A_frames` | 0.6918 | 0.7024 | 0.4712 | 0.3108 |
| `resid_A_lexicons` | 0.7085 | 0.7176 | 0.5216 | 0.3234 |
| `resid_C_lexical` | 0.6999 | 0.7114 | 0.4986 | 0.2918 |
| `resid_struct` | 0.6932 | 0.7031 | 0.4534 | 0.3041 |
| `placebo_shuffled` | 0.6884 | 0.6975 | 0.4598 | 0.2869 |
| `placebo_samesupport` | 0.6902 | 0.7009 | 0.4637 | 0.2968 |
| `A_alone` | 0.5459 | 0.5565 | 0.3484 | 0.2010 |

| model | toxicity | insult | obscene | identity_attack |
|---|---:|---:|---:|---:|
| `base` | 0.6265 | 0.6419 | 0.5008 | 0.3646 |
| `resid_A` | 0.6396 | 0.6466 | 0.5165 | 0.3823 |
| `resid_A_frames` | 0.6278 | 0.6418 | 0.4889 | 0.3681 |
| `resid_A_lexicons` | 0.6369 | 0.6455 | 0.5141 | 0.3753 |
| `resid_C_lexical` | 0.6357 | 0.6484 | 0.5055 | 0.3632 |
| `resid_struct` | 0.6280 | 0.6401 | 0.4858 | 0.3733 |
| `placebo_shuffled` | 0.6259 | 0.6371 | 0.4835 | 0.3696 |
| `placebo_samesupport` | 0.6284 | 0.6396 | 0.4822 | 0.3655 |
| `A_alone` | 0.5347 | 0.5448 | 0.3812 | 0.2825 |

逐任务 F1 增量（`resid_A − base`）：

| task | ΔF1 [95% CI] |
|---|---|
| toxicity | +0.0130 [+0.0082, +0.0179] |
| insult | +0.0048 [-0.0014, +0.0110] |
| obscene | +0.0156 [-0.0074, +0.0371] |
| identity_attack | +0.0179 [+0.0020, +0.0343] |

- 四个主任务的 AP 都上升；obscene（+0.040）与 identity_attack（+0.028）的相对增幅最大。
- frame 列在 identity_attack 上有小幅正贡献（AP 0.2985 → 0.3108），在 obscene（0.4761 → 0.4712）和 threat（0.2199 → 0.2113，描述性）上略负。
- threat（描述性）：base 0.2199 → `resid_A` 0.2335；lexicon 0.2176、frame 0.2113。threat 正例只有 224 个，不作裁决。

### 3.4 按评论长度分层（描述性，机制检查）

| 长度三分位（val） | n | 字符长度范围 | toxicity AP base → resid_A（词法对照） | insult AP base → resid_A | obscene AP base → resid_A（词法对照） | identity_attack AP base → resid_A | 含攻击词表的行占比 |
|---|---:|---|---|---|---|---|---:|
| short (<=p33) | 32420 | 2–127 | 0.7490 → 0.7618（0.7517） | 0.7744 → 0.7865 | 0.6117 → 0.6284（0.6206） | 0.3094 → 0.3597 | 0.121 |
| medium | 31950 | 128–326 | 0.7172 → 0.7355（0.7259） | 0.7232 → 0.7411 | 0.4487 → 0.4996（0.4738） | 0.3286 → 0.3564 | 0.220 |
| long (>p66) | 32168 | 327–1971 | 0.5852 → 0.6079（0.6036） | 0.5823 → 0.5994 | 0.3002 → 0.3682（0.3391） | 0.2760 → 0.2791 | 0.375 |

三个长度层都有增量，长评论层最大（toxicity +0.0227；短 +0.0128、中 +0.0183）；词法对照在长评论层接近语义块（0.6036 vs 0.6079）。与「L2 归一化的 TF-IDF 在长评论里稀释了稀有强指示词，残差树用二值出现特征把它补回来」这一解释一致，但本轮没有单独验证。

### 3.5 身份子群敏感性（描述性，annex §6.2）

| subgroup (val rows mentioning the identity vocabulary) | n | toxicity rate | identity_attack rate | tox AP base → resid_A | identity_attack AP base → resid_A | identity_attack FPR base → resid_A | identity_attack FNR base → resid_A |
|---|---:|---:|---:|---|---|---|---|
| `id_religion` | 4622 | 0.1194 | 0.0563 | 0.5683 → 0.5919 | 0.3674 → 0.4019 | 0.0605 → 0.0598 | 0.4692 → 0.4500 |
| `id_race_ethnicity` | 8436 | 0.1290 | 0.0452 | 0.6275 → 0.6463 | 0.3519 → 0.3668 | 0.0557 → 0.0531 | 0.4646 → 0.4619 |
| `id_sexual_orientation` | 802 | 0.2195 | 0.1384 | 0.5822 → 0.5891 | 0.3500 → 0.3741 | 0.1766 → 0.2330 | 0.5045 → 0.3874 |
| `id_gender` | 7164 | 0.1344 | 0.0221 | 0.6534 → 0.6731 | 0.3247 → 0.3210 | 0.0270 → 0.0274 | 0.4494 → 0.4367 |
| `id_immigrant` | 2357 | 0.0772 | 0.0187 | 0.6010 → 0.6296 | 0.3482 → 0.3430 | 0.0212 → 0.0169 | 0.4773 → 0.4773 |
| `id_any` | 18732 | 0.1210 | 0.0330 | 0.6280 → 0.6485 | 0.3210 → 0.3459 | 0.0363 → 0.0379 | 0.5218 → 0.4863 |

- 在提及身份词的 val 行（`id_any`，n=18,732）上，`resid_A` 的 toxicity AP 0.6280 → 0.6485、identity_attack AP 0.3210 → 0.3459，identity_attack 误报率（val 选阈值）0.0363 → 0.0379、漏报率 0.5218 → 0.4863：没有看到「语义块整体放大身份词误报」。
- 性取向子群（n=802，identity_attack 率 13.8%）误报 0.1766 → 0.2330 同时漏报 0.5045 → 0.3874，是阈值在小子群上的移动，属描述性，不构成结论。
- 这些是 val 上的描述性切片，没有配对 bootstrap；子群正例很少，不能当作「偏差已解决」的证据。

### 3.6 词法对照挖到的 top 特征

| feature | target | train support | residual gain |
|---|---|---:|---:|
| `char:damn` | obscene | 610 | 90.22 |
| `ass` | obscene | 261 | 89.91 |
| `char:dam` | obscene | 3220 | 77.06 |
| `char:hit` | obscene | 6714 | 70.11 |
| `char:shit` | toxicity | 244 | 69.57 |
| `char: dam` | obscene | 2153 | 67.74 |
| `char:crap` | obscene | 990 | 65.00 |
| `char: crap` | obscene | 742 | 64.51 |
| `damn` | obscene | 425 | 64.51 |
| `char:idio` | toxicity | 1345 | 63.92 |
| `char: shi` | obscene | 2532 | 57.42 |
| `char:rap` | obscene | 4766 | 56.81 |
| `crap` | obscene | 596 | 56.71 |
| `char: th` | toxicity | 172623 | 56.15 |
| `char: moro` | insult | 360 | 54.96 |
| `char:shit ` | obscene | 129 | 52.62 |
| `char: ass` | obscene | 8396 | 50.33 |
| `char:moron` | insult | 408 | 48.98 |
| `char: da` | obscene | 18866 | 48.57 |
| `char:mn ` | obscene | 989 | 48.16 |

lexical candidates: 99951

词法对照排在最前的是短脏话 / 侮辱词的 char n-gram（`damn`、`ass`、`shit`、`crap`、`idio`、`moron`…），支撑只有几百到几千——与 §3.4 的解释一致：冻结的线性 base 对这些稀有强指示词赋权不足。

---

## 4. 机制分析

1. **增量来自「概念级词表 → 残差树特征」**。31 个 lexicon 列拿到 +0.0174（CI 不含 0），28 个 frame 列 +0.0007（CI 含 0），两者之差 -0.0168。这与 Curlie v2 的机制结论一致（概念级聚合是唯一有贡献的形式），但 Civil Comments 上的量级是 Curlie（+0.0036 macro-F1）的数倍。
2. **「语义」相对「词法」的优势是真实的但有限**。同预算、同样程序、且**对词法对照更有利**（词法对照是在 train OOF 残差上挖掘出来的，语义块没有任何选择）的条件下，语义块仍高出 +0.0092；这部分来自把大量表面形式合并成少数概念列（59 列里 31 列覆盖了 ~500 个词条），残差树在同样列数下拿到更多统计功效。
3. **句式 / 组合 / 上下文谓词在 v1 里没有兑现先验**。先验上最「非加性」的那部分（否定范围、引号 / 转述、身份词 ∧ 攻击词同句、"I will … you"）在残差阶段没有可测贡献：这些行的绝对数量少（每列 0.003%–4% 的行），而且边际上并不比平均更毒（§1.3）。identity_attack 上的小幅正贡献（AP +0.012）是唯一可见的方向。
4. **不是结构捷径**。8 列结构块（大写、感叹、问号、拉长、长度）只值 +0.0021，macro PR-AUC -0.0035；`resid_A − resid_struct` = +0.0160 [+0.0135, +0.0185]。
5. **不是噪声列**。行置换 placebo -0.0028、同支撑随机词 placebo -0.0009，两者 CI 都在 0 以下（对 base 的轻微负向来自残差树在无信息特征上的微小漂移）；`resid_A − placebo_samesupport` = +0.0190 [+0.0165, +0.0215]。

---

## 5. 结论与给 C1 / C4' 的决策依据

**发现期结论：在 Civil Comments 上，a-priori 语义谓词块（59 列）在残差阶段相对冻结的 char+word 线性基线有 +0.018 的 toxicity AP 增量（val，CI [+0.016, +0.021]），超过 annex 的最小意义效应 0.01；它也胜过同预算的挖掘词法对照（+0.009 [+0.007, +0.012]）。增量的机制是概念级词表聚合，不是句式 / 组合 / 上下文谓词。**

按 annex §5 逐条对照（**val 发现期读数，不是裁决**）：

| 判据 | val 读数 | 状态 |
|---|---|---|
| P1：Δtoxicity-AP CI 下界 > 0 且 Δ ≥ max(0.01, 实测 MDE80) | +0.0181，CI 下界 +0.0156，MDE80 0.0035 | 满足 |
| P1 护栏：4 任务 macro-PR-AUC / macro-F1 Δ CI 下界 ≥ −0.01 | +0.0201 / +0.0057 | 满足 |
| P3b 硬门：语义块 − 同预算词法对照 | +0.0092 [+0.0068, +0.0119] | 满足（量级 +0.009） |
| P3c：placebo Δ ≤ 0 | 置换 -0.0028；同支撑随机 -0.0009 | 满足 |
| P4：seeds {42,43,44} ≥2/3 正 + 均值 > 0 | 未跑（残差阶段固定 seed 42） | **未做** |
| test 1 读 | 未读 | **未做**（留给 C4' 冻结后的确认） |

建议：
1. **候选 = `resid_A`（59 列预注册块）**：它是没有经过任何 val 选择的候选，冻结它最干净。`resid_A_lexicons`（31 列）作为敏感性分析同时报出（主指标与 A 实质并列：差 +0.0007，CI 含 0）——**不要**只因为它更小就在 test 上替换 A，那会把一次 val 上的事后选择带进确认。
2. **C4' 冻结前应补**：seeds {42,43,44} 的残差阶段复现；阈值向量与候选哈希；确认阶段用全 train 时按 C2 的披露重做去重。
3. **语义生长方向（若继续）**：证据指向「概念级词表」的扩充 / 合并 / 剪枝（按残差增益与命中集重叠），而不是更多句式谓词；上下文类谓词应先修方向（v1 的否定 / 引号 / 转述 / not-all 规则没有区分作者攻击与引用），再谈增量。

---

## 6. 边界与披露

1. **test 未读、未下载**；全部读数是 train200k 拟合 → dedup val。发现期 val 被反复使用（14 次配对比较、阈值也在 val 上选），winner's curse 由一次性 test 读取吸收。
2. **候选计数**：1 个预注册候选块（59 列）、1 个词法对照、2 个 placebo、4 个消融 / 诊断块（frames、lexicons、struct、A_alone）；语义块内没有按标签做选择，lexicon / frame 的划分是设计时决定的。
3. **词法对照是挖掘的**（train OOF 残差增益），语义块是 a-priori；这一不对称为语义块**不利**（词法对照可以挑到 train 残差上最有效的 59 个 n-gram）。
4. **OOF 强度差**：train 侧 base_margin 来自 3 折 OOF（每折 133k 行拟合），val 侧 base 来自 200k 全样本拟合，OOF base 略弱；按 Curlie v2 §5.5 的同一逻辑，这会低估残差块的上限。
5. **threat 只作描述性**（val 224 正例）；`severe_toxicity`（val 0 正例）与 `sexual_explicit` 没有建模。
6. **身份词偏差**：§3.5 是描述性切片；谓词里的身份词表只表示提及，但 `id_any`（train 支撑 19.9%）等列仍可能被树当作话题信号使用。
7. **未做**：monotone constraints、嵌套选择复现、规则层（稀有精确谓词）、与 `B_emb` 参考线的比较、concat 诊断。
8. **谓词由 agent 凭通用知识写成**，词表难免有遗漏与多义（如 `hell`、`gross`、`white` / `black`）；precision 低不等于无用（残差阶段用的是条件信息），但也意味着单列不能当作判定依据。
9. **内容安全**：报告与 JSON 只含聚合计数与手写合成 anchor，不转载任何评论原文。
10. 本轮为 C2' 的 OOF 准备了备用脚本 `civil_semantic_base.py`；运行时 C2' 的 OOF 文件已在盘，实验用的是 C2' 文件，备用产物未被读取。

---

## 7. 复现与文件

```sh
# 1) 谓词体系自测（anchors；不读数据）
.venv/bin/python -m experiments.campaign2.civil_semantic
# 2) 实验（特征缓存按模块哈希命名；约 11 分钟，其中配对 bootstrap 约 8 分钟）
.venv/bin/python -m experiments.campaign2.civil_semantic_exp
# 3) 本文件的表格 + 身份子群 + 长度分层
.venv/bin/python -m experiments.campaign2.civil_semantic_report
# （可选）C2' OOF 不在盘时的备用 3 折 OOF
.venv/bin/python -m experiments.campaign2.civil_semantic_base
```

| 文件 | 内容 |
|---|---|
| `experiments/campaign2/civil_semantic.py` | 谓词体系 v1：词表 / 句式正则 / 组合规则、`PREDICATE_META`、`semantic_features`、`structural_features`、`predicate_stats`、anchors 自测、模块哈希 |
| `experiments/campaign2/civil_semantic_exp.py` | 残差阶段、消融、同预算词法对照、两个 placebo、配对 bootstrap、结果 JSON |
| `experiments/campaign2/civil_semantic_report.py` | 本文件的表格、身份子群敏感性、长度分层 |
| `experiments/campaign2/civil_semantic_base.py` | C2' OOF 缺失时的 3 折备用 OOF（本次未使用） |
| `results/campaign2/civil_semantic_v1.json` | 全部模型指标、14 组配对增量、谓词统计、词法对照与同支撑随机的特征清单、运行时间 |
| `results/campaign2/civil_semantic_v1_predicates.md` | 59 个谓词的 id / 目标 / 定义 / matcher / 支撑 / precision / lift |
| `results/campaign2/civil_semantic_v1_subgroups.json`、`civil_semantic_v1_length.json` | §3.5、§3.4 的描述性切片 |
| `results/campaign2/civil_semantic_v1.log` | 运行日志（662 s） |

**边界声明**：test 文件从未下载或读取；未修改 C4 harness、PROTOCOL 或 annex；未触碰 C2 / C2' 的脚本与冻结文件。所有读数均来自 train200k + dedup validation；任何「显著」宣称须等待 C4' 按 annex 的 pristine test 单次读取与配对 bootstrap 裁决。
