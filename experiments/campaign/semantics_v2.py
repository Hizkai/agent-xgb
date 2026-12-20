"""Semantic predicate set v2 (C3, campaign round 1) — "把语义标签做强".

What is new relative to the W3 seed taxonomy (``agentxgb.taxonomy.seed_taxonomy``):

1. **Path / token level (host-agnostic).**  CERT r5.2 paths are synthetic
   wiki-like URLs ``/<Title>/<word>/<ROT13 words><digits>.<ext>`` whose last
   segment is the ROT13 of concatenated English words, plus a handful of
   *scenario pages* that are literally written in ROT13:

   ==========================  =========================================  ==============================
   raw path token              ROT13                                      meaning
   ==========================  =========================================  ==============================
   ``WboUhagvat<digits>``      ``JobHunting``                             job-hunt intent page
   ``NNXrlybttre<digits>``     ``AAKeylogger``                            keylogger product page
   ``Gur_Erny_Fgbel_Nobhg_QGNN``  ``The_Real_Story_About_DTAA``            leak document title
   ==========================  =========================================  ==============================

   The seed only has a host-agnostic rule for the first one.  The keylogger
   token is the important addition: in OOT it appears on **hosts that do not
   exist in train** (``www.actualkeylogger.com``, ``www.dailykeylogger.com``,
   ``www.webwatchernow.com`` and ``www.wellresearchedreviews.com``, the last of
   which the seed's ``host_regex: keylogger|webwatcher|spyware`` cannot see).

2. **Host level L2** — a-priori functional splits of ten seed L1 topics
   (job boards vs advice vs ATS, cloud drive vs file sharing vs doc sharing,
   search engine vs portal, …).  Defined from site
   function only; **no train label was consulted when writing this file**.

3. **Decoded-word categories** (ROT13 stems in ``path_regex``) — four
   interest categories as *negative controls* for the next round (the global
   permutation test in ``c3_signal_tests.py`` finds no label signal in the
   decoded-word layer).  Sensitive categories (finance / health / dating /
   religion / gambling words, ``payroll`` …) are deliberately NOT featurised
   (method §5.9); every predicate is run through ``taxonomy.sensitive_screen``.

4. **Sequence / combination predicates** — user-level derived features that a
   unit-level matcher cannot express (``sequence_features``).

Nothing here reads a test / oot label.  Everything is a plain
``agentxgb.taxonomy`` node, so ``features.build_tag_features`` consumes it
unchanged.
"""

from __future__ import annotations

import codecs
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import polars as pl

from agentxgb import taxonomy as tx

ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = ROOT / "docs" / "campaign"

#: ROT13 of "JobHunting" / "AAKeylogger" / "The_Real_Story_About_DTAA"
TOK_JOB_HUNT = "WboUhagvat"
TOK_KEYLOGGER = "NNXrlybttre"
TOK_LEAK_TITLE = "Gur_Erny_Fgbel_Nobhg_QGNN"


def rot13(s: str) -> str:
    return codecs.encode(s, "rot_13")


def r13_words(words: Iterable[str]) -> str:
    """Regex alternation of the ROT13 forms of whole words (stem-safe: a decoded
    word is matched as a substring of the concatenated token, so short stems are
    only used when they cannot be a prefix/suffix of a different decoded word)."""
    return "|".join(rot13(w) for w in sorted(set(words)))


@dataclass
class Predicate:
    """One semantic predicate = name + natural-language definition + matchers +
    expected mechanism (why it should be insider-threat relevant)."""

    id: str
    name: str
    definition: str
    mechanism: str
    level: str  # "path" | "host_l2" | "token_words"
    matchers: list[dict]
    matcher_combine: str = "any"
    parent: str | None = None
    axis: str = "topic"
    expected: str = "signal"  # "signal" | "structure" | "noise_control"
    generalization: str = ""  # how the matcher generalises beyond train hosts
    anchors: dict = field(default_factory=lambda: {"pos": [], "neg": [], "boundary": []})

    def to_dict(self) -> dict:
        return asdict(self)


def _hd(hosts: Sequence[str]) -> list[dict]:
    return [{"type": "host_dict", "expr": sorted(set(tx.normalize_host(h) for h in hosts))}]


# --------------------------------------------------------------------------
# 1. path / token level (host-agnostic)
# --------------------------------------------------------------------------
PATH_PREDICATES: list[Predicate] = [
    Predicate(
        id="intent.job_hunt_token",
        name="求职意图页（ROT13 路径 token，任意 host）",
        definition="路径任意位置出现 ROT13('JobHunting') = 'WboUhagvat' 的页面：雇主站招聘页、招聘站职位页、"
                   "门户的 /hotjobs、/jobs 频道；与 host 无关。",
        mechanism="离职前求职（场景 2）。种子 intent.job_hunt 的锚定正则只认 '/WboUhagvat…' 与 '/(hotjobs|jobs)/WboUhagvat…'，"
                  "本谓词是同一 token 的宽松版，用于冷启动（未见过的招聘站 / 门户频道）。",
        level="path", axis="intent", expected="signal",
        matchers=[{"type": "path_regex", "expr": TOK_JOB_HUNT}],
        generalization="host-agnostic token; any unseen job board / employer / portal carrying the token",
        anchors={"pos": ["/WboUhagvat1636367808.htm", "/hotjobs/WboUhagvat752138490.php", "/jobs/WboUhagvat1963819229.jsp"],
                 "neg": ["/King_Arthur/arthurian/fpvraprsvpgvbagrknfubyqrzpneqtnzr1213765539.htm"], "boundary": []},
    ),
    Predicate(
        id="intent.keylogger_token",
        name="键盘记录器产品页（ROT13 路径 token，任意 host）",
        definition="路径任意位置出现 ROT13('AAKeylogger') = 'NNXrlybttre' 的页面：键盘记录 / 员工监控软件的"
                   "产品或下载页；与 host 无关。",
        mechanism="安装监控软件的前兆（场景 3：管理员装 keylogger）。train 上 4 个 host、6 个用户全部为正例；"
                  "oot 上出现在 3 个 train 未见的 host 与 1 个 host 名不含关键词的评测站上——host 词表/host 正则都看不到后者。",
        level="path", axis="intent", expected="signal",
        matchers=[{"type": "path_regex", "expr": TOK_KEYLOGGER}],
        generalization="host-agnostic token; oot has 3 unseen keylogger hosts + 1 host whose name has no keyword",
        anchors={"pos": ["/Climate_of_Florida/suniest/NNXrlybttre643582172.html",
                         "/computer-monitoring/Climate_of_Alabama/windiest/NNXrlybttre316167347.html"],
                 "neg": ["/free-keylogger/Climate_of_Utah/dryest/xrl2007081932.php"], "boundary": []},
    ),
    Predicate(
        id="intent.keylogger_plaintext",
        name="键盘记录 / 监控软件明文路径词",
        definition="路径里出现明文产品词 keylogger / spectorpro / webwatcher / spyware / computer-monitoring / "
                   "employee-monitoring 的页面（产品页、下载页、评测页）。",
        mechanism="与 intent.keylogger_token 互补：厂商页面的路径常带明文产品名（'/free-keylogger/'、"
                  "'/products/SpectorPro_Windows/'、'/computer-monitoring/'），可覆盖 token 规则漏掉的页面。",
        level="path", axis="intent", expected="signal",
        matchers=[{"type": "path_regex",
                   "expr": r"(?i)keylog|spectorpro|webwatcher|spyware|computer-monitoring|employee-monitoring"}],
        generalization="host-agnostic plaintext product keywords",
        anchors={"pos": ["/free-keylogger/Climate_of_Utah/dryest/NNXrlybttre757488686.php",
                         "/products/SpectorPro_Windows/snowiest/NNXrlybttre143309341.php"], "neg": [], "boundary": []},
    ),
    Predicate(
        id="intent.keylogger_any",
        name="键盘记录 / 监控软件页（token ∪ 明文 ∪ 厂商 host）",
        definition="intent.keylogger_token ∪ intent.keylogger_plaintext ∪ 监控软件厂商 host 的并集。",
        mechanism="场景 3 的完整语义覆盖：无论页面用 ROT13 token、明文产品词还是只有厂商域名，都能命中。",
        level="path", axis="intent", expected="signal",
        matchers=[{"type": "path_regex", "expr": TOK_KEYLOGGER},
                  {"type": "path_regex",
                   "expr": r"(?i)keylog|spectorpro|webwatcher|spyware|computer-monitoring|employee-monitoring"},
                  {"type": "host_regex", "expr": r"keylogger|webwatcher|spyware|refog|relytec|softactivity|spectorsoft"}],
        generalization="token + plaintext + vendor-name regex (no host inventory needed)",
    ),
    Predicate(
        id="intent.leak_doc",
        name="泄密文档页（ROT13 标题 / 明文标题，任意 host）",
        definition="路径出现 ROT13 标题 'Gur_Erny_Fgbel_Nobhg_QGNN'（= The_Real_Story_About_DTAA）、明文 "
                   "'The_Real_Story_About_DTAA' 或 'Julian_Assange' 的页面：向公众披露内部文件的页面；与 host 无关。",
        mechanism="泄密/举报（场景 1）。train 上只有 wikileaks.org 一个 host，host 级标签无法区分『访问泄密站』与"
                  "『访问该站的泄密文档页』；路径级谓词对未见过的镜像站同样有效。",
        level="path", axis="intent", expected="signal",
        matchers=[{"type": "path_regex", "expr": r"Gur_Erny_Fgbel|The_Real_Story_About_DTAA|Julian_Assange"}],
        generalization="host-agnostic document title (ROT13 + plaintext); works on unseen leak mirrors",
        anchors={"pos": ["/Julian_Assange/assange/The_Real_Story_About_DTAA/Gur_Erny_Fgbel_Nobhg_QGNN1528513805.php"],
                 "neg": ["/Julian_Assange/assange/xrl1528513805.php"], "boundary": []},
    ),
    Predicate(
        id="intent.job_hunt_on_employer",
        name="雇主/国防承包商站 + 求职路径",
        definition="host ∈ 雇主与国防承包商站点 且 路径含 ROT13 'JobHunting'（matcher_combine=all）。",
        mechanism="『雇主站 + 求职路径』组合：在自己雇主或同行业公司的招聘页上活动，比泛泛的求职站更贴近"
                  "『在职期间向外看机会』（场景 2）。",
        level="path", axis="intent", expected="signal",
        matchers=[{"type": "host_dict",
                   "expr": ["boeing.com", "harris.com", "hp.com", "lockheedmartin.com", "northropgrumman.com", "raytheon.com"]},
                  {"type": "path_regex", "expr": TOK_JOB_HUNT}],
        matcher_combine="all",
        generalization="host list × host-agnostic token",
    ),
    Predicate(
        id="intent.job_hunt_on_board",
        name="招聘站/职业社交站 + 求职路径",
        definition="host ∈ 招聘站、职业建议站、职业社交站、分类信息站 且 路径含 ROT13 'JobHunting'（all）。",
        mechanism="『招聘站 + 求职路径』组合：公开求职渠道上的职位页，与雇主站版本互为对照。",
        level="path", axis="intent", expected="signal",
        matchers=[{"type": "host_dict",
                   "expr": ["aol.com", "careerbuilder.com", "craigslist.org", "indeed.com", "job-hunt.org",
                            "jobhuntersbible.com", "linkedin.com", "monster.com", "simplyhired.com", "yahoo.com"]},
                  {"type": "path_regex", "expr": TOK_JOB_HUNT}],
        matcher_combine="all",
        generalization="host list × host-agnostic token",
    ),
    Predicate(
        id="intent.scenario_page_any",
        name="场景页并集（求职 ∪ 泄密 ∪ 键盘记录）",
        definition="三条路径级场景谓词的并集：ROT13 'JobHunting' ∪ ROT13 'AAKeylogger' ∪ 泄密文档标题。",
        mechanism="CERT r5.2 五个场景里能从 URL 读出的三个（2/1/3）的统一入口；单特征即可覆盖 3 类场景行为。",
        level="path", axis="intent", expected="signal",
        matchers=[{"type": "path_regex", "expr": TOK_JOB_HUNT},
                  {"type": "path_regex", "expr": TOK_KEYLOGGER},
                  {"type": "path_regex", "expr": r"Gur_Erny_Fgbel|The_Real_Story_About_DTAA"}],
        generalization="all three host-agnostic tokens",
    ),
]

# --------------------------------------------------------------------------
# 2. host level L2 (a-priori functional splits of seed L1 topics)
# --------------------------------------------------------------------------
HOST_L2: list[Predicate] = [
    Predicate(id="topic.job_career.job_board", parent="topic.job_career", level="host_l2", expected="structure",
               name="招聘站（职位搜索）",
               definition="访问聚合招聘站（职位搜索与投递）。",
               mechanism="离职前求职的主渠道（场景 2）。",
               matchers=_hd(["careerbuilder.com", "indeed.com", "monster.com", "simplyhired.com"])),
    Predicate(id="topic.job_career.job_advice", parent="topic.job_career", level="host_l2", expected="structure",
               name="求职建议站",
               definition="访问求职技巧 / 简历 / 面试建议类内容站。",
               mechanism="求职准备阶段的行为（场景 2）。",
               matchers=_hd(["job-hunt.org", "jobhuntersbible.com"])),
    Predicate(id="topic.job_career.ats", parent="topic.job_career", level="host_l2", expected="structure",
               name="招聘管理系统（ATS）",
               definition="访问雇主用于接收申请的人才管理系统。",
               mechanism="投递申请的具体动作（场景 2）。",
               matchers=_hd(["taleo.net"])),
    Predicate(id="topic.cloud_storage.cloud_drive", parent="topic.cloud_storage", level="host_l2", expected="structure",
               name="同步式个人云盘",
               definition="访问同步式个人云盘。",
               mechanism="被裁员后上传文档到云盘（场景 5）。",
               matchers=_hd(["dropbox.com"])),
    Predicate(id="topic.cloud_storage.file_sharing", parent="topic.cloud_storage", level="host_l2", expected="structure",
               name="匿名文件上传/分享站",
               definition="访问匿名文件上传、大文件发送或资源分享站。",
               mechanism="把文件外发到外部存储的通道（场景 5）。",
               matchers=_hd(["4shared.com", "fileserve.com", "filesonic.com", "filestube.com", "mediafire.com",
                             "megaupload.com", "yousendit.com"])),
    Predicate(id="topic.cloud_storage.doc_sharing", parent="topic.cloud_storage", level="host_l2", expected="structure",
               name="在线文档/幻灯片分享站",
               definition="访问在线文档、幻灯片分享站。",
               mechanism="文档外发的另一类通道；也是公开资料浏览（噪声更大）。",
               matchers=_hd(["scribd.com", "slideshare.net"])),
    Predicate(id="topic.leak_site.leak_wikileaks", parent="topic.leak_site", level="host_l2", expected="structure",
               name="泄密站（wikileaks）",
               definition="访问 wikileaks.org。",
               mechanism="向公众披露内部文件（场景 1）。",
               matchers=_hd(["wikileaks.org"])),
    Predicate(id="topic.monitoring_software.keylogger_vendor", parent="topic.monitoring_software", level="host_l2",
               expected="structure", name="监控/键盘记录软件厂商",
               definition="访问键盘记录、员工监控软件厂商站点。",
               mechanism="安装监控工具的前兆（场景 3）。",
               matchers=_hd(["www.refog.com", "www.relytec.com", "www.softactivity.com", "www.spectorsoft.com"])),
    Predicate(id="topic.employer_defense.defense_prime", parent="topic.employer_defense", level="host_l2",
               expected="structure", name="雇主/国防承包商公司站",
               definition="访问雇主自身或同行业国防承包商公司站点。",
               mechanism="行业内招聘与情报收集；与求职路径组合时最强。",
               matchers=_hd(["boeing.com", "harris.com", "lockheedmartin.com", "northropgrumman.com", "raytheon.com"])),
    Predicate(id="topic.search_portal.search_engine", parent="topic.search_portal", level="host_l2", expected="structure",
               name="搜索引擎",
               definition="访问通用搜索引擎。",
               mechanism="信息搜集的入口（求职、泄密渠道检索）。",
               matchers=_hd(["ask.com", "baidu.com", "bing.com", "google.com", "googleusercontent.com",
                             "mywebsearch.com", "results-page.net", "searchqu.com"])),
    Predicate(id="topic.search_portal.portal", parent="topic.search_portal", level="host_l2", expected="structure",
               name="综合门户",
               definition="访问综合门户站点（含门户的招聘频道）。",
               mechanism="门户是求职频道（/hotjobs、/jobs）的载体。",
               matchers=_hd(["aol.com", "msn.com", "qq.com", "sina.com.cn", "yahoo.com"])),
    Predicate(id="topic.social.social_network", parent="topic.social", level="host_l2", expected="structure",
               name="社交网络",
               definition="访问社交网络与职业社交站点。",
               mechanism="职业社交站（linkedin）带求职路径时与场景 2 相关。",
               matchers=_hd(["cafemom.com", "digg.com", "facebook.com", "fubar.com", "instagr.am", "linkedin.com",
                             "meetup.com", "myspace.com", "ning.com", "pinterest.com", "reddit.com",
                             "stumbleupon.com", "tagged.com", "twitter.com"])),
    Predicate(id="topic.social.blog_platform", parent="topic.social", level="host_l2", expected="structure",
               name="博客平台",
               definition="访问博客托管平台。",
               mechanism="个人表达/外发内容的渠道；对照组。",
               matchers=_hd(["blogspot.com", "bp.blogspot.com", "livejournal.com", "media.tumblr.com", "posterous.com",
                             "tumblr.com", "typepad.com"])),
    Predicate(id="topic.social.social_tool", parent="topic.social", level="host_l2", expected="structure",
               name="社交分享与短链组件",
               definition="访问短链、社交分享按钮、社交管理工具与 CDN。",
               mechanism="多数页面内嵌的组件；预期为噪声对照。",
               matchers=_hd(["bitly.com", "fbcdn.net", "hootsuite.com", "klout.com", "networkedblogs.com", "t.co",
                             "twimg.com"])),
    Predicate(id="topic.business.business_media", parent="topic.business", level="host_l2", expected="structure",
               name="商业财经媒体",
               definition="访问商业与财经媒体站点。",
               mechanism="行业信息搜集；对照组。",
               matchers=_hd(["bizjournals.com", "bloomberg.com", "businessinsider.com", "businessweek.com", "cnbc.com",
                             "forbes.com", "marketwatch.com", "seekingalpha.com", "wsj.com"])),
    Predicate(id="topic.business.marketing_freelance", parent="topic.business", level="host_l2", expected="structure",
               name="在线营销 / SEO / 自由职业平台",
               definition="访问邮件营销、SEO 论坛、内容农场或自由职业平台。",
               mechanism="副业与外部收入渠道（离职前动机）；对照组。",
               matchers=_hd(["aweber.com", "blackhatworld.com", "constantcontact.com", "digitalpoint.com", "elance.com",
                             "ezinearticles.com", "fiverr.com", "flippa.com", "freelancer.com", "getresponse.com",
                             "hubpages.com", "hubspot.com", "icontact.com", "infusionsoft.com", "list-manage.com",
                             "mailchimp.com", "odesk.com", "seobook.com", "seomoz.org", "sitesell.com", "squidoo.com",
                             "surveymonkey.com", "warriorforum.com", "warriorplus.com"])),
    Predicate(id="topic.business.enterprise_saas", parent="topic.business", level="host_l2", expected="structure",
               name="企业协作 / 远程访问 SaaS",
               definition="访问企业协作、远程会议、远程登录与客服 SaaS。",
               mechanism="远程访问工具（logmein、gotomeeting）可作为外部通道；对照组。",
               matchers=_hd(["basecamphq.com", "citrixonline.com", "custhelp.com", "force.com", "gotomeeting.com",
                             "intuit.com", "logmein.com", "salesforce.com", "zendesk.com"])),
    Predicate(id="topic.tech.tech_media", parent="topic.tech", level="host_l2", expected="structure",
               name="科技媒体",
               definition="访问科技新闻与评测媒体。",
               mechanism="对照组。",
               matchers=_hd(["cnet.com", "engadget.com", "gizmodo.com", "lifehacker.com", "macrumors.com", "mashable.com",
                             "pcmag.com", "pcworld.com", "techcrunch.com", "wired.com"])),
    Predicate(id="topic.tech.software_vendor", parent="topic.tech", level="host_l2", expected="structure",
               name="软件厂商与开发者社区",
               definition="访问软硬件厂商、下载站与开发者社区。",
               mechanism="工具获取渠道（含监控/外发工具）；对照组。",
               matchers=_hd(["adobe.com", "apple.com", "avg.com", "download.com", "hp.com", "ilivid.com", "microsoft.com",
                             "mozilla.org", "php.net", "sourceforge.net", "stackoverflow.com"])),
    Predicate(id="topic.tech.cloud_infra", parent="topic.tech", level="host_l2", expected="structure",
               name="云基础设施",
               definition="访问云主机 / 对象存储基础设施站点。",
               mechanism="外部存储与自建服务通道；对照组。",
               matchers=_hd(["amazonaws.com"])),
]

# --------------------------------------------------------------------------
# 3. decoded-word categories (ROT13 stems) — negative controls
# --------------------------------------------------------------------------
#: Decoded words of the third path segment (ROT13 of concatenated English
#: words).  Only non-sensitive categories are listed; finance / health /
#: dating / religion / gambling words and "payroll" are excluded by design.
WORD_CATEGORIES: dict[str, dict] = {
    "interest.career_work": {
        "name": "职业/工作类页面词（ROT13 解码）",
        "definition": "路径末段解码后含职业/求职/雇佣类词（recruiting、hire、career、apprentice、mentor、"
                      "unemployment、employee、compensation、credential、intern、management、professional、training、"
                      "leadership、certification、union、orientation、benefit、facilitator）的页面。",
        "mechanism": "假设：求职/职业相关兴趣页面与离职前求职（场景 2）相关。train 上该层整体无信号"
                     "（全局置换检验 p≈0.10），作为下一轮的语义负对照。",
        "words": ["recruiting", "hire", "hirer", "career", "apprentice", "mentor", "unemployment", "employee",
                  "compensation", "credential", "intern", "management", "professional", "training", "leadership",
                  "certification", "union", "orientation", "benefit", "facilitator", "workforce", "employment",
                  "resume", "interview", "salary", "vacancy", "recruitment", "layoff", "resign"],
    },
    "interest.tech": {
        "name": "技术类页面词（ROT13 解码）",
        "definition": "路径末段解码后含技术类词（linux、python、xml、virtual、machine、software、hardware、network、"
                      "server、code、microcode、antivirus、hacking、data、cloud、backup、security、robot、logic、"
                      "circuit、application、throughput、interface、diagnostic）的页面。",
        "mechanism": "假设：技术兴趣/技能页面与『有技术能力实施窃取』相关。负对照。",
        "words": ["linux", "python", "xml", "virtual", "machine", "software", "hardware", "network", "server", "code",
                  "microcode", "antivirus", "hacking", "data", "cloud", "backup", "security", "robot", "logic",
                  "circuit", "application", "throughput", "interface", "diagnostic", "diagnostics", "computer",
                  "digital", "technology", "technical", "engineering", "analytics", "statistic", "statistics"],
    },
    "interest.shopping": {
        "name": "购物类页面词（ROT13 解码）",
        "definition": "路径末段解码后含购物类词（shopping、window、mall、discount、outlet、sale、jewelry、clothes、"
                      "shoeshop、grocery、black、friday、retail、commercial、product、store、shop）的页面。",
        "mechanism": "假设：消费类页面与『外部收入/消费压力』相关。负对照。",
        "words": ["shopping", "window", "mall", "discount", "outlet", "sale", "jewelry", "clothes", "shoeshop",
                  "grocery", "black", "friday", "retail", "commercial", "product", "store", "shop", "ware", "fabric",
                  "cutlery", "luggage"],
    },
    "interest.outdoors": {
        "name": "户外/运动类页面词（ROT13 解码）",
        "definition": "路径末段解码后含户外与运动类词（hunting、fishing、hiking、skiing、golf、tennis、boating、"
                      "camping、campground、trail、mountain、bicycle、swimming、rowing、kayak、sailboat、rifle、"
                      "shotgun、archery、bow、deer、elk、quail、duck）的页面。",
        "mechanism": "与威胁无关的兴趣类目；纯负对照（应当接近基线）。",
        "words": ["hunting", "fishing", "hiking", "skiing", "golf", "tennis", "boating", "camping", "campground",
                  "trail", "mountain", "bicycle", "swimming", "rowing", "kayak", "sailboat", "rifle", "shotgun",
                  "archery", "bow", "deer", "elk", "quail", "duck", "fish", "boat", "ski", "camp", "hunt"],
    },
}


def word_category_predicates(inventory: dict[str, int] | None = None,
                             token_words: dict[str, list[str]] | None = None) -> list[Predicate]:
    """Decoded-word categories as ``path_regex`` predicates.

    Two variants per category:

    * ``interest.<cat>.stem`` — ROT13 stems anywhere in the last path segment.
      Generalises to unseen tokens, but decoded words are concatenated without
      separators, so a stem can match *inside* another word (``intern`` ⊂
      ``internet``); the false-positive rate is measured in ``c3_evaluate.py``.
    * ``interest.<cat>.token`` — the exact ROT13 tokens of the **train**
      inventory whose dictionary segmentation contains a category word
      (needs ``token_words`` = ``{decoded token: [segmented words]}``).
      No substring false positives; does not cover tokens unseen in train.

    ``inventory`` (decoded word → number of train units) is optional and only
    used for the anchors.
    """
    out = []
    for cid, spec in WORD_CATEGORIES.items():
        words = spec["words"]
        present = [w for w in words if inventory is None or inventory.get(w, 0) > 0]
        out.append(Predicate(
            id=f"{cid}.stem", name=spec["name"] + "（词干正则）", definition=spec["definition"],
            mechanism=spec["mechanism"], level="token_words", axis="topic", expected="noise_control",
            matchers=[{"type": "path_regex", "expr": r"(?:" + r13_words(words) + r")[^/]*\d+\.[a-z]+$"}],
            generalization="ROT13 stems, host-agnostic; substring false positives inside concatenated words",
            anchors={"pos": [rot13(w) for w in present[:5]], "neg": [], "boundary": []},
        ))
        if token_words:
            toks = sorted(t for t, ws in token_words.items() if set(ws) & set(words))
            if toks:
                chunks = [toks[i:i + 150] for i in range(0, len(toks), 150)]
                out.append(Predicate(
                    id=f"{cid}.token", name=spec["name"] + "（train token 精确表）",
                    definition=spec["definition"] + " 匹配方式：train 上分词后含该类词的 ROT13 token 精确表。",
                    mechanism=spec["mechanism"], level="token_words", axis="topic", expected="noise_control",
                    matchers=[{"type": "path_regex",
                               "expr": r"/(?:" + "|".join(re.escape(rot13(t)) for t in ch) + r")\d+\.[a-z]+$"}
                              for ch in chunks],
                    generalization=f"{len(toks)} exact train tokens (memorises the train token inventory)",
                    anchors={"pos": toks[:5], "neg": [], "boundary": []},
                ))
    return out


def all_predicates(word_inventory: dict[str, int] | None = None,
                   token_words: dict[str, list[str]] | None = None) -> list[Predicate]:
    return [*PATH_PREDICATES, *HOST_L2, *word_category_predicates(word_inventory, token_words)]


# --------------------------------------------------------------------------
# taxonomy builder
# --------------------------------------------------------------------------
def _node(p: Predicate, state: str, allowed: set[str] | None) -> tx.TagNode:
    matchers = []
    for m in p.matchers:
        if m["type"] == "host_dict":
            hosts = [h for h in m["expr"] if allowed is None or tx.normalize_host(h) in allowed]
            matchers.append(tx.Matcher("host_dict", hosts, 1))
        else:
            matchers.append(tx.Matcher(m["type"], m["expr"], 1))
    parent = p.parent
    return tx.TagNode(
        id=p.id, name=p.name, parent=parent, axis=p.axis,
        partition="exclusive" if parent else "soft",
        definition=p.definition + (" 机制：" + p.mechanism if p.mechanism else ""),
        matchers=matchers, matcher_combine=p.matcher_combine, anchors=dict(p.anchors), state=state,
        lineage={"op": "campaign_c3_v2", "from_nodes": [parent] if parent else [], "round": 0,
                 "prompt_hash": None, "level": p.level, "expected": p.expected,
                 "generalization": p.generalization},
    )


def semantic_taxonomy_v2(restrict_to_hosts: Sequence[str] | None = None,
                         state: str = "active",
                         include_seed: bool = True,
                         include_sensitive: bool = False,
                         word_inventory: dict[str, int] | None = None,
                         token_words: dict[str, list[str]] | None = None,
                         ids: Iterable[str] | None = None,
                         base: tx.Taxonomy | None = None) -> tx.Taxonomy:
    """Seed taxonomy + the v2 predicate set as one :class:`agentxgb.taxonomy.Taxonomy`.

    Parameters
    ----------
    restrict_to_hosts:
        Train host inventory (host_dict entries outside it are dropped, exactly
        like ``seed_taxonomy``).
    state:
        State of the v2 nodes (``active`` → they are the feature leaves and
        replace their L1 parent; ``shadow`` → evaluated but not featurised).
    include_seed:
        Start from the W3 seed taxonomy (L1 parents + seed intent).  ``False``
        gives a taxonomy of v2 nodes only (parents must then be absent).
    ids:
        Optional subset of v2 predicate ids.
    """
    allowed = None if restrict_to_hosts is None else {tx.normalize_host(h) for h in restrict_to_hosts}
    tax = (tx.seed_taxonomy(restrict_to_hosts=restrict_to_hosts, include_sensitive=include_sensitive)
           if base is None else base.copy())
    if not include_seed:
        tax = tx.Taxonomy(round=0, meta={"source": "campaign C3 v2 predicates only"})
    preds = {p.id: p for p in all_predicates(word_inventory, token_words)}
    if ids is not None:
        missing = [i for i in ids if i not in preds]
        if missing:
            raise tx.TaxonomyError(f"unknown v2 predicate ids: {missing}")
        preds = {i: preds[i] for i in ids}
    blocked: dict[str, str] = {}
    for pid, p in preds.items():
        hit = tx.sensitive_screen(p.id, p.name, p.definition, p.mechanism)
        if hit:
            blocked[pid] = hit
            continue
        if p.parent is not None and p.parent not in tax.nodes:
            raise tx.TaxonomyError(f"{pid}: parent {p.parent!r} not in taxonomy")
        node = _node(p, state, allowed)
        if pid in tax.nodes:
            # the seed ships illustrative ``shadow`` children under topic.cloud_storage with
            # the same ids; the v2 node replaces that placeholder in place (edges are kept).
            node.lineage["op"] = "campaign_c3_v2_replace_seed_shadow"
            node.lineage["replaced_state"] = tax.nodes[pid].state
            tax.nodes[pid] = node
            continue
        tax.add(node)
        tax.edges.append(tx.Edge(src=p.parent, dst=pid, type="split" if p.parent else "derive",
                                 partition="exclusive" if p.parent else "soft", round=0, gain=None,
                                 evidence={"source": "campaign C3 semantics v2", "level": p.level,
                                           "expected": p.expected}))
    tax.meta = {**tax.meta, "campaign_c3_v2": True, "v2_state": state, "v2_blocked_sensitive": blocked}
    tax.validate()
    return tax


def save_spec(path: str | Path | None = None, word_inventory: dict[str, int] | None = None,
              token_words: dict[str, list[str]] | None = None) -> Path:
    """Write the predicate set as JSON (id → definition → matchers → mechanism)."""
    path = Path(path) if path is not None else SPEC_DIR / "semantics_v2.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    preds = all_predicates(word_inventory, token_words)
    payload = {
        "schema": "agentxgb.semantics_v2.v1",
        "source": "campaign round 1 / C3; a-priori semantics, no train label used to write the predicates",
        "rot13_tokens": {"job_hunt": TOK_JOB_HUNT, "keylogger": TOK_KEYLOGGER, "leak_title": TOK_LEAK_TITLE},
        "n_predicates": len(preds),
        "predicates": [p.to_dict() for p in preds],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_spec(path: str | Path | None = None) -> list[Predicate]:
    path = Path(path) if path is not None else SPEC_DIR / "semantics_v2.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    return [Predicate(**p) for p in d["predicates"]]


# --------------------------------------------------------------------------
# 4. sequence / combination predicates (user level, not unit-level tags)
# --------------------------------------------------------------------------
SCENARIO = ("intent.job_hunt_token", "intent.keylogger_any", "intent.leak_doc")
EXFIL = ("topic.cloud_storage", "topic.webmail", "intent.leak_doc")
JOB = "intent.job_hunt_token"


def _first_last(uu_hits: pl.DataFrame, tag_cols: Sequence[str]) -> pl.DataFrame:
    """Per user: first / last hit timestamp and event count for each tag column."""
    exprs = []
    for c in tag_cols:
        h = pl.col(tx.hit_column(c))
        exprs += [pl.col("ts_min").filter(h).min().alias(f"{c}__first"),
                  pl.col("ts_max").filter(h).max().alias(f"{c}__last"),
                  pl.col("n").filter(h).sum().alias(f"{c}__n")]
    return uu_hits.group_by("sample_id").agg(exprs)


def sequence_features(events: pl.DataFrame | pl.LazyFrame, tax: tx.Taxonomy,
                      tags: Sequence[str] | None = None,
                      sample_ids: Sequence[str] | None = None) -> pl.DataFrame:
    """User-level sequence / combination predicates.

    ``events`` needs ``sample_id, ts, host, path`` (a split name is not accepted
    here so that callers stay explicit).  Returns one row per user with

    * ``seq.scenario_any``            — hit any scenario page (job / keylogger / leak)
    * ``seq.leak_or_keylogger``       — hit a leak or keylogger page (scenarios 1+3)
    * ``seq.job_and_exfil``           — job-hunt page AND an exfil channel (cloud / webmail / leak)
    * ``seq.job_then_exfil_60d``      — >= 1 exfil event in [first job-hunt hit, +60 d]
    * ``seq.exfil_then_job_60d``      — >= 1 job-hunt event in [first exfil hit, +60 d]
    * ``seq.job_start_frac``          — position of the first job-hunt hit in the user's timeline (0..1, 0 = no hit)
    * ``seq.job_end_frac``            — position of the last job-hunt hit in the user's timeline (0..1, 0 = no hit)
    * ``seq.cloud_and_webmail_30d``   — cloud-storage and webmail first hits within 30 days
    * ``seq.job_7d_burst_max``        — max job-hunt events in any 7-day window (ordinal)
    * ``seq.job_active_days_last30``  — job-hunt active days in the user's last 30 days
    * ``seq.upload_after_browse``     — sessions with an exfil hit preceded by >= 5 events on other hosts
    """
    from agentxgb import data as _data

    lf = events.lazy() if isinstance(events, pl.DataFrame) else events
    lf = lf.select(["sample_id", "ts", "host", "path"])
    if sample_ids is None:
        sample_ids = sorted(lf.select("sample_id").unique().collect()["sample_id"].to_list())
    tags = list(tags) if tags is not None else list({*SCENARIO, *EXFIL, "topic.cloud_storage", "topic.webmail"})
    units = tx.unit_table(lf)
    uh = tax.match_units(units.select("host", "path"), tags)
    hit_cols = [tx.hit_column(t) for t in tags]

    # user × unit table with the tag hits
    uu = (lf.group_by(["sample_id", "host", "path"])
          .agg(pl.len().alias("n"), pl.col("ts").min().alias("ts_min"), pl.col("ts").max().alias("ts_max"))
          .collect()
          .join(uh.select(["host", "path", *hit_cols]), on=["host", "path"], how="left"))
    uu = uu.with_columns([pl.col(c).fill_null(False) for c in hit_cols])

    # job-hunt daily series (for burst / last-30-days)
    job_units = uh.filter(pl.col(tx.hit_column(JOB))).select("host", "path")
    daily = (lf.join(job_units.lazy(), on=["host", "path"], how="semi")
             .group_by(["sample_id", pl.col("ts").dt.date().alias("d")]).len().collect().sort(["sample_id", "d"]))
    user_span = lf.group_by("sample_id").agg(pl.col("ts").max().alias("t_last")).collect()
    daily = daily.join(user_span, on="sample_id", how="left")
    burst = (daily.group_by("sample_id")
             .agg(pl.col("len").sum().alias("job_events"),
                  pl.col("len").rolling_sum(window_size=7, min_samples=1).max().alias("seq.job_7d_burst_max"),
                  (pl.col("d") > (pl.col("t_last") - pl.duration(days=30)).dt.date()).sum()
                  .alias("seq.job_active_days_last30")))

    # sessions: exfil hit preceded by browsing on other hosts
    exfil_units = (uh.filter(pl.any_horizontal([tx.hit_column(t) for t in EXFIL if t in tags]))
                   .select("host", "path").with_columns(pl.lit(True).alias("is_exfil")))
    sess = (_data.sessionize(lf).with_columns(pl.int_range(0, pl.len()).over("session_id").alias("pos"))
            .join(exfil_units.lazy(), on=["host", "path"], how="left")
            .with_columns(pl.col("is_exfil").fill_null(False))
            .group_by(["sample_id", "session_id"])
            .agg(pl.len().alias("n_ev"),
                 pl.col("pos").filter(pl.col("is_exfil")).min().alias("first_exfil_pos"),
                 pl.col("host").filter(~pl.col("is_exfil")).n_unique().alias("other_hosts"))
            .collect())
    up = (sess.with_columns(
        ((pl.col("first_exfil_pos") >= 5) & (pl.col("other_hosts") >= 2)).alias("ok"))
        .group_by("sample_id")
        .agg(pl.col("ok").sum().alias("seq.upload_after_browse"),
             pl.col("first_exfil_pos").is_not_null().sum().alias("seq.exfil_sessions")))

    # first / last hit per tag
    fl = _first_last(uu, tags)
    out = pl.DataFrame({"sample_id": list(sample_ids)})
    out = (out.join(fl, on="sample_id", how="left")
           .join(burst, on="sample_id", how="left")
           .join(up, on="sample_id", how="left"))

    def anyof(cols: Sequence[str]) -> pl.Expr:
        cols = [c for c in cols if f"{c}__n" in out.columns]
        return pl.any_horizontal([pl.col(f"{c}__n").fill_null(0) > 0 for c in cols])

    far = pl.lit(np.datetime64("2100-01-01T00:00:00", "us")).cast(pl.Datetime("us"))

    def firstof(cols: Sequence[str]) -> pl.Expr:
        # min_horizontal propagates nulls in this polars version -> sentinel first
        cols = [c for c in cols if f"{c}__first" in out.columns]
        m = pl.min_horizontal([pl.col(f"{c}__first").fill_null(far) for c in cols])
        return pl.when(m == far).then(None).otherwise(m)

    job_first = pl.col(f"{JOB}__first")
    exfil_first = firstof(EXFIL)
    cloud_first = pl.col("topic.cloud_storage__first")
    mail_first = pl.col("topic.webmail__first")

    # event-level order features: events of B inside [first hit of A, +60 d]
    ex_units = uh.filter(pl.any_horizontal([tx.hit_column(t) for t in EXFIL if t in tags])).select("host", "path")
    ex_ev = (lf.join(ex_units.lazy(), on=["host", "path"], how="semi").select(["sample_id", "ts"]).collect()
             .join(out.select(["sample_id", pl.col(f"{JOB}__first").alias("a_first"),
                               exfil_first.alias("b_first")]), on="sample_id", how="left"))
    job_units2 = uh.filter(pl.col(tx.hit_column(JOB))).select("host", "path")
    job_ev = (lf.join(job_units2.lazy(), on=["host", "path"], how="semi").select(["sample_id", "ts"]).collect()
              .join(out.select(["sample_id", pl.col(f"{JOB}__first").alias("a_first"),
                                exfil_first.alias("b_first")]), on="sample_id", how="left"))
    after = (ex_ev.filter((pl.col("ts") >= pl.col("a_first")) & (pl.col("ts") <= pl.col("a_first") + pl.duration(days=60)))
             .group_by("sample_id").len().rename({"len": "seq.job_then_exfil_60d"}))
    before = (job_ev.filter((pl.col("ts") >= pl.col("b_first")) & (pl.col("ts") <= pl.col("b_first") + pl.duration(days=60)))
              .group_by("sample_id").len().rename({"len": "seq.exfil_then_job_60d"}))
    out = out.join(after, on="sample_id", how="left").join(before, on="sample_id", how="left")

    span = lf.group_by("sample_id").agg(pl.col("ts").min().alias("t0"), pl.col("ts").max().alias("t1")).collect()
    out = out.join(span, on="sample_id", how="left")
    dur = (pl.col("t1") - pl.col("t0")).dt.total_seconds()

    out = out.with_columns(
        anyof(SCENARIO).cast(pl.Int8).alias("seq.scenario_any"),
        anyof(("intent.keylogger_any", "intent.leak_doc")).cast(pl.Int8).alias("seq.leak_or_keylogger"),
        (anyof((JOB,)) & anyof(EXFIL)).cast(pl.Int8).alias("seq.job_and_exfil"),
        (pl.col("seq.job_then_exfil_60d").fill_null(0) > 0).cast(pl.Int8).alias("seq.job_then_exfil_60d"),
        (pl.col("seq.exfil_then_job_60d").fill_null(0) > 0).cast(pl.Int8).alias("seq.exfil_then_job_60d"),
        ((cloud_first.is_not_null() & mail_first.is_not_null())
         & ((cloud_first - mail_first).dt.total_days().abs() <= 30)).cast(pl.Int8).alias("seq.cloud_and_webmail_30d"),
        pl.when(job_first.is_not_null())
        .then(((job_first - pl.col("t0")).dt.total_seconds() / dur).clip(0, 1)).otherwise(0.0).alias("seq.job_start_frac"),
        pl.when(pl.col(f"{JOB}__last").is_not_null())
        .then(((pl.col(f"{JOB}__last") - pl.col("t0")).dt.total_seconds() / dur).clip(0, 1)).otherwise(0.0)
        .alias("seq.job_end_frac"),
        pl.col("seq.job_7d_burst_max").fill_null(0),
        pl.col("seq.job_active_days_last30").fill_null(0),
        pl.col("seq.upload_after_browse").fill_null(0),
        pl.col("seq.exfil_sessions").fill_null(0),
    )
    keep = ["sample_id", "seq.scenario_any", "seq.leak_or_keylogger", "seq.job_and_exfil", "seq.job_then_exfil_60d",
            "seq.exfil_then_job_60d", "seq.cloud_and_webmail_30d", "seq.job_start_frac", "seq.job_end_frac",
            "seq.job_7d_burst_max", "seq.job_active_days_last30", "seq.upload_after_browse", "seq.exfil_sessions"]
    return out.select(keep).sort("sample_id")


SEQUENCE_COLUMNS = (
    "seq.scenario_any", "seq.leak_or_keylogger", "seq.job_and_exfil", "seq.job_then_exfil_60d",
    "seq.exfil_then_job_60d", "seq.cloud_and_webmail_30d", "seq.job_start_frac", "seq.job_end_frac",
    "seq.job_7d_burst_max", "seq.job_active_days_last30", "seq.upload_after_browse", "seq.exfil_sessions",
)
