"""Curlie semantic predicate system v1 (C3, Phase 2 Round 2).

domain text -> interpretable semantic predicates (binary hits) + a small structural block.

Design rules (ARCHITECTURE_V2 3.1, adapted to domain strings):
* every predicate = id + expected Curlie class + natural-language meaning + matcher
  (TLD set / keyword stems / structure rule); provenance is ``a_priori`` for all of v1
  (written from the Curlie category definitions and general web vocabulary, before
  looking at any label statistics);
* keyword matching is deterministic and auditable: a stem hits a token when the token
  equals it, starts with it (prefix; 3-letter stems only if whitelisted), or is a
  compound of two vocabulary stems (``onlineshop`` = ``online`` + ``shop``).
  Suffix-only matches such as ``transport`` -> ``sport`` are rejected by construction;
* LLM / agent knowledge is used only to write the stem lists (multilingual: EN, DE,
  NL, FR, ES, IT, PL, RU-transliteration, JA-romaji); no LLM runs at feature time.

The module has no label access.  ``predicate_stats`` (coverage / precision) is computed
by the experiment script on train only.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import pandas as pd

CLASS_NAMES = ["Arts", "Business", "Computers", "Games", "Health", "Home", "Kids and Teens",
               "News", "Recreation", "Reference", "Science", "Shopping", "Society", "Sports"]
N_CLASSES = len(CLASS_NAMES)

MULTI_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "net.uk", "sch.uk", "ltd.uk", "plc.uk", "nhs.uk", "police.uk",
    "com.au", "net.au", "org.au", "edu.au", "gov.au", "asn.au", "id.au",
    "co.nz", "net.nz", "org.nz", "edu.nz", "govt.nz", "ac.nz", "maori.nz",
    "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp", "ed.jp", "gr.jp", "lg.jp",
    "co.kr", "or.kr", "ne.kr", "go.kr", "re.kr", "pe.kr", "ac.kr",
    "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn", "ac.cn",
    "com.hk", "org.hk", "edu.hk", "gov.hk", "net.hk", "idv.hk",
    "com.tw", "org.tw", "edu.tw", "gov.tw", "net.tw", "idv.tw",
    "com.sg", "net.sg", "org.sg", "edu.sg", "gov.sg", "per.sg",
    "com.my", "net.my", "org.my", "edu.my", "gov.my",
    "co.id", "or.id", "ac.id", "go.id", "web.id", "sch.id",
    "co.th", "in.th", "ac.th", "go.th", "or.th", "net.th", "mi.th",
    "com.ph", "net.ph", "org.ph", "gov.ph", "edu.ph",
    "com.vn", "net.vn", "org.vn", "gov.vn", "edu.vn",
    "co.in", "net.in", "org.in", "gen.in", "firm.in", "ind.in", "ac.in", "edu.in", "res.in", "gov.in",
    "com.pk", "net.pk", "org.pk", "edu.pk", "gov.pk",
    "com.bd", "net.bd", "org.bd", "edu.bd", "gov.bd", "ac.bd",
    "co.il", "org.il", "net.il", "ac.il", "gov.il", "edu.il",
    "com.tr", "net.tr", "org.tr", "gov.tr", "edu.tr", "bel.tr", "pol.tr", "k12.tr",
    "com.ua", "net.ua", "org.ua", "gov.ua", "edu.ua", "in.ua", "kyiv.ua", "kiev.ua",
    "com.pl", "net.pl", "org.pl", "edu.pl", "gov.pl", "info.pl", "waw.pl",
    "com.ru", "net.ru", "org.ru", "pp.ru", "msk.ru", "spb.ru",
    "com.br", "net.br", "org.br", "gov.br", "edu.br", "art.br", "agr.br", "mil.br",
    "com.mx", "net.mx", "org.mx", "gob.mx", "edu.mx",
    "com.ar", "net.ar", "org.ar", "gob.ar", "edu.ar", "tur.ar",
    "com.co", "net.co", "org.co", "gov.co", "edu.co",
    "com.pe", "net.pe", "org.pe", "gob.pe", "edu.pe",
    "com.ve", "net.ve", "org.ve", "gob.ve", "edu.ve",
    "com.ec", "net.ec", "org.ec", "gob.ec", "edu.ec", "med.ec",
    "com.uy", "net.uy", "org.uy", "gub.uy", "edu.uy",
    "com.bo", "gob.bo", "edu.bo", "org.bo", "com.py", "gov.py", "edu.py", "org.py",
    "co.za", "org.za", "net.za", "gov.za", "edu.za", "ac.za", "web.za",
    "co.ke", "or.ke", "ne.ke", "go.ke", "ac.ke", "sc.ke",
    "com.ng", "org.ng", "gov.ng", "edu.ng", "net.ng", "com.gh", "org.gh", "gov.gh", "edu.gh",
    "co.tz", "or.tz", "ac.tz", "go.tz", "ne.tz", "co.ug", "or.ug", "ac.ug", "go.ug", "ne.ug",
    "com.eg", "net.eg", "org.eg", "gov.eg", "edu.eg",
    "com.sa", "net.sa", "org.sa", "gov.sa", "edu.sa",
    "co.ae", "net.ae", "org.ae", "gov.ae", "ac.ae", "sch.ae",
    "com.qa", "net.qa", "org.qa", "gov.qa", "edu.qa", "com.kw", "net.kw", "org.kw", "gov.kw", "edu.kw",
    "com.bh", "net.bh", "org.bh", "gov.bh", "edu.bh", "com.om", "net.om", "org.om", "gov.om", "edu.om",
    "com.jo", "net.jo", "org.jo", "gov.jo", "edu.jo", "com.lb", "net.lb", "org.lb", "gov.lb", "edu.lb",
    "co.ir", "net.ir", "org.ir", "gov.ir", "ac.ir", "sch.ir", "com.af", "net.af", "org.af", "gov.af", "edu.af",
    "co.at", "or.at", "ac.at", "gv.at", "priv.at", "co.hu", "org.hu", "info.hu", "sport.hu", "priv.hu",
    "com.hr", "com.cy", "com.mt", "com.gr", "com.pt", "com.es", "com.de", "com.se", "com.no", "com.dk",
    "co.rs", "org.rs", "ac.rs", "gov.rs", "edu.rs", "gov.mt", "edu.mt", "net.mt", "org.mt",
    "gov.cy", "ac.cy", "net.cy", "org.cy", "edu.gr", "gov.gr", "net.gr", "org.gr", "edu.pt", "gov.pt",
    "net.pt", "org.pt", "edu.es", "gob.es", "nom.es", "org.es", "edu.it", "gov.it", "co.it", "co.ma",
    "co.dz", "co.tn", "com.ly", "co.gl", "co.im", "co.je", "co.gg", "co.me", "co.to", "co.ws", "co.vu",
    "co.fj", "co.ck", "co.pn", "co.zw", "co.zm", "co.mz", "co.bw", "co.na", "co.ls", "co.sz", "com.mu",
    "com.fi", "com.is", "com.ee", "com.lv", "com.lt",
}

# TLD predicates: (id, expected class, meaning, TLD set)
TLD_PREDICATES: list[tuple[str, int, str, set[str]]] = [
    ("tld_gov", 12, "政府域名（.gov / .mil / 各国 gov.* / gob.*）", {
        "gov", "mil", "gov.uk", "gov.au", "govt.nz", "go.jp", "go.kr", "gov.cn", "gov.hk", "gov.tw", "gov.sg",
        "gov.my", "go.id", "go.th", "gov.ph", "gov.vn", "gov.in", "gov.pk", "gov.bd", "gov.il", "gov.tr",
        "gov.ua", "gov.pl", "gov.br", "gob.mx", "gob.ar", "gov.co", "gob.pe", "gob.ve", "gob.ec", "gub.uy",
        "gov.bo", "gov.py", "gov.za", "go.ke", "gov.ng", "gov.gh", "go.tz", "go.ug", "gov.eg", "gov.sa",
        "gov.ae", "gov.qa", "gov.kw", "gov.bh", "gov.om", "gov.jo", "gov.lb", "gov.ir", "gov.af", "gv.at",
        "gov.hu", "gov.rs", "gov.mt", "gov.cy", "gov.gr", "gov.pt", "gob.es", "gov.it", "nhs.uk", "police.uk",
        "k12.tr", "mil.br"}),
    ("tld_edu", 9, "教育 / 学术域名（.edu / .ac / .sch / 各国 edu.* / ac.*）", {
        "edu", "ac", "sch", "k12", "edu.uk", "ac.uk", "sch.uk", "edu.au", "ac.nz", "ac.jp", "ed.jp", "ac.kr",
        "edu.cn", "ac.cn", "edu.hk", "edu.tw", "edu.sg", "edu.my", "ac.id", "ac.th", "edu.ph", "edu.vn",
        "edu.in", "ac.in", "edu.pk", "edu.bd", "ac.bd", "edu.il", "ac.il", "edu.tr", "edu.ua", "edu.pl",
        "edu.br", "edu.mx", "edu.ar", "edu.co", "edu.pe", "edu.ve", "edu.ec", "edu.uy", "edu.bo", "edu.py",
        "edu.za", "ac.za", "ac.ke", "sc.ke", "edu.ng", "edu.gh", "ac.tz", "ac.ug", "edu.eg", "edu.sa",
        "ac.ae", "sch.ae", "edu.qa", "edu.kw", "edu.bh", "edu.om", "edu.jo", "edu.lb", "ac.ir", "sch.ir",
        "edu.af", "ac.at", "edu.rs", "ac.rs", "edu.mt", "ac.cy", "edu.gr", "edu.pt", "edu.es", "edu.it",
        "co.at", "k12.tr", "sch.id"}),
    ("tld_org", 12, "非营利 / 组织域名（.org 及各国 org.*）", {
        "org", "org.uk", "org.au", "org.nz", "or.jp", "or.kr", "org.cn", "org.hk", "org.tw", "org.sg", "org.my",
        "or.id", "or.th", "org.ph", "org.vn", "org.in", "org.pk", "org.bd", "org.il", "org.tr", "org.ua",
        "org.pl", "org.br", "org.mx", "org.ar", "org.co", "org.pe", "org.ve", "org.ec", "org.uy", "org.bo",
        "org.py", "org.za", "or.ke", "org.ng", "org.gh", "or.tz", "or.ug", "org.eg", "org.sa", "org.ae",
        "org.qa", "org.kw", "org.bh", "org.om", "org.jo", "org.lb", "org.ir", "org.af", "or.at", "org.hu",
        "org.rs", "org.mt", "org.cy", "org.gr", "org.pt", "org.es", "org.it"}),
    ("tld_com", 1, "通用商业域名（.com / .net / .co / .biz / .info / 各国 com.* / net.* / co.*）", {
        "com", "net", "co", "biz", "info", "com.au", "com.br", "com.cn", "com.hk", "com.tw", "com.sg", "com.my",
        "com.ph", "com.vn", "com.pk", "com.bd", "com.tr", "com.ua", "com.pl", "com.ru", "com.mx", "com.ar",
        "com.co", "com.pe", "com.ve", "com.ec", "com.uy", "com.bo", "com.py", "com.ng", "com.gh", "com.eg",
        "com.sa", "com.qa", "com.kw", "com.bh", "com.om", "com.jo", "com.lb", "com.af", "com.hr", "com.cy",
        "com.mt", "com.gr", "com.pt", "com.es", "com.de", "com.se", "com.no", "com.dk", "com.fi", "com.is",
        "com.ee", "com.lv", "com.lt", "com.ly", "com.mu", "net.au", "net.nz", "ne.jp", "ne.kr", "net.cn",
        "net.hk", "net.tw", "net.sg", "net.my", "net.ph", "net.vn", "net.in", "net.pk", "net.bd", "net.il",
        "net.tr", "net.ua", "net.pl", "net.ru", "net.br", "net.mx", "net.ar", "net.co", "net.pe", "net.ve",
        "net.ec", "net.uy", "net.za", "ne.ke", "net.ng", "net.gh", "ne.tz", "ne.ug", "net.eg", "net.sa",
        "net.ae", "net.qa", "net.kw", "net.bh", "net.om", "net.jo", "net.lb", "net.ir", "net.af", "net.mt",
        "net.cy", "net.gr", "net.pt", "net.es", "net.it", "co.uk", "co.nz", "co.jp", "co.kr", "co.id", "co.th",
        "co.in", "co.il", "co.za", "co.ke", "co.tz", "co.ug", "co.ir", "co.at", "co.hu", "co.rs", "co.gl",
        "co.it", "co.ma", "co.dz", "co.tn", "co.ck", "co.fj", "co.pn", "co.vu", "co.ws", "co.to", "co.me",
        "co.im", "co.je", "co.gg", "co.zw", "co.zm", "co.mz", "co.bw", "co.na", "co.ls", "co.sz"}),
    ("tld_new_generic", 1, "新通用域名（.io / .app / .dev / .xyz / .online / .site / .club / .tech / .ai / .cloud 等）", {
        "io", "app", "dev", "xyz", "online", "site", "club", "tech", "ai", "cloud", "space", "website", "live",
        "life", "world", "today", "digital", "network", "systems", "solutions", "services", "agency", "media",
        "studio", "group", "team", "works", "company", "business", "global", "international", "enterprises",
        "industries", "ventures", "capital", "finance", "money", "fund", "holdings", "limited", "llc", "inc",
        "gmbh", "ltd", "plc", "srl", "bv", "sarl", "email", "link", "click", "one", "top", "vip", "win", "bid",
        "stream", "download", "software", "computer", "host", "hosting", "domains", "press", "wiki", "tools",
        "training", "education", "academy", "institute", "school", "college", "university", "degree", "courses",
        "legal", "law", "attorney", "accountant", "tax", "insurance", "bank", "credit", "loans", "mortgage",
        "health", "healthcare", "clinic", "dental", "doctor", "care", "fitness", "yoga", "run", "bike", "football",
        "soccer", "tennis", "golf", "hockey", "ski", "surf", "fishing", "hunting", "horse", "pet", "vet", "farm",
        "garden", "home", "house", "apartments", "realty", "estate", "properties", "rentals", "construction",
        "builders", "energy", "solar", "gas", "oil", "engineering", "equipment", "supply", "supplies", "parts",
        "repair", "auto", "cars", "car", "tires", "motorcycles", "boats", "flights", "cruise", "cruises",
        "holiday", "vacations", "travel", "tours", "trip", "camp", "camping", "holidays", "restaurant",
        "restaurants", "cafe", "coffee", "bar", "pub", "pizza", "kitchen", "food", "wine", "beer", "organic",
        "market", "shopping", "shop", "store", "sale", "deals", "discount", "cheap", "gift", "gifts", "flowers",
        "jewelry", "watches", "shoes", "clothing", "fashion", "style", "beauty", "hair", "makeup", "spa",
        "massage", "tattoo", "art", "gallery", "design", "photography", "photo", "music", "band", "film", "movie",
        "movies", "video", "tv", "radio", "news", "magazine", "blog", "books", "book", "library", "museum",
        "history", "science", "earth", "green", "eco", "bio", "game", "games", "play", "fun", "toys", "kids",
        "baby", "family", "love", "dating", "sex", "porn", "adult", "church", "faith", "bible", "islam", "god",
        "social", "community", "city", "town", "zone", "country", "africa", "asia", "europe", "nyc", "london",
        "paris", "berlin", "tokyo", "amsterdam", "brussels", "barcelona", "madrid", "rome", "miami", "vegas",
        "wien", "koeln", "ruhr", "bayern", "tirol", "zuerich", "swiss", "scot", "wales", "irish", "kiwi",
        "nagoya", "osaka", "kyoto", "seoul", "taipei"}),
    ("tld_semantic_shop", 11, "购物语义后缀（.shop / .store / .shopping / .sale / .deals / .boutique / .gifts / .jewelry / .shoes / .clothing）", {
        "shop", "store", "shopping", "sale", "deals", "boutique", "gifts", "gift", "discount", "cheap", "market",
        "jewelry", "shoes", "clothing", "fashion", "style", "beauty", "hair", "makeup", "tattoo", "flowers",
        "watches", "toys", "bike", "cars", "auto", "tires", "parts", "equipment", "supplies", "supply"}),
    ("tld_semantic_travel", 8, "旅行 / 休闲语义后缀（.travel / .flights / .cruise / .holiday / .vacations / .tours / .camp / .restaurant / .bar / .cafe / .wine）", {
        "travel", "flights", "cruise", "cruises", "holiday", "holidays", "vacations", "tours", "tour", "trip",
        "camp", "camping", "restaurant", "restaurants", "cafe", "coffee", "bar", "pub", "pizza", "kitchen",
        "wine", "beer", "food", "organic", "farm", "fishing", "hunting", "ski", "surf", "run", "golf", "tennis",
        "football", "soccer", "hockey", "horse", "pet", "garden", "home", "house", "apartments", "rentals",
        "realty", "estate", "properties", "boats", "motorcycles"}),
    ("tld_semantic_health", 4, "健康语义后缀（.health / .healthcare / .clinic / .dental / .doctor / .care / .fitness / .yoga）", {
        "health", "healthcare", "clinic", "dental", "doctor", "care", "fitness", "yoga", "vet"}),
    ("tld_semantic_edu_ref", 9, "教育 / 参考语义后缀（.education / .academy / .institute / .school / .college / .university / .library / .museum / .history / .wiki / .books）", {
        "education", "academy", "institute", "school", "college", "university", "degree", "courses", "training",
        "library", "museum", "history", "wiki", "books", "book"}),
    ("tld_semantic_news_media", 7, "新闻 / 媒体语义后缀（.news / .press / .magazine / .media / .radio / .tv / .film / .movie / .video / .music / .art / .photo）", {
        "news", "press", "magazine", "media", "radio", "tv", "film", "movie", "movies", "video", "music", "band",
        "art", "gallery", "design", "photography", "photo", "studio", "blog"}),
    ("tld_semantic_tech", 2, "技术语义后缀（.tech / .computer / .software / .host / .hosting / .domains / .download / .cloud / .digital / .network / .systems / .io / .dev / .app / .ai）", {
        "tech", "computer", "software", "host", "hosting", "domains", "download", "cloud", "digital", "network",
        "systems", "io", "dev", "app", "ai", "tools", "email", "link", "click", "space", "site", "online", "xyz"}),
    ("tld_semantic_science", 10, "科学 / 能源 / 环境语义后缀（.science / .space / .earth / .green / .eco / .bio / .energy / .solar / .gas / .oil / .engineering）", {
        "science", "space", "earth", "green", "eco", "bio", "energy", "solar", "gas", "oil", "engineering"}),
    ("tld_semantic_games_sports", 3, "游戏 / 体育语义后缀（.game / .games / .play / .fun / .football / .soccer / .tennis / .golf / .hockey / .ski / .surf）", {
        "game", "games", "play", "fun", "football", "soccer", "tennis", "golf", "hockey", "ski", "surf", "bike"}),
    ("tld_semantic_kids_society", 12, "儿童 / 社群 / 法律金融语义后缀（.kids / .baby / .family / .social / .community / .church / .faith / .law / .legal / .bank / .insurance）", {
        "kids", "baby", "family", "social", "community", "church", "faith", "bible", "islam", "god", "law",
        "legal", "attorney", "accountant", "tax", "insurance", "bank", "credit", "loans", "mortgage", "finance",
        "money", "fund", "capital", "ventures", "holdings", "limited", "llc", "inc", "gmbh", "ltd", "plc",
        "srl", "bv", "sarl", "company", "business", "group", "team", "works", "agency", "services", "solutions",
        "industries", "enterprises", "international", "global", "city", "town", "zone", "country", "world",
        "life", "live", "today", "one", "top", "vip", "win", "bid", "stream", "press"}),
    ("tld_museum_travel_jobs", 9, "专题后缀（.museum / .aero / .int / .coop / .post / .tel / .jobs / .travel / .cat / .asia / .mobi / .name / .pro）", {
        "museum", "aero", "int", "coop", "post", "tel", "jobs", "travel", "cat", "asia", "mobi", "name", "pro"}),
    ("tld_cc_de", 1, "德语区国家域名（.de / .at / .ch / .li）", {"de", "at", "ch", "li"}),
    ("tld_cc_nl_be_lu", 1, "荷比卢域名（.nl / .be / .lu）", {"nl", "be", "lu"}),
    ("tld_cc_fr", 1, "法语区域名（.fr / .ca / .re / .yt / .gp / .mq / .gf / .pm / .wf / .mc / .ci / .sn / .ml / .bf / .ne / .td / .cf / .cg / .ga / .gq / .dj）", {
        "fr", "ca", "re", "yt", "gp", "mq", "gf", "pm", "wf", "mc", "ci", "sn", "ml", "bf", "ne", "td", "cf", "cg",
        "ga", "gq", "dj"}),
    ("tld_cc_es", 1, "西语区域名（.es / .mx / .ar / .cl / .co / .pe / .ve / .ec / .uy / .bo / .py / .cr / .pa / .do / .gt / .hn / .ni / .sv / .cu / .pr）", {
        "es", "mx", "ar", "cl", "co", "pe", "ve", "ec", "uy", "bo", "py", "cr", "pa", "do", "gt", "hn", "ni", "sv",
        "cu", "pr"}),
    ("tld_cc_pt", 1, "葡语区域名（.pt / .br / .ao / .mz / .cv / .gw / .st / .tl）", {"pt", "br", "ao", "mz", "cv", "gw", "st", "tl"}),
    ("tld_cc_it", 1, "意语区域名（.it / .sm / .va）", {"it", "sm", "va"}),
    ("tld_cc_uk_ie", 1, "英国 / 爱尔兰域名（.uk / .co.uk / .org.uk / .ac.uk / .gov.uk / .ie）", {
        "uk", "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "net.uk", "sch.uk", "ltd.uk", "plc.uk", "nhs.uk", "ie"}),
    ("tld_cc_nordic", 1, "北欧域名（.se / .no / .dk / .fi / .is / .ax / .gl / .fo）", {"se", "no", "dk", "fi", "is", "ax", "gl", "fo"}),
    ("tld_cc_pl", 1, "波兰域名（.pl / .com.pl / .org.pl / .edu.pl / .gov.pl）", {"pl", "com.pl", "org.pl", "edu.pl", "gov.pl", "info.pl", "waw.pl"}),
    ("tld_cc_cz_sk", 1, "捷克 / 斯洛伐克域名（.cz / .sk）", {"cz", "sk"}),
    ("tld_cc_hu", 1, "匈牙利域名（.hu / .co.hu / .org.hu）", {"hu", "co.hu", "org.hu", "info.hu", "sport.hu", "priv.hu"}),
    ("tld_cc_ru_ua", 1, "俄语 / 乌克兰 / 独联体域名（.ru / .ua / .by / .kz / .uz / .kg / .tj / .tm / .md）", {
        "ru", "ua", "by", "kz", "uz", "kg", "tj", "tm", "md", "com.ru", "com.ua", "org.ru", "org.ua", "pp.ru",
        "msk.ru", "spb.ru", "kyiv.ua", "kiev.ua", "in.ua"}),
    ("tld_cc_balkan", 12, "巴尔干 / 东南欧域名（.bg / .ro / .hr / .si / .rs / .ba / .mk / .al / .me / .gr / .cy）", {
        "bg", "ro", "hr", "si", "rs", "ba", "mk", "al", "me", "gr", "cy", "com.hr", "co.rs", "org.rs", "ac.rs",
        "gov.rs", "edu.rs", "com.gr", "com.cy"}),
    ("tld_cc_tr", 1, "土耳其域名（.tr / .com.tr / .gov.tr / .edu.tr）", {"tr", "com.tr", "net.tr", "org.tr", "gov.tr", "edu.tr", "bel.tr", "pol.tr", "k12.tr"}),
    ("tld_cc_il_ir", 12, "以色列 / 伊朗域名（.il / .ir 及二级）", {
        "il", "ir", "co.il", "org.il", "net.il", "ac.il", "gov.il", "edu.il", "co.ir", "net.ir", "org.ir", "gov.ir",
        "ac.ir", "sch.ir"}),
    ("tld_cc_arabic", 12, "阿拉伯语区域名（.sa / .ae / .eg / .jo / .kw / .qa / .bh / .om / .lb / .sy / .iq / .ye / .ps / .ma / .dz / .tn / .ly / .sd）", {
        "sa", "ae", "eg", "jo", "kw", "qa", "bh", "om", "lb", "sy", "iq", "ye", "ps", "ma", "dz", "tn", "ly", "sd",
        "com.sa", "com.ae", "com.eg", "com.jo", "com.kw", "com.qa", "com.bh", "com.om", "com.lb", "co.ma", "co.dz",
        "co.tn", "com.ly"}),
    ("tld_cc_south_asia", 1, "南亚域名（.in / .pk / .bd / .lk / .np 及二级）", {
        "in", "pk", "bd", "lk", "np", "co.in", "net.in", "org.in", "gen.in", "firm.in", "ind.in", "ac.in", "edu.in",
        "res.in", "gov.in", "com.pk", "net.pk", "org.pk", "edu.pk", "gov.pk", "com.bd", "net.bd", "org.bd",
        "edu.bd", "gov.bd", "ac.bd"}),
    ("tld_cc_east_asia", 1, "东亚域名（.cn / .jp / .kr / .tw / .hk / .mo / .sg 及二级）", {
        "cn", "jp", "kr", "tw", "hk", "mo", "sg", "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn", "ac.cn",
        "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp", "ed.jp", "gr.jp", "lg.jp", "co.kr", "or.kr", "ne.kr", "go.kr",
        "re.kr", "pe.kr", "ac.kr", "com.hk", "org.hk", "edu.hk", "gov.hk", "net.hk", "idv.hk", "com.tw", "org.tw",
        "edu.tw", "gov.tw", "net.tw", "idv.tw", "com.sg", "net.sg", "org.sg", "edu.sg", "gov.sg", "per.sg"}),
    ("tld_cc_se_asia", 1, "东南亚域名（.th / .vn / .id / .my / .ph / .kh / .la / .mm / .bn / .tl 及二级）", {
        "th", "vn", "id", "my", "ph", "kh", "la", "mm", "bn", "tl", "co.th", "in.th", "ac.th", "go.th", "or.th",
        "net.th", "mi.th", "com.vn", "net.vn", "org.vn", "gov.vn", "edu.vn", "co.id", "or.id", "ac.id", "go.id",
        "web.id", "sch.id", "com.my", "net.my", "org.my", "edu.my", "gov.my", "com.ph", "net.ph", "org.ph",
        "gov.ph", "edu.ph"}),
    ("tld_cc_au_nz", 1, "澳新域名（.au / .nz 及二级）", {
        "au", "nz", "com.au", "net.au", "org.au", "edu.au", "gov.au", "asn.au", "id.au", "co.nz", "net.nz", "org.nz",
        "edu.nz", "govt.nz", "ac.nz", "maori.nz"}),
    ("tld_cc_us_ca", 1, "美国 / 加拿大域名（.us / .ca）", {"us", "ca"}),
    ("tld_cc_africa", 12, "非洲域名（.za / .ke / .ng / .gh / .tz / .ug / .zw / .zm / .mw / .rw / .et / .na / .bw / .mz / .ao / .sn / .ci / .cm / .cd / .ml / .bf / .bj / .tg / .gn / .sl / .lr / .gm / .cv / .mr / .ne / .td / .cf / .cg / .ga / .gq / .st / .dj / .so / .er / .mg / .mu / .sc / .km / .ls / .sz / .eg / .sd / .ss）", {
        "za", "ke", "ng", "gh", "tz", "ug", "zw", "zm", "mw", "rw", "et", "na", "bw", "mz", "ao", "sn", "ci", "cm",
        "cd", "ml", "bf", "bj", "tg", "gn", "sl", "lr", "gm", "cv", "mr", "ne", "td", "cf", "cg", "ga", "gq", "st",
        "dj", "so", "er", "mg", "mu", "sc", "km", "ls", "sz", "sd", "ss", "co.za", "org.za", "net.za", "gov.za",
        "edu.za", "ac.za", "web.za", "co.ke", "or.ke", "ne.ke", "go.ke", "ac.ke", "sc.ke", "com.ng", "org.ng",
        "gov.ng", "edu.ng", "net.ng", "com.gh", "org.gh", "gov.gh", "edu.gh", "co.tz", "or.tz", "ac.tz", "go.tz",
        "ne.tz", "co.ug", "or.ug", "ac.ug", "go.ug", "ne.ug", "co.zw", "co.zm", "co.mz", "co.bw", "co.na", "co.ls",
        "co.sz", "com.eg", "net.eg", "org.eg", "gov.eg", "edu.eg"}),
    ("tld_cc_baltic_caucasus", 1, "波罗的海 / 高加索域名（.ee / .lv / .lt / .ge / .am / .az）", {"ee", "lv", "lt", "ge", "am", "az"}),
]

# keyword predicates: list of (id, expected class, meaning, stems)
KEYWORD_PREDICATES: list[tuple[str, int, str, list[str]]] = []


def _p(cls: int, name: str, meaning: str, stems: str) -> None:
    KEYWORD_PREDICATES.append((name, cls, meaning, [s for s in stems.split() if s]))

# ------------------------------------------------------------------ Arts (0)
_p(0, "kw_art_visual", "视觉艺术：艺术、画廊、绘画、雕塑、摄影、设计、建筑", """
art arts kunst arte arti artist artists kunstler kuenstler gallery galerie galeria galleria atelier studio design designer
foto photo photos photography fotografie photographie photografie bild bilder maler malerei painter painting paintings
skulptur sculpture escultura scultura architektur architecture arquitectura architettura illustration illustrazioni graffiti
streetart tattoo tattoos calligraphy kalligrafie engraving printmaking kunsthalle kunstgeschichte artwork artworks exhibition
ausstellung exposicion mostra vernissage biennale kunsthandwerk pottery keramik ceramic ceramics ceramica handmade crafts craft
tapestry textilkunst poster posters prints typografie typography animation animacion animazione puppet puppen magic zauber
illusion kabarett variete comedy humor satire caricature karikatur kunstverein kunstfreunde kunstpreis kunsthaus kulturhaus
artel galerija galerii kunstenaar kunstenaars artiste artistes artista artistas kunstlerin kuenstlerinnen malerin bildhauer
skulpturen bildende bildergalerie fotogalerie fotostudio designstudio kunstprojekt kunstprojekte kunstszene kunstmarkt
kunstsammler kunstsammlung kunstkritik kunstmagazin kunstbuch kunstkalender kunstpostkarten kunstreproduktionen""")
_p(0, "kw_music", "音乐：乐队、歌曲、乐器、古典、演出", """
music musik musica musique muzyka muziek muzik song songs songtexte lyrics band bands jazz rock hiphop rap metal punk indie
klassik classical opera oper sinfonie symphony orchestra orchester piano klavier guitar gitarre drums schlagzeug violin geige
cello sax saxophone trumpet blues reggae techno dj choir chor gesang sing singer saenger lied lieder concert konzert konzerte
concerto gigs festival festspiele records vinyl schallplatten soundtrack klang tonstudio musician musicians musiker komponist
composer songwriter chorale muzyczne muzikant muzikanten musico musicos musicien musicians musique groupes gruppe gruppen
bandes gruppi gruppe kapelle blaskapelle spielmannszug musikerin saengerin sängerin chorsaenger stimme vocal vocals gesangsverein
liedgut kirchenmusik orgel organ orgeln klavierunterricht gitarrenunterricht musikunterricht musikschule musikverein
musikfreunde musikszene musikmagazin musikblog musikvideos noten sheets sheetmusic tabs songbook liederbuch""")
_p(0, "kw_film_tv", "影视与表演：电影、电视、戏剧、演员、节目", """
kino cinema cine film filme films movie movies theater theatre teatr teatro schauspiel actor actors actress schauspieler tv
television fernsehen show shows sitcom soap telenovela documentary dokumentar dokfilm anime manga comics comic cartoon cartoons
celebrity celebrities hollywood bollywood serial series regisseur director dvd bluray cinematography kameramann trailer
trailers oscars emmy cannes berlinale sundance netflix imdb rottentomatoes kinoprogramm kinofilm kinofilme filmkritik
filmkritiken filmrezension filmstart filmstarts kinocharts kassen kassenschlager schauspielerin schauspielerinnen
darsteller darstellerin theaterstueck theaterstück theaterstuecke theatergruppe theaterverein theaterkasse theaterkritik
operette musical musicals buehne bühne buehnenbild regie inszenierung premiere urauffuehrung uraufführung filmfest
filmfestival filmwoche filmnacht openairkino open-air-kino kinoabend filmclub filmarchiv filmgeschichte filmkunst
filmemacher filmemacherin filmproduktion filmstudio filmverleih verleih kinoverleih""")
_p(0, "kw_literature", "文学：书籍、诗歌、作者、出版", """
literatur literature literatura litterature buch bucher buecher book books libro libros livre livres poetry poezie poem poems
gedicht gedichte lyrik autor author authors writer writers schriftsteller roman romane novel novels verlag verlage publisher
publishing lesen reading lesung buchhandlung bookstore librairie libreria boekenwinkel ebook ebooks kindle taschenbuch
paperback hardcover manuskript schreiben writing rezension rezensionen bookreview leser leseratten leserbriefe lesetipp
lesetipps buchtipp buchtipps literaturkritik literaturbetrieb literaturgeschichte literaturwissenschaft literaturhaus
literaturfest literaturtage autorenlesung autorenlesungen dichter dichterin dichterlesung schreibwerkstatt schreibkurs
schreibseminar kurzgeschichten kurzgeschichte erzaehlung erzählung erzaehlungen novelle novellen kriminalroman krimi
kriminalromane liebesroman lyrikband gedichtband gesammelte werke werkverzeichnis bibliografie bibliographie""")
_p(0, "kw_dance_culture", "舞蹈与文化活动：舞蹈、文化、节庆、展览", """
tanz tanzen dance danza danse ballet ballett choreo choreography kultur culture cultura cultural kulturell kulturhaus kunsthaus
museums musee museo muzeum museum expo exhibition ausstellung exposicion mostra vernissage festival festspiele festivals
event events veranstaltung veranstaltungen konzert theater oper zirkus circus karneval carnival fasching parade umzug
stadtfest kunstpreis kunstverein kunstfreunde tanzgruppe tanzverein tanzschule tanzkurs tanzstudio tanzauffuehrung
tanzaufführung tanztheater tanzperformance tanzworkshop tanzfestival tanzszene tanzsport tanzkleid tanzschuhe
kulturveranstaltung kulturveranstaltungen kulturprogramm kulturtipps kulturkalender kulturnews kulturmagazin kulturblog
kulturforum kulturzentrum kulturinitiative kulturprojekt kulturprojekte kulturfoerderung kulturförderung kulturamt
kulturreferat kulturbeirat kulturdenkmal kulturlandschaft kulturraum kulturhaus kulturhaeuser kulturvereine""")
# -------------------------------------------------------------- Business (1)
_p(1, "kw_business_core", "商业核心词：公司、企业、集团、服务、产品", """
business geschaeft geschafte negocio negocios entreprise entreprises impresa imprese azienda aziende bedrijf bedrijven
firma firmen company companies unternehmen unternehmung konzern corporation corp inc llc ltd gmbh plc bv nv srl spa sarl
sro kft zrt group gruppe groupe grupo gruppo groep holding holdings international global worldwide solutions services
service dienstleistung dienstleistungen servicios servizi uslugi product products produkt produkte producto productos
prodotto prodotti produit produits systems contact kontakt about sitemap login portal b2b b2c impressum agb imprint
enterprise enterprises firm kg ug ohg gbr pty pvt oy ab aps sas bt doo dd sp zoo zaklad przedsiebiorstwo compania companie
empresa empresas companhia societa societe unternehmensberatung firmenprofil firmenportrait firmenwebsite firmenauftritt
firmenverzeichnis firmenadressen firmenkontakte firmennews firmenblog geschaeftsfuehrung geschäftsführung geschaeftsführer
geschaeftsfuehrer vorstand aufsichtsrat beirat verwaltungsrat aktionaere aktionär shareholders""")
_p(1, "kw_consulting_management", "咨询与管理：咨询、顾问、管理、代理、质量", """
consulting consultancy consultant consultants beratung berater consultores consulenza advisory management managing
verwaltung administration agency agentur agenzia agencia strategy strategie project projekt projekte innovation transformation
automation automatisierung quality qualitaet certification zertifizierung compliance governance risk risiko audit lean kaizen
agile scrum pmp itil erp crm sap outsourcing prozesse process optimierung optimization effizienz efficiency benchmark
kennzahlen unternehmensberatung managementberatung prozessberatung organisationsberatung organisationsentwicklung
change-management changemanagement projektmanagement projektleitung projekteuerung prozessmanagement
qualitaetsmanagement qualitätsmanagement qualitaetssicherung qualitätssicherung iso9001 sixsigma six-sigma risikomanagement
risikobeurteilung intern revision revisionspraxis controlling kostenrechnung kostenmanagement ertragsmanagement""")
_p(1, "kw_marketing_sales", "营销与销售：广告、市场、销售、分销、品牌", """
marketing advertising werbung publicidad publicite pubblicita reklame sales vertrieb distribution promo promotion brand brands
marke marken marktforschung marketresearch publicrelations communication kommunikation comunicacion comunicazione campaign
kampagne campagne kunden customers clienti clientes client clients crm seo sem affiliate newsletter mailing direktmarketing
lead leads funnel conversion webdesign webmarketing onlinemarketing online-marketing verkaufsfoerderung verkaufsförderung
verkaufsgespraech verkaufsgespräch vertriebsmitarbeiter vertriebsleiter vertriebsnetz vertriebspartner vertriebskanal
aussendienst außendienst innendienst kundenbetreuung kundenberatung kundenservice kundenzufriedenheit kundenbindung
kundengewinnung markenbildung markenstrategie markenwert markenidentitaet markenidentität markenaufbau werbeagentur
werbekampagne werbeanzeige werbespot werbung schalten werbeträger werbemedien werbebranche medienagentur mediaplanung""")
_p(1, "kw_finance", "金融：银行、投资、交易、会计、税务、支付", """
bank banks banking banken banco bancos banque banca banche banka finance finanzen finanz finanzas finanza financial
investment investition investitionen inversion investing investor investors trading trade handel comercio commercio
commerce export import customs zoll accounting buchhaltung rechnungswesen contabilita contabilidad tax taxes steuer steuern
impuestos imposte belastingen podatki payroll lohn gehalt invoice rechnung faktura billing abrechnung payment zahlung pagos
pagamenti credit kredit credito loan loans darlehen prestamo prestiti leasing factoring forex currency waehrung wechselkurs
exchange boerse stock stocks aktien aktie bolsa borsa beurs gielda broker makler securities wertpapiere fund funds fonds
asset assets vermoegen wealth portfolio privateequity venture startup startups fintech insurtech bitcoin krypto crypto
sparen savings depot konto account konten iban bic hypothek mortgage baufinanzierung altersvorsorge rente pension
bankfiliale bankkonto girokonto sparkasse sparkassen volksbank raiffeisen postbank direktbank onlinebanking online-banking
kreditkarte kreditkarten debits karte kartenzahlung lastschrift ueberweisung überweisung dauerauftrag dispokredit
anlageberatung anlagevermittlung vermoegensverwaltung vermögensverwaltung wertpapierhandel wertpapierkauf aktienkauf
aktienkurs aktienkurse boersenkurs börsenkurs boersenwert boersenmarkt kapitalmarkt finanzmarkt finanzmaerkte
finanznachrichten finanzbericht geschaeftsbericht geschäftsbericht jahresabschluss bilanz gewinn verlustrechnung
umsatz ertrag rendite zinsen zinssatz festgeld tagesgeld sparbuch sparplan bausparvertrag bausparen""")
_p(1, "kw_insurance", "保险", """
insurance versicherung versicherungen seguro seguros assurance assicurazione verzekering ubezpieczenia ubezpieczenie
versichern insurer insurers reinsurance rueckversicherung haftpflicht liability unfall accident krankenversicherung
autoversicherung lebensversicherung versicherungsagentur versicherungsbuero versicherungsbüro versicherungsmakler
versicherungsberater versicherungsvergleich versicherungstarife versicherungsbedingungen versicherungsfall
schadensmeldung schadenersatz schadensregulierung hausratversicherung gebaeudeversicherung gebäudeversicherung
rechtsschutzversicherung rechtsschutz berufsunfaehigkeit berufsunfähigkeit rentenversicherung pflegeversicherung
reiseversicherung kfz-versicherung kfzversicherung motorradversicherung fahrradversicherung tierversicherung""")
_p(1, "kw_industry", "工业与制造：工厂、生产、机械、材料、包装、印刷", """
industry industries industrie industrial manufacturing produktion herstellung fabricacion produzione factory fabrik werk
werke machine maschinen maschinenbau equipment tools werkzeuge werkzeug metal metall steel stahl plastic kunststoff
chemical chemie textile textil textilien packaging verpackung printing druck druckerei medizintechnik medicaldevices
anlagenbau plant plants technik technology technologies technologie engineering ingenieur ingenieure elektrotechnik
electronics elektronik electrical mechanical mechanik hydraulik pneumatik antrieb getriebe motoren engines pumpen pumps
ventile valves schweissen welding giesserei foundry stahlbau metallbau kunststofftechnik verfahrenstechnik maschinenfabrik
maschinenbauunternehmen werkzeugmaschinen werkzeugbau formenbau vorrichtungsbau sondermaschinenbau maschinenbautechnik
industrietechnik industriebedarf industrieprodukte industriearbeit industriearbeiter facharbeiter schlosser schweisser
zerspanung drehen fraesen fräsen schleifen erodieren stanzen biegen schneiden pressen spritzgiessen spritzgießen
extrusion kunststoffspritzguss gummi kautschuk klebstoffe dichtstoffe schmierstoffe kuehlschmierstoffe kühlschmierstoffe
oberflaechenbehandlung oberflächenbehandlung galvanik lackierung pulverbeschichtung waermebehandlung wärmebehandlung
hartmetall stahlwerk huette hütte walzwerk giessereiunternehmen papierfabrik papierherstellung zellstoff holzwerkstoff
glasfabrik glasherstellung keramikfabrik ziegelei zementwerk betonwerk asphaltmischwerk""")
_p(1, "kw_construction", "建筑与工程承包", """
construction bau bauunternehmen baufirma bauunternehmung contractor contractors builders builder bauingenieur
civilengineering hochbau tiefbau rohbau ausbau sanierung renovation renovierung umbau abbruch demolition geruestbau
scaffolding beton concrete zement cement baustoffe baustoffhandel baumaterial buildingmaterials bauplanung bauleitung
bauprojekt architekten architekturbuero bauantrag baugenehmigung erdarbeiten strassenbau asphalt pflaster pflasterarbeiten
zaunbau dachdecker roofing klempner plumber elektriker electrician installateur haustechnik bauhandwerk baugewerbe
baugewerbeunternehmen bauarbeiten baustelle baustellen bauvorhaben bauvorhaben neubau altbau altbausanierung
denkmalschutz denkmalpflege fachwerkhaus fachwerk trockenbau estrich bodenleger bodenbelagsarbeiten malerarbeiten
putzarbeiten fassadenbau fassadensanierung fassadendaemmung fassadendämmung wdvs dachsanierung dachausbau dachstuhl
zimmerei zimmerer schreinerei tischlerei tischler holzbau holzbauunternehmen stahlbetonbau spannbeton fertigbau
fertighaus massivhaus kellerbau kellerabdichtung baugrunduntersuchung baugutachten bausachverstaendiger bausachverständiger
bauueberwachung bauüberwachung baustellenlogistik baustelleneinrichtung baukran kranverleih baugeraete baugeräte
baumaschinen baumaschinenverleih schalung schalungsbau bewehrung stahlbetonarbeiten maurerarbeiten maurer
betonarbeiten betonieren asphaltieren pflastern""")
_p(1, "kw_energy_utilities", "能源与公用事业：电力、油气、水务", """
energy energie energia energies oil oel gas petroleum erdoel electricity strom elektrizitaet power kraftwerk utility
utilities stadtwerke wasser wasserwerk abwasser abwasserentsorgung kanal sewer waermeversorgung fernwaerme heizkraftwerk
stromversorgung netzbetreiber grid pipeline raffinerie refinery tankstelle gasstation fuel kraftstoff brennstoff coal kohle
atomkraft kernkraft nuclear reaktor reactor windpark windfarm solarpark solarfarm photovoltaik photovoltaic biomasse biomass
geothermie geothermal wasserkraft hydro erneuerbare renewable renewables energieversorgung energieberatung energiehandel
energiekonzern energiewende energiepolitik energiemarkt strommarkt gasmarkt oelmarkt ölmarkt mineraloel mineralöl
erdoelgewinnung erdölförderung erdoelfoerderung bohrung bohrinsel offshore windenergie windkraftanlage windrad
solarenergie solarthermie solaranlage solarmodul wechselrichter stromspeicher batteriespeicher wasserstoff hydrogen
elektrolyse brennstoffzelle netzausbau uebertragungsnetz übertragungsnetz verteilnetz hochspannung mittelspannung
niederspannung transformator umspannwerk kraftwerksbau kraftwerksbetrieb anlagenbetrieb versorger versorgungsunternehmen
versorgungsbetriebe entsorgungsbetriebe muellverbrennung müllverbrennung abfallverbrennung deponie klärwerk klaerwerk
wasseraufbereitung trinkwasserversorgung abwasserreinigung kanalisation""")
_p(1, "kw_transport_logistics", "运输与物流：货运、仓储、供应链、快递", """
logistics logistik spedition speditionen transport transportation trasporti transporte transports freight fracht
frachtschiff shipping supply supplier suppliers lieferant zulieferer procurement einkauf warehouse lager lagerhaus
inventory distribution customs zoll fleet fuhrpark courier kurier kurierdienst paket paketservice post postal versand
lieferung delivery trucking trucker lkw truck trucks umschlag logistikzentrum container containers schifffahrt reederei
hafen port ports aircargo luftfracht seefracht railcargo bahnfracht gueterverkehr guterverkehr cargo frachtbrief zollamt
logistiek logistica logistique ekspedycja transportowy guetertransport gütertransport frachtgueter frachtgüter
speditionskaufmann speditionsgewerbe gueterkraftverkehr güterkraftverkehr fernverkehr nahverkehr stadtverkehr
moebeltransport möbeltransport umzugstransport schwerlasttransport spezialtransport krantransport tieflader
logistikdienstleister logistikunternehmen logistikberatung supplychain lieferkette beschaffung beschaffungslogistik
distributionslogistik produktionslogistik lagerlogistik lagerverwaltung lagertechnik foerdertechnik fördertechnik
stapler gabelstapler krananlagen transportband rollenbahn paletten palettentechnik verpackungslogistik etikettierung
sendungsverfolgung tracking paketdienst paketversand briefversand postversand eilzustellung zustellung abholung""")
_p(1, "kw_telecom_it", "电信与 IT 服务", """
telecom telekommunikation telecommunications telekom telecomunicazioni telecomunicacion phone telefon telefonie
telephony telefoon isp internetprovider itservices systemhaus edv rechenzentrum datacenter datacentre netzwerk netzwerke
network networking voip sip asterisk pbx telefonanlage mobilfunk mobile funk radio antenne antenna fiber glasfaser
breitband broadband dsl kabel cable satellit satellite richtfunk wlan wifi hotspot roaming sim prepaid tarife tariff
billing telefonanschluss anschluss telekommunikationsanbieter telekommunikationsunternehmen telefonanbieter
mobilfunkanbieter mobilfunknetz funknetz netzausbau netzabdeckung funkloch telefonanschluss telefontarif
telefonvertrag handyvertrag internetvertrag dslanbieter kabelanbieter glasfaseranbieter breitbandausbau
internetanschluss netzwerktechnik netzwerksicherheit systemadministration systembetreuung it-betreuung it-dienstleister
it-dienstleistungen it-lösungen itloesungen it-beratung it-consulting edv-beratung systemintegration systemhaus
rechenzentrumsbetrieb hosting-dienstleister serverhousing colocation""")
_p(1, "kw_employment", "招聘与就业", """
recruitment recruiting personalvermittlung zeitarbeit staffing hr humanresources personal jobs job stellen stellenangebote
stellenanzeigen karriere career careers bewerbung bewerber employment arbeit arbeitsplaetze jobsearch jobboerse jobportal
jobsuche vacancy vacancies offres emploi empleo trabajo lavoro praca pracy rabota vakansi vakansii recruiter headhunter
personaldienstleister personalleasing arbeitnehmer arbeitgeber employer employees mitarbeiter mitarbeit team teams
ausbildung ausbildungsplatz praktikum praktikant internship trainee duales studium absolventen fachkraft fachkraefte
monteure jobcenter arbeitsagentur arbeitsamt berufsberatung berufsinformationszentrum biz stellenmarkt stellenbörse
stellenboerse jobbörse jobboerse bewerbungsportal bewerbungstipps bewerbungsschreiben lebenslauf curriculumvitae cv
anschreiben vorstellungsgespraech vorstellungsgespräch assessmentcenter assessment-center lohnvergleich gehaltsvergleich
gehaltsrechner lohnsteuer lohnsteuerrechner brutto netto minijob teilzeit vollzeit schichtarbeit zeitarbeitsfirma
personaldienstleistung personalberatung personalentwicklung personalmarketing employerbranding""")
_p(1, "kw_agri_food", "农业与食品生产", """
agriculture agrar landwirtschaft agricoltura agricultura farm farms farming bauernhof bauernverband food lebensmittel
nahrungsmittel beverage getraenke getranke fleisch meat milch milk dairy molkerei kaese cheese butter eier eggs getreide
grain weizen wheat mais corn kartoffel potato zucker sugar suiker sucre azucar zucchero konserven canned tiefkuehl frozen
backwaren baeckerei bakery brauerei brewery kelterei muehle muhle mill silo agrartechnik landtechnik stall stallbau
tierhaltung livestock weingut winery vino vin wijngaard bodega olive oliven kaffee coffee tee tea kakao cocoa schokolade
chocolate suesswaren confectionery konditorei patisserie landwirtschaftsbetrieb landwirt landwirte bauernhof ferienhof
agrarhandel agrarmarkt agrarpolitik agrarfoerderung agrarförderung oekolandbau ökolandbau biobetrieb biofarm
gemueseanbau gemüseanbau obstbau obstbaeume obstbäume weinbau weinbaubetrieb weinkellerei weinhandel weinproduzent
brauereiwesen brauereikunst bierbrauen bierherstellung getraenkeherstellung getränkeherstellung getraenkeindustrie
saftkelterei mostkelterei destillerie brennerei likoerherstellung likörherstellung spirituosenherstellung
fleischerei metzgerei schlachthof schlachtbetrieb wurstwaren wurstproduktion kaeserei käserei molkereiprodukte
milchprodukte milchvieh milchviehhaltung schweinemast gefluegelmast geflügelmast eierproduktion honigproduktion
imkereibetrieb fischzucht fischereibetrieb fischverarbeitung futtermittel futtermittelherstellung saatgut saatgutproduktion
duengemittel düngemittel pflanzenschutzmittel agrarchemie agrartechnikhersteller""")
# ------------------------------------------------------------- Computers (2)
_p(2, "kw_computer_core", "计算机核心词：电脑、硬件、服务器、外设", """
computer computers computacion informatica informatique informatik rechner pc pcs laptop notebook notebooks server servers
hardware mainboard motherboard cpu gpu ram ssd hdd disk festplatte speicher memory monitor monitors keyboard tastatur mouse
printer drucker scanner webcam usb bluetooth wifi wlan lan ethernet edv bits bytes chip chips prozessor processor
grafikkarte soundkarte netzteil gehaeuse luefter kuehler cooling overclock overclocking benchmark bios firmware driver
drivers treiber eingabegeraete joystick gamepad lenkrad trackball touchpad beamer projektor plotter multifunktionsgeraet
druckerpatronen toner tinten patronen computeraustausch computerteile computerzubehoer computerhandel computerladen
computerreparatur computerservice pc-service pc-hilfe computerhilfe computerkurs computerkurse computerschule
computertraining edv-schulung edv-kurs edv-kurse edv-beratung edv-service rechnerpool rechnerkabinett
arbeitsspeicher hauptspeicher grafikspeicher massenspeicher datentraeger festplattenlaufwerk diskettenlaufwerk
laufwerk laufwerke brenner cd-brenner dvd-brenner blu-ray-brenner speichermedien speicherkartenleser kartenleser
bildschirm bildschirme monitorwand grossbildwand tastaturen maeuse maeuschen trackballs grafiktablett stifttablett
scanner-scanner dokumentenscanner handscanner barcode-scanner kassensystem pos-system""")
_p(2, "kw_software_dev", "软件与开发：编程、语言、开源、下载", """
software softwares program programs programm programme programmierung programacion programma programmieren code coding coder
coders developer developers dev entwickler entwicklung java python php perl ruby javascript html css linux unix windows
microsoft android ios macos ubuntu debian redhat suse fedora gentoo apache nginx mysql postgres postgresql oracle sqlite
nosql mongodb api sdk github gitlab git svn mercurial opensource open-source foss libre freeware shareware download
downloads downloaden descargas telecharger upload ftp patch patches update updates upgrade bug bugs debug debugging testing
qa compiler kompiler interpreter framework frameworks plugin plugins module modules script scripts shell bash powershell
terminal console editor ide eclipse netbeans intellij vim emacs vscode visualstudio dotnet csharp cpp delphi pascal fortran
cobol assembly golang rust kotlin swift typescript nodejs react angular vue django flask spring laravel symfony rails
wordpress joomla drupal typo3 magento cms operating system sysadmin admin administration root sudo virtualisierung
virtualization vmware virtualbox docker kubernetes devops jenkins maven gradle npm pip composer nuget repository repo
version versions release softwareentwicklung softwareentwickler programmierer programmierkurs programmierkurse
programmiersprache programmiersprachen quellcode sourcecode quelltext opensource-projekt freie-software
softwarearchitektur softwaretest softwaretests testautomatisierung continuous integration deployment build buildsystem
paketmanager paketverwaltung abhaengigkeiten abhängigkeiten librarys bibliotheken bibliothek framework-Framework
versionskontrolle versionsverwaltung codereview code-review pairprogramming refactoring clean-code designpatterns
entwurfsmuster unit-test unittest integrationstest systemtest abnahmetest bugtracker issuetracker ticket tickets""")
_p(2, "kw_web_internet", "互联网与网站：网站、域名、托管、浏览器、博客", """
web www website websites webseite webseiten webdesign webdev webmaster webhosting hosting host hosts domain domains
domainname dns ssl tls https cloud saas paas iaas browser browsers firefox chrome safari opera edge internet netz
network networks netzwerk redes reseau router routers switch firewall proxy webmail email mail mails newsletter
mailinglist mailserver mailclient blog blogs blogger blogging podcast podcasts forum forums board boards community
communities chat irc messenger instant voip skype zoom teams slack discord telegram whatsapp signal facebook twitter
instagram linkedin youtube tiktok reddit pinterest snapchat social socialmedia rss feed feeds aggregator seo sem adsense
adwords analytics webstatistik counter hits traffic backlink backlinks pagerank sitemap robots crawler spider bot bots
index search suche suchmaschine searchengine google bing yahoo duckduckgo startpage metager ecosia qwant yandex baidu
internetseite internetseiten webportal webverzeichnis webkatalog linkliste linkverzeichnis backlinkaufbau
domainregistrierung domaincheck domainhandel domainbörse domainboerse domainnamen domaininhaber whois domaintools
webspace webserver webhostinganbieter hostinganbieter hostinganbieter serverhosting vserver rootserver dedicatedserver
managedserver cloudspeicher cloudstorage cloudbackup onlinespeicher webentwicklung webprogrammierung webapplikation
webapplikationen webanwendung webanwendungen webservice webservices restapi graphql soap xml json""")
_p(2, "kw_security_privacy", "安全与隐私：病毒、黑客、加密、数据保护", """
security sicherheit seguridad securite sicurezza veiligheid bezpieczenstwo virus viren viruses antivirus malware spyware
ransomware trojan trojaner worm worms hacker hackers hack hacking hacked cyber cybersecurity cybercrime phishing spam
botnet ddos exploit vulnerability sicherheitsluecke schwachstelle cve encryption verschluesselung cryptography
kryptographie kryptografie crypto cryptocurrencies vpn tor anonym anonymity anonymous privacy datenschutz privatsphaere
privacidad confidentialite gdpr dsgvo rgpd backup backups datensicherung recovery disaster notfall incident forensik
forensics penetration pentest iso27001 bsi cert bundesamt sicherheitsberatung passwort password passwoerter login auth
authentication authentifizierung identity identitaet key keys schluessel zertifikat certificate pki signature signatur
hash md5 sha informationssicherheit it-sicherheit itsicherheit netzwerksicherheit datensicherheit computersicherheit
sicherheitsluecken schwachstellen sicherheitsupdate sicherheitspatch virenschutz virenprogramm virencheck malwarecheck
rootkit keylogger backdoor trojaner entfernung malwareentfernung virusentfernung sicherheitssoftware firewallregeln
passwortmanager passwortverwaltung zweifaktorauthentifizierung 2fa mehrfaktorauthentifizierung biometrie
verschluesselungssoftware dateiverschluesselung festplattenverschluesselung emailverschluesselung pgp gpg openpgp
s/mime ssl-zertifikat tls-zertifikat https-verschluesselung sicherheitsaudit sicherheitspruefung sicherheitsprüfung
datenschutzbeauftragter datenschutzerklaerung datenschutzerklärung datenschutzgrundverordnung cookie-hinweis
cookierichtlinie tracking-blocker adblocker werbeblocker privatsphaere schuetzen privatsphäre schützen""")
_p(2, "kw_mobile_digital", "移动与数字媒体：手机、平板、数码、图形、多媒体", """
mobile mobil mobiles smartphone smartphones handy handys tablet tablets iphone ipad ipod symbian blackberry apps app
appstore playstore digital digitalkamera digicam kamera camera cameras camcorder objektiv lens lenses blitz flash stativ
tripod filter filters fernglas binoculars mikroskop microscope multimedia grafik grafiken graphic graphics graphik render
rendering cad cam gis gps navigation navi karten maps geotagging bildbearbeitung image images bildverarbeitung photoshop
gimp illustrator corel indesign premiere finalcut audacity audio sound video videos streaming stream codec mpeg mp3 mp4
divx xvid h264 bluray dvd cd cds speicherkarte memorycard cardreader mp3player ereader kindle pda organizer smartwatch
wearable fitnessband brille handykamera handykameras smartphonekamera kameratest kameratests objektivtest
bildbearbeitungsprogramm bildbearbeitungssoftware fotobearbeitung fotosoftware bildersoftware videoschnitt
videobearbeitung videoschnittprogramm schnittprogramm audioschnitt tonbearbeitung musikproduktion beatmaking
3d-modellierung 3dmodeling modellierung animationstool renderengine raytracing texturing rigging""")
_p(2, "kw_data_ai", "数据与人工智能：数据库、数据科学、机器学习", """
database datenbank databases db sql mysql postgres oracle sqlite nosql mongodb redis elasticsearch data daten datos dati
donnees bigdata datamining datamart datawarehouse dwh etl olap businessintelligence reporting dashboard tableau powerbi
ki ai artificialintelligence machinelearning ml deeplearning neural neuronal training model models llm gpt chatgpt openai
anthropic claude gemini copilot nlp computervision bildanalyse robotik robotics robot robots bot bots automatisierung rpa
sps plc scada iot internetofthings sensor sensors sensoren arduino raspberrypi esp32 microcontroller mikrocontroller
embedded fpga asic statistics statistik statistica statistiques matlab mathematica numpy pandas scipy sklearn tensorflow
pytorch keras spark hadoop kafka hive flink datenbanken datenbanksystem datenbankmanagement datenbankentwicklung
datenmodellierung datenbankdesign sql-abfrage sqlabfrage storedprocedure trigger indexierung datenbankoptimierung
datenanalyse datenauswertung datenvisualisierung datenaufbereitung datenqualitaet datenqualität datenpipeline
datenverarbeitung datenverwaltung datenintegration datenmigration datenbankmigration business-analytics
kuenstliche-intelligenz künstliche-intelligenz kuenstlicheintelligenz maschinelleslernen tiefeslernen neuronale-netze
neuronales-netz sprachmodell sprachmodelle grosses-sprachmodell computerlinguistik textanalyse sentimentanalyse
bildanalyseprogramm bilderkennung objekterkennung gesichtserkennung spracherkennung sprachsynthese chatbots
chatbot-assistent digitale-assistenten""")
# ----------------------------------------------------------------- Games (3)
_p(3, "kw_game_core", "游戏核心词", """
game games spiel spiele spielen juego juegos jogo jogos gioco giochi jeu jeux gaming gamer gamers zocken play playing
gameplay gamez onlinespiel onlinespiele browsergame browsergames flashgame flashgames minigame minigames freegames
kostenlosespiele spiele-kostenlos gameserver gamehost gamestore gametop gameworld gamezone gameclub gamecenter gamespace
gameplanet gamespot gamedev gamedesign gameart gamedevelopment indiegames indiegame videogame videogames videospiele
computergames computerspiele konsolenspiele konsolenspiel pcgames pcspiele freizeitspiele denkspiele
geschicklichkeitsspiele wissensspiele lernspiele spielewelt spieleparadies spieleportal spieleweb spieleseite spieletipps
spieletest spieleblog spielenews spieleentwickler spieleprogrammierung spieleprojekt spielesammlung spieleklassiker
spielekonsole spielekonsolen spieleentwicklung spieleprogrammierer gamedesigner gameentwickler gameprogrammer
gameengine spieleengine spieleverlag spielehersteller spieleanbieter spielevertrieb spielemarkt spielemesse
spielebranche spieleszene spiele-community spieleforum spielforum spieleclub spieleverein""")
_p(3, "kw_game_guides", "游戏攻略与作弊：秘籍、攻略、存档、模拟器", """
cheat cheats cheatcodes cheatsheet gamecheats spielecheats tipps tricks hint hints walkthrough walkthroughs solution
solutions loesung loesungen komplettloesung guide guides faq level levels savegame savegames saves speedrun speedruns rom
roms emulator emulators emulation mod mods modding addons addon dlc trainer trainers keygen crack cracks serial serials
warez torrent torrents bittorrent p2p peer2peer usenet newsgroup strategyguide strategieguide spielanleitung anleitung
handbuch manual letsplay review reviews test tests vorschau preview release releases demo demos cheatsammlung
cheatdatenbank cheatcodesammlung spielecheats tippsammlung tricksammlung loesungsarchiv komplettloesungen
walkthrougharchiv savegamesammlung spielstaende spielstand speicherstaende speicherstand patcharchiv patchnotes
modverzeichnis modliste modding-community moddingforum roms-download romsammlung emulatoren emulatorensammlung
emulationstation retropie recalbox batocera launchbox retroarch""")
_p(3, "kw_game_platforms", "游戏平台与热门游戏", """
xbox playstation nintendo wii gameboy gamecube switch steam origin uplay battlenet mmorpg mmo mmog rpg fps rts moba dota
dota2 lol league wow warcraft starcraft diablo minecraft terraria skyrim fallout gta fifa pes sims simcity civilization
totalwar warhammer dnd dungeons dragons pathfinder runescape tibia metin roblox fortnite pubg apex valorant overwatch
counterstrike csgo hearthstone heroes guildwars gw2 ffxiv ffxi finalfantasy pokemon pikachu zelda mario sonic sega atari
commodore amiga c64 spectrum msx arcade retro retrogaming retrogames console consoles konsolen handheld gamegear lynx
neogeo dreamcast saturn megadrive genesis ps1 ps2 ps3 ps4 ps5 xbox360 xboxone n64 snes nes gba nds 3ds psp psvita vita wiiu
esport esports e-sport clan clans guild gilde gilden server servers realm realms serverliste serverlist gamelist gamerlist
spieleserver gameserver hoster gameserverhosting konsolenspiele konsolenpiele konsolenkauf konsolenvergleich
playstation-spiele xbox-spiele nintendo-spiele switch-spiele pc-spiele steamsale steamstore epicgames gog galaxy
battlenet-account wow-server privatserver pserver funserver rootserver gameserver-vergleich gameserverhosting""")
_p(3, "kw_game_board_cards", "桌游、棋牌与博彩", """
chess schach schaak echecs ajedrez scacchi xadrez shogi xiangqi poker blackjack roulette casino casinos gambling wetten
betting bets bet wette lotto lottery lotterie keno bingo slots slot slotmachine spielautomaten automaten geldspielgeraete
sudoku kreuzwortraetsel crossword mahjong solitaire solitair bridge tarot canasta rummy romme rommee skat doppelkopf jass
tarock bridgeclub schachclub schachverein schachturnier schachbund schachfreunde boardgame boardgames brettspiel
brettspiele kartenspiel kartenspiele cardgame cardgames cards karten tabletop larp larping roleplay rollenspiel
rollenspiele penandpaper miniatures miniaturen puzzles puzzle raetsel denksport knobelspiele wuerfelspiele dice wuerfel
domino monopoly scrabble trivial trivia quiz quizfragen ratespiele gewinnspiel gewinnspiele sweepstakes prize
preisausschreiben verlosung tombola spielbank spielcasino casinospiele onlinecasino online-casino pokerroom pokerturnier
sportwetten fussballwetten wettanbieter wettbuero buchmacher odds quoten schachbrett schachfiguren schachpartie
schachproblem schachaufgabe schachtraining schachkurs schachunterricht schachjugend schachjugendtraining
schachlandesverband schachverband schachbezirk schachkreis schachliga schachbundesliga brettspielverlag brettspielclub
brettspieltreff spieletreff spielabend spieleabend kartenspielclub pokerclub pokerabend pokernacht pokercasino
spielhallen spielhalle spielothek automatenaufsteller geldspielgeraeteaufsteller""")
# ---------------------------------------------------------------- Health (4)
_p(4, "kw_health_core", "医疗核心词：健康、医院、医生、药房、药物", """
health gesundheit salud sante salute saude zdravi zdrowie gezondheid medical medizin medicina medecine medizinisch medic
clinic klinik clinique clinica hospital krankenhaus hopital ospedale ziekenhuis szpital nemocnice bolnica doctor arzt
aerzte arzte medico medecin doktor physician praxis arztpraxis hausarzt facharzt ambulanz ambulatory notaufnahme emergency
notfall rettung ambulance sanitaet apotheke pharmacy pharmacie farmacia farmaci drug drugs pharma pharmaceutical pharmazie
medikament medikamente medicine medicines pill pills tabletten kapseln salbe creme tropfen impfung impfungen vaccine
vaccines vaccination immunization spritze injektion bluttest labor laborwerte befund diagnose diagnosis diagnostik symptom
symptome symptoms krankheit krankheiten disease diseases illness sick sickness patient patienten patients kranke krank
behandlung treatment therapie therapy therapeutic heilung healing cure remedy hausmittel naturheilkunde alternativmedizin
homoeopathie homeopathy akupunktur acupuncture osteopathie osteopathy chiropraktik chiropractic heilpraktiker
gesundheitswesen healthcare gesundheitsamt krankenkasse krankenversicherung healthinsurance pflegeversicherung
arzneimittel arznei rezept prescription apotheker pharmacist sanitaetshaus medizintechnik medicaldevices blutdruck
blutzucker fieber schmerzen schmerzmittel antibiotika infektion infection infektionskrankheiten epidemie epidemic
pandemie pandemic covid corona sars influenza grippe erkaeltung erkaeltung husten schnupfen halsschmerzen ohren
zahnschmerzen kopfschmerzen migraene migrate headache schwindel uebelkeit erbrechen durchfall verstopfung allergie
allergien allergies asthma neurodermitis ekzem psoriasis schuppenflechte akne pickel warzen pilz pilzinfektion herpes
guertelrose windpocken masern roeteln keuchhusten tuberkulose hepatitis hiv aids geschlechtskrankheiten krebs cancer
tumor tumore onkologie onkologisch chemotherapie chemotherapy strahlentherapie radiotherapy operation chirurgie surgery
chirurg surgeon anaesthesie anesthesia narkose intensivstation icu station klinikum universitaetsklinik krankenpflege
pflegekraft pflegekraefte gesundheitsportal gesundheitsmagazin gesundheitsblog gesundheitstipps gesundheitsratgeber
krankheitsbild krankheitsbilder krankheitsverlauf krankheitsursachen krankheitssymptome diagnoseverfahren
untersuchungsmethoden blutuntersuchung roentgen röntgen computertomographie mrt mri ultraschall sonographie ekg
endoskopie biopsie pathologie laboruntersuchung laborbefund arztbericht entlassungsbrief krankenhausaufenthalt
krankenhausbehandlung stationaer stationär ambulant tagesklinik poliklinik notdienst arztnotdienst apothekendienst
notdienstapotheke rezeptfrei rezeptpflichtig verschreibungspflichtig nebenwirkungen wechselwirkungen dosierung
beipackzettel gebrauchsinformation fachinformation arzneimittelkommission arzneimittelsicherheit""")
_p(4, "kw_health_mental", "心理健康与成瘾", """
mental psyche psych psychology psychologies psychologische psychological psychiatr psychiatrie psychiatry psychotherapie
psychotherapy psychotherapeut psychologe psychologin psychologen depression depressionen depressiv angst aengste angste
anxiety panik panikattacken panic stress burnout trauma ptsd adhs adhd ads autism autismus asperger demenz dementia
alzheimer parkinson schizophrenie schizophrenia bipolar borderline essstoerung essstoerungen anorexie anorexia bulimie
bulimia magersucht sucht suchtberatung addiction addictions drogen alkohol alcohol alkoholismus alcoholism nikotin
nicotine rauchen smoking raucher raucherentwoehnung nichtraucher tabak cannabis hanf marihuana kokain cocaine heroin
meth ecstasy lsd spielsucht gluecksspielsucht onlinesucht computersucht internetsucht selbsthilfe selfhelp
selbsthilfegruppe selbsthilfegruppen supportgroup supportgroups telefonseelsorge seelsorge hilfetelefon helpline
hotline suizid suicide suizidpraevention krise krisenintervention krisendienst notruf seelische seelisch wohlbefinden
wellbeing mindfulness achtsamkeit entspannung relaxation meditation autogenes yoga atemtherapie gestalttherapie
verhaltenstherapie tiefenpsychologie psychoanalyse psychoanalysis familientherapie paartherapie erziehungsberatung
schulpsychologie kinderpsychologie jugendpsychologie gerontopsychologie psychosomatik psychosomatisch psychose
psychosen zwangsstoerung zwangsstörung zwangsgedanken phobie phobien soziale-phobie agoraphobie essattacken
substanzmissbrauch medikamentenmissbrauch schmerzmittelmissbrauch alkoholsucht drogensucht spielsuchtberatung
suchttherapie suchtklinik suchthilfe suchtmedizin substitutionsprogramm drogenberatung drogenhilfe alkoholverzicht
rauchstopp rauchentwoehnungskurs nikotinentzug alkoholvergiftung entzug entzugserscheinungen entzugsklinik""")
_p(4, "kw_health_fitness_nutrition", "健身、营养与生活方式", """
fitness fit gym gyms fitnessstudio fitnesscenter workout workouts training muskel muskeln muscle muscles bodybuilding
krafttraining kraftsport ausdauer ausdauertraining cardio aerobics aerobic pilates yoga zumba crossfit functional
calisthenics stretching abnehmen abnahme diaet diet diets ernaehrung ernahrung nutrition ernaehrungsberatung vitamin
vitamine vitamins mineral mineralstoffe spurenelemente supplement supplements nahrungsergaenzung protein proteine
eiweiss kohlenhydrate fett fette kalorien calories kcal bmi idealgewicht uebergewicht adipositas obesity fettleibigkeit
untergewicht fasten fasting heilfasten saftkur detox entschlackung cleanse wellness wellnesshotel spa spas massage
massagen wellnessmassage sauna dampfbad hamam thermalbad therme thermalquelle heilbad kur kuren kurort kurpark reha
rehabilitation rehabilitationsklinik genesung erholung regeneration schlaf sleep schlafstoerung insomnia schlafmittel
schnarchen snoring schlafapnoe apnoe narkolepsie muedigkeit fatigue energiemangel immunsystem immun abwehrkraefte
probiotika probiotics darm darmflora verdauung digestion stoffwechsel metabolism schilddruese hormone hormontherapie
wechseljahre menopause pubertaet zyklus menstruation regel regelblutung schwangerschaft pregnancy schwanger
schwangerschaftstest geburt birth entbindung hebamme stillen breastfeeding stillzeit baby babys saeugling kleinkind
kinderarzt paediatrie kinderklinik kinderheilkunde jugendmedizin impfpass impfkalender vorsorge vorsorgeuntersuchung
check-up checkup screening frueherkennung praevention prevention gesundheitsvorsorge gesundheitscheck blutspende
blutspendedienst organspende organspendeausweis knochenmarkspende stammzellen stammzellenspende fitnessstudio
fitnessclub fitnesstudio sportstudio kraftraum gewichtheben gewichte hanteln hantelbank laufband crosstrainer
ergometer spinning spinclass bauchmuskeln rueckenmuskeln beinmuskeln muskelaufbau muskelabbau fettverbrennung
fettabbau gewichtsverlust gewichtsabnahme gewichtszunahme essgewohnheiten ernaehrungsplan ernaehrungstagebuch
kalorienzaehler kalorienrechner naehrwerttabelle naehrwerte naehrstoffe vitalstoffe mikronaehrstoffe makronaehrstoffe
ballaststoffe sekundaere pflanzenstoffe antioxidantien freie-radikale oxidativer-stress entzuendungshemmend
immunstaerkung abwehrstaerkung erkaltungsvorbeugung grippaler-infekt grippeimpfung reiseimpfung malaria-prophylaxe""")
_p(4, "kw_health_body", "身体各科：牙科、眼科、皮肤、妇产、骨科、康复", """
zahn zaehne zahne dental dentist dentists zahnarzt zahnarzte zahnaerzte zahnarztpraxis zahnklinik zahnmedizin kiefer
kieferorthopaedie orthodontie implantat implantate zahnimplantat prothese prothesen zahnersatz krone kronen bruecke
fuellung karies parodontose parodontitis zahnfleisch wurzelbehandlung weisheitszahn zahnreinigung bleaching zahnspange
auge augen eye eyes optik optiker optometrist ophthalmologie augenarzt augenaerzte augenklinik sehtest brille brillen
glasses kontaktlinsen contactlenses linse linsen lasik fehlsichtigkeit kurzsichtigkeit weitsichtigkeit astigmatismus
grauerstar katarakt glaukom netzhaut makula blind blindheit sehbehinderung hoeren horen hearing ear ears ohr ohren hno
hals nase nasen audiologie hoergeraet hoergeraete gehoer gehoerlos taub taubheit schwerhoerig tinnitus schwindel
gleichgewicht haut skin dermatologie dermatologe hautarzt hautaerzte hautklinik haar haare hair friseur friseure barber
rasur bart beard haarausfall haartransplantation glatze peruecke nagel naegel nails manikuere pedikuere kosmetik
kosmetikerin gynaekologie gynakologie frauenheilkunde frauenarzt frauenaerzte geburtshilfe geburtsklinik kreisssaal
hebamme urologie urologe urologen nieren kidney niere blase harnwege prostata impotenz erektile sexualitaet sexualitat
sex sexual sexualtherapie sexualberatung orthopaedie orthopadie orthopaede orthopaeden knochen bones bone gelenk
gelenke joints knie knee huefte schulter ruecken wirbelsaeule bandscheibe bandscheibenvorfall arthrose arthritis rheuma
rheumatologie gicht osteoporose knochenbruch fraktur verletzung verletzungen injury injuries wunde wunden narbe narben
verbrennung brandwunde erstehilfe erste-hilfe firstaid notfallmedizin notarzt rettungsdienst rettungswagen krankenwagen
notruf physiotherapie physiotherapeut physio krankengymnastik manualtherapie chiropraktik chiropractic osteopathie
massage lymphdrainage rehabilitation reha rehaklinik kurklinik pflege pflegeheim pflegedienst pflegeversicherung
krankenpflege altenpflege seniorenpflege hauspflege pflegeberatung pflegestufe pflegegrad hospiz hospice palliativ
palliativmedizin palliativpflege sterbebegleitung sterbehilfe euthanasia patientenverfuegung vorsorgevollmacht betreuung
betreuer behindertenhilfe eingliederungshilfe fruehfoerderung logopaedie ergotherapie ergotherapeut sprachtherapie
sprechtherapie atemtherapie musiktherapie kunsttherapie tanztherapie spieltherapie hypnose biofeedback tierarzt
tierarzte tierklinik veterinaer veterinar vet vets veterinary haustierarzt kleintierpraxis pferdepraxis notdienst
tiernotdienst impfung entwurmung kastration sterilisation hundekrankheiten katzenkrankheiten tierkrankheiten zoonosen
tollwut staupe parvovirose nutztiere haustiere kleintiere heimtiere exoten reptilien voegel fische aquarium terrarium
bienen imkerei imker honig pollen propolis wachs kerze candle candles seife soap naturkosmetik biokosmetik
zahnpflege zahnseide zahnbuerste zahnbürste mundwasser zahnstein zahnfleischentzündung zahnfleischbluten
wurzelkanalbehandlung zahnextraktion zahnziehen milchzähne milchzaehne kinderzähne kinderzaehne zahnspangen
kiefergelenk knirschen bruxismus schnarchschiene zahnprothese zahnbruecke zahnkrone zahnfüllung zahnfuellung
augenlaser augenoperation netzhautablösung netzhautabloesung diabetische-retinopathie makuladegeneration
trockene-augen bindehautentzündung bindehautentzuendung gerstenkorn hagelkorn augentropfen ohrtropfen ohrentzuendung
ohrenentzuendung mittelohrentzuendung schwerhoerigkeit hoerverlust hörverlust gehoergang gehoergangsentzuendung
nasennebenhoehlen nasennebenhöhlen sinusitis schnupfentropfen nasenspray halsschmerzen halsentzuendung halsentzündung
mandelentzuendung mandelentfernung stimmband stimmbandentzuendung heiserkeit hautarztpraxis hautkrebs hautvorsorge
muttermal leberfleck melanoom basalzellkarzinom spinozelluläres-karzinom aknebehandlung rosazea couperose
haarausfallbehandlung haartransplantation haarverpflanzung perueckenversorgung friseurmeister friseursalon
barbershop herrenfriseur damenfriseur haarverlaengerung haarverlängerung haare-faerben haarefaerben dauerwelle
manikuere-nagelstudio nagelstudio nagelpflege nageldesign fusspflege fusspflegepraxis podologie medizinische-fusspflege""")
# ------------------------------------------------------------------ Home (5)
_p(5, "kw_home_realestate", "房产：房屋、公寓、租赁、物业", """
home homes haus haeuser house houses hogar maison casa case thuis wonen woon wohnen wohnung wohnungen apartment apartments
flat flats wg zimmer room rooms rent rental rentals miete mieten mietwohnung vermietung vermieter immobilien immobilie
immo realestate estate estates property properties grundstueck grundstuecke hausverwaltung propertymanagement hypothek
mortgage baufinanzierung hauskauf wohnungskauf eigentum eigentumswohnung einfamilienhaus mehrfamilienhaus reihenhaus
doppelhaus bungalow villa villen ferienhaus ferienwohnung hausboot wohnbau baugrundstueck bebauungsplan bauantrag
baugenehmigung grundbuch grundbuchamt makler immobilienmakler immobilienbuero immobilienportal wohnungsbau
wohnungsbaugesellschaft baugesellschaft wohngeld wohnungsamt mietrecht mietvertrag mieterbund hausordnung nebenkosten
betriebskosten kaution mietkaution umzug umzugsfirma umzugsunternehmen moving relocation lagerung storage selfstorage
moebeltransport einlagerung haushaltsaufloesung entruempelung raeumung wohnungsaufloesung nachlass erbengemeinschaft
erbschaft testament schenkung grundsteuer grunderwerbsteuer eigenbedarf zwangsversteigerung versteigerung auktion
immobilienauktion weg eigentuemergemeinschaft wohnungseigentuemer bauverein siedlung siedlungsbau genossenschaft
wohnungsgenossenschaft baugruppe bauherren bauherr bautraeger projektentwicklung projektentwickler
immobilienentwicklung quartier quartiersentwicklung stadtentwicklung stadtsanierung dorferneuerung dorfentwicklung
landhaus bauernhaus resthof hof hofgut gutshof herrenhaus schloss burg muehle muhle scheune scheunen stadthaus
penthouse loft maisonette gartenhaus garage carport stellplatz tiefgarage keller dachboden speicher anbau aufstockung
wintergarten terrasse balkon loggia garten grundstueck einfahrt zaun hecke mauer pavillon gewachshaus treibhaus
hochbeet beet beete rasen rasenmaeher rasenroboter bewaesserung sprinkler brunnen brunnenbau pumpen teich teichbau
pool pools schwimmbad swimmingpool whirlpool sauna dampfbad solarium terrassenbau pflaster pflastern pflastersteine
naturstein steinarbeiten gartenbau gartenpflege landschaftsbau landschaftsgaertner gartencenter baumschule gaertnerei
blumen blume flower flowers florist floristik blumenladen blumenversand pflanzen pflanze plant plants stauden staude
gehoelze strauch baeume baum obstbaum obstbaeume beeren beere erdbeeren himbeeren brombeeren johannisbeeren
stachelbeeren reben weinreben kletterpflanzen rankgitter pergola rosen rose rosenpflege tulpen narzissen krokusse
dahlien gladiolen lilien sonnenblumen lavendel kraeuter kraeutergarten gemuese gemueseanbau salat tomaten gurken
karotten moehren radieschen erbsen bohnen kartoffeln kuerbis zucchini auberginen paprika chili knoblauch zwiebeln
lauch sellerie fenchel spargel rhabarber kompost kompostierung humus erde blumenerde duenger duengung mulch torf
pflanzenschutz schaedlinge schaedlingsbekaempfung unkraut unkrautvernichter schnecken blattlaeuse ameisen wespen
hornissen bienen insekt voegel vogelhaus vogelfutter nistkasten fledermaeuse igel maus maeuse ratten wuehlmaeuse marder
fuchs waschbaer reh hase kaninchen wild jagd jagen jaeger angler angeln fischen fischer fischerei fischereiverein
fischereischein angelkarte angelteich forellenteich fischteich""")
_p(5, "kw_home_improve", "家居装修：建筑、翻新、家具、装饰、水电", """
bauen bau build building builder builders hausbau selbstbau eigenbau renovierung renovieren renovation remodel
remodeling sanierung sanieren modernisierung modernisieren umbau umbauen ausbau innenausbau trockenbau einrichtung
einrichten interior moebel muebel furniture moebelhaus dekoration deko decoration dekor wohndesign homedesign
home-design wohnen raumgestaltung raumdesign innendesign interiordesign kueche kuechen kitchen kitchens kuechenbau
kuechenstudio bad baeder bathroom bathrooms badrenovierung badsanierung dusche duschkabine badewanne wanne wc toilette
sanitaer sanitaerinstallation fliesen fliesenleger tile tiles boden bodenbelag floor flooring parkett parquet laminat
teppich teppiche carpet carpets linoleum kork vinyl fenster window windows fensterbau fenstermontage tueren door doors
tuer haustuer dach roof roofs dachdecker dachdeckung dachsanierung dachfenster dachausbau gaube wand walls wall farbe
farben paint painting maler malerarbeiten malerbetrieb tapezieren tapete tapeten wallpaper putz putzarbeiten verputzen
gips gipskarton rigips stuck stuckateur beleuchtung lighting licht lampe lampen leuchten leuchte gluehbirne led leds
schalter steckdose steckdosen elektro elektrik elektriker elektroinstallation sicherung sicherungskasten verteiler kabel
kabelverlegung netzwerk antenne sat satellit heizung heating heizungsbau heizungsanlage heizkoerper fussbodenheizung
waermepumpe warmepumpe gasheizung oelheizung pellets pelletheizung kamin kaminofen ofen kachelofen schornstein
schornsteinfeger kaminkehrer klima klimaanlage airconditioning klimatisierung lueftung luftung ventilation ventilator
dunstabzug abluft zuluft waermerueckgewinnung solaranlage solarthermie photovoltaik schloss schloesser lock locks
schluessel key keys tresor safe sicherheitstechnik alarmanlage videoueberwachung kamera rauchmelder brandmelder
feuerloescher loeschwasser hausmeister hausmeisterservice facility facilitymanagement gebaeudereinigung reinigung
reinigungsfirma reinigungsservice putzen putzfrau putzmittel waschen waesche laundry buegeln waschmaschine trockner
geschirrspueler haushaltsgeraete haushaltsgeraet elektrogeraete kuehlschrank kuehltruhe herd backofen mikrowelle
kaffeemaschine staubsauger staubsaugerroboter buegeleisen haushalt household haushaltswaren haushaltsbedarf muell
muelltonne abfall abfallwirtschaft entsorgung wertstoff wertstoffhof recycling recyclinghof sperrmuell gelber sack
altpapier altglas altkleider elektroschrott schrott kompost gruenschnitt gartenschnitt laub schnee schneeraeumen
winterdienst streugut salz heizkosten energiekosten stromverbrauch wasserverbrauch energieberatung energieausweis
gebaeudeenergie daemmung waermedaemmung isolierung isolierglas fensterdichtung dichtung dichtungen silikon acryl
montage montageservice handwerker handwerk handwerksbetrieb handwerkskammer innung meisterbetrieb werkzeug werkzeuge
tools tool baumarkt baumaerkte diy doityourself heimwerken heimwerker selbstmachen basteln bastel bastelecke
modellbau werkbank werkstatt werkstaette garage carport gartenhaus schuppen zaun zaunbau zaeune tor tore toranlagen
rolltor sektionaltor markise markisen rollladen rolllaeden jalousie jalousien rollo rollos vorhang vorhaenge gardine
gardinen textilien kissen decken bettwaesche bett betten matratze matratzen schlafzimmer wohnzimmer esszimmer
kinderzimmer arbeitszimmer flur diele treppe treppen treppenbau gelaender handlauf aufzug lift barrierefrei
barrierefreiheit altengerecht seniorengerecht behindertengerecht treppenlift hublift rampen rampe""")
_p(5, "kw_home_cooking", "烹饪与食谱", """
kochen cook cooking koche kueche kitchen rezepte rezept recipe recipes ricette recetas recettes recepten przepisy backen
bake baking baeckerei baecken kuchen cake cakes torte torten dessert desserts nachtisch suessspeise eis eiscreme
speiseeis schokolade chocolate bonbon bonbons praline pralinen keks kekse cookies cookie plaetzchen brot bread broetchen
baguette croissant pizza pizzeria pasta nudeln noodle noodles spaghetti lasagne risotto paella tapas sushi sashimi
ramen curry indisch indian chinesisch chinese thai thailaendisch vietnamesisch koreanisch japanisch japanese
mexikanisch mexican texmex burger hamburger cheeseburger pommes fries chicken haehnchen huhn gefluegel pute truthahn
ente duck gans goose schwein pork rind beef kalb veal lamm lamb schaf fisch fish meeresfruechte seafood krabben shrimp
garnelen hummer lobster muscheln mussels austern oysters kaviar caviar wurst sausage schinken ham salami speck bacon
aufschnitt kaese cheese quark joghurt yogurt butter sahne cream milch milk eier egg eggs ei mayonnaise senf mustard
ketchup essig vinegar oel olivenoel sonnenblumenoel raps gewuerze spices spice kraeuter herbs salz pfeffer pepper zucker
sugar honig honey marmelade jam konfituere einkochen einmachen canning konservieren fermentieren fermentation sauerkraut
kimchi brotbacken sauerteig sourdough hefe yeast mehl flour getreide muesli haferflocken oats cornflakes cerealien
fruehstueck breakfast mittagessen lunch abendessen dinner abendbrot vesper kaffee coffee tee tea kakao cocoa saft juice
smoothie limonade lemonade wasser water mineralwasser bier beer wein wine sekt champagner champagne prosecco cocktail
cocktails longdrink schnaps schnaepse likoer liqueur whisky whiskey rum gin wodka vodka tequila absinth grappa obstler
kraeuterlikoer gluehwein punsch bowle kinderpunsch grillen grill grills bbq barbecue smoker smoking holzkohle kohle
briketts anzuender grillrost grillrezepte grillsaucen marinade marinaden beize beizen rub rubs braten schmoren
duensten dampfgaren dampfkochtopf schnellkochtopf wok pfanne topf toepfe backofen herd mikrowelle kuechenmaschine mixer
blender stabmixer kuechenwaage kochbuch kochbuecher cookbook cookbooks kochkurs kochkurse kochschule kochshow
kochsendung kochblog foodblog foodblogs kuechenblog essen food speisen gerichte gericht menue menu speiseplan
wochenplan ernaehrungsplan mealplan mealprep vorkochen einfrieren tiefkuehlen aufwaermen resteverwertung nachspeise
vorspeise beilage beilagen sauce saucen sosse sossen dressing dressings vinaigrette pesto hummus guacamole salsa
chutney relish aioli remoulade hollandaise bechamel bolognese carbonara tiramisu gelato sorbet mousse creme brulee
pudding milchreis apfelstrudel lebkuchen stollen zimtsterne kokosmakronen bienenstich streuselkuchen kaesekuchen
marmorkuchen zitronenkuchen schokokuchen obstkuchen erdbeerkuchen pflaumenkuchen rhabarberkuchen apfelkuchen
birnenkuchen kirschkuchen pfirsichkuchen bananenbrot zucchinibrot kuerbisbrot moehrenbrot nussbrot saatenbrot
vollkornbrot roggenbrot dinkelbrot weizenbrot mischbrot schwarzbrot graubrot weissbrot toastbrot""")
_p(5, "kw_home_pets", "宠物与动物", """
haustier haustiere pet pets tier tiere animal animals hund hunde dog dogs katze katzen cat cats pferd pferde horse
horses reiten reiter reitverein reitschule reitunterricht pferdehof gestuet zucht zuechten zuechter zuchtverein
hundeerziehung hundeschule hundetrainer hundeausbildung welpen welpenschule hundeplatz hundeverein hundesport
hundefutter hundehaltung hundeversicherung katzenfutter katzenhaltung katzenzucht katzenverein kater kaninchen rabbit
rabbits hasen hase hamster meerschweinchen ratte ratten maus maeuse chinchilla frettchen ferret papagei parrot sittich
wellensittich kanarienvogel kanari vogel voegel bird birds vogelzucht vogelhaltung vogelhaus voliere huhn huehner
chicken chickens henne hahn rooster gefluegel ente enten duck ducks gans gaense goose pute puten truthahn wachtel
wachteln quail fasan pheasant taube tauben pigeon dove brieftaube brieftauben aquarium aquaristik aquarien fisch fische
fish fishes zierfisch zierfische guppy guppys neon diskus buntbarsch buntbarsche wels welse salmler barbe barben
kampffisch betta koi karpfen carp goldfisch goldfische garnele garnelen shrimp krebse krabben schnecken muscheln
terrarium terraristik reptil reptilien schlange schlangen snake snakes eidechse eidechsen lizard gecko geckos
chamaeleon leguan iguana schildkroete schildkroeten turtle tortoise frosch froesche frog kroete molch salamander
axolotl vogelspinne spinne spinnen tarantel skorpion skorpione insekt insekt insects kaefer beetle schmetterling
schmetterlinge butterfly butterflies biene bienen bee bees imkerei imker imkerverein bienenstock beute honig honey
wachs propolis pollen gelee ameise ameisen ant ants wespe wespen hornisse hornissen hummel hummeln libelle libellen
heuschrecke grille zikade wanzen floh floehe zecke zecken milbe milben laus laeuse wurm wuermer regenwurm schnecke
nacktschnecke stall weide koppel auslauf hundewiese hundepark tierheim tierschutz tierschutzverein tierfreunde
tierliebe tierhaltung tierpflege tiersitter hundesitter katzensitter tierpension hundepension katzenpension
tiervermittlung tieradoption hundevermittlung katzenvermittlung welpenausstellung hundeausstellung katzenausstellung
tierausstellung tiermarkt tierboerse viehmarkt bauernmarkt pferdemarkt pferdeauktion pferdehandel pferdekauf
pferdeverkauf pferdeversicherung pferdefutter reitbekleidung reitstiefel reithelm sattel saettel trense zuegel
steigbuegel reitgeraet reithose reitjacke reitturnier springreiten dressurreiten voltigieren fahrsport kutsche
kutschen planwagen schlitten hundeschlitten schlittenhunde agility obedience mantrailing jagdhund jagdhunde
gebrauchshund huetehund schaeferhund labrador retriever dackel terrier schnauzer pudel chihuahua mops bulldogge boxer
dobermann rottweiler husky malamute samojede shiba akita corgi beagle cocker spaniel setter pointer windhund
greyhound whippet borsoi afghan saluki mastiff bernhardiner berner sennenhund entlebucher appenzeller""")
_p(5, "kw_home_family", "家庭与育儿：家庭、父母、婴幼儿、节日", """
familie familien family families familia famille parenting eltern elternteil parents parent mutter muetter mother moms
mom mama vater vaeter father dad papa baby babys babies saeugling saeuglinge kleinkind kleinkinder toddler toddlers kinder
child children kind kids kid jugend jugendliche youth young junior teen teens teenager schwangerschaft pregnancy schwanger
geburt birth entbindung hebamme stillen breastfeeding stillzeit windeln windel diapers diaper nappy wickeln wickel
kinderwagen buggy kinderbett babybett hochstuhl kinderstuhl babyausstattung babysachen babykleidung babyspielzeug
babynahrung babybrei beikost schnuller pacifier flasche babyflasche kita krippe kindergarten kindergaerten vorschule
preschool kinderbetreuung kinderpflege tagesmutter tagespflege kinderhort hort schulkind schulkinder einschulung
schulranzen schultuete hausaufgaben homework nachhilfe tutoring kindergeburtstag geburtstag birthday kinderfest
kinderparty party partys feier feiern celebration einladung einladungen invitation invitations geschenk geschenke gift
gifts present presents hochzeit wedding weddings heirat heiraten ehe marriage verlobung engagement trauung standesamt
braut bride brautkleid brautmoden hochzeitskleid hochzeitsanzug trauringe eheringe hochzeitsringe hochzeitsplanung
hochzeitsfotograf hochzeitsmusik hochzeitslocation hochzeitsreise flitterwochen honeymoon scheidung divorce trennung
getrennt alleinerziehend alleinerziehende single singles partner partnerschaft beziehung beziehungen relationship
relationships liebe love verliebt flirt dating date dates valentinstag valentine muttertag vatertag kindertag
weltkindertag nikolaus weihnachten christmas xmas advent adventskalender christkind weihnachtsmann santa claus
weihnachtsgeschenke weihnachtsmarkt weihnachtsbaum krippenspiel silvester newyear feuerwerk raketen neujahr
dreikoenige sternsinger rosenmontag karneval carnival fasching fastnacht fasnacht ostersonntag ostern easter osterhase
ostereier osterfeuer christi himmelfahrt pfingsten pentecost erntedank thanksgiving halloween kuerbisfest kuerbis
geister grusel spuk hexen martinstag sankt martin laterne laternen weihnachtsfeier weihnachtsfest familienfeier
familienfest familientag familienurlaub familienreise familienhotel familienzeit familienleben familienplanung
kinderwunsch adoption adoptiv pflegefamilie patenschaft paten patenkind taufe taufpaten kommunion konfirmation firmung
jugendweihe abschlussfeier abitur abiturient abiturienten zeugnis zeugnisse elternbrief elternbeirat elternvertretung
schuleltern kindergartenplatz kitaplatz hortplatz spielplatz spielplaetze kinderpark kinderwelt kinderland kinderdorf
kinderheim kinderhaus kindergruppe kinderrippe krabbelgruppe krabbelstube muettercafe muettertreff elterncafe elterntreff
elterngruppe elternrat elternhilfe elternbildung erziehung erziehungsberatung erziehungsstil erziehungstipps
erziehungsratgeber kindererziehung kinderpsychologie kindergartenpaedagogik fruehpaedagogik kinderbildung
kinderfoerderung kinderentwicklung entwicklungspsychologie sprachentwicklung sprachfoerderung logopaedie ergotherapie
fruehfoerderung mobilitaetserziehung verkehrserziehung schwimmkurs schwimmunterricht musikunterricht musikschule
kunstunterricht malkurs kindertanz kinderballett kinderturnen kinderschwimmen kinderfussball kindergeburtstag
kinderfreizeit ferienlager feriencamp summercamp kidscamp jugendcamp zeltlager freizeit freizeiten jugendfreizeit
kinderfreizeit familienfreizeit spielmobil spielraum spielzimmer kinderzimmer kinderbett kinderhochstuhl kindersitz
kindersicherung kinderschutz kinderunfall kinderkrankheiten kinderarzt kinderarzte kinderklinik kinderheilkunde
kinderpflege kinderbetreuung kindererziehung kinderernaehrung kinderschuhe kinderkleidung kindermode kinderfahrrad
kinderroller dreirad kinderhelm schulrucksack schultasche maeppchen stifte stift bleistift buntstifte filzstifte
wachsmaler knete kneten basteln bastel bastelecke bastelideen basteltipps malen malvorlagen ausmalbilder ausmalen
mandala mandalas kinderlieder kinderreime abzaehlreime kinderwitze witze kindergebete kinderbibel kinderbuch
kinderbuecher kinderzeitschrift kindermagazin kinderfilm kinderkino kindertheater kindermusical kinderkonzert
kinderzirkus kinderfest kinderflohmarkt kinderbasar babyflohmarkt babymarkt babybasar babyschwimmen babymassage
babykurs babygymnastik elternkurs geburtsvorbereitung rueckbildung wochenbett haushaltshilfe familienhilfe
familienberatung familienstellen familienzentrum familienhaus familienkreis familienrat familienrecht familiengericht
jugendamt jugendhilfe jugendschutz kinderjugendhilfe jugendpsychiatrie jugendpsychotherapie schulpsychologie
schulberatung bildungsberatung erziehungsberatungsstelle beratungsstelle familienberatungsstelle profamilia donum vitae
frauenberatung frauenhaus frauennotruf maennerberatung kinderjugendtelefon sorgentelefon kummertelefon kummerkasten
kinderbriefkasten kinderrechte kinderkonvention kinderhilfswerk kinderhilfe kindernothilfe kinderhospiz
kinderpalliativ sternenkind sternenkinder fehlgeburt totgeburt trauer trauerbegleitung trauergruppe hospiz""")
# --------------------------------------------------------- Kids and Teens (6)
_p(6, "kw_kids_core", "儿童与青少年核心词", """
kids kid kinder child children kind teens teen teenager jugend jugendliche youth young junior bambini bambino ninos nino
enfants enfant criancas crianca dzieci dziecko kinderen barn ungar kindje kindjes jongeren jeugd jeunesse giovani giovane
adolescentes adolescente adolescent youngpeople youngadults kinderwelt kinderzeit kinderhilfe kidsworld kidz kinderland
kinderdorf kinderhaus kidsclub kidsworld kinderschutz kinderrechte kinderhilfe kinderhospiz kindernothilfe kinderhilfswerk
kinderstiftung kinderfonds kinderspende kinderpatenschaft kinderbriefkasten kummerkasten kinder-kinder kinderkinder
kinder-und-jugendliche kinderundjugendliche kids-and-teens kidsandteens teenworld teenseite teenmagazin teenblog
jugendseite jugendmagazin jugendblog jugendportal jugendforum jugendtreff jugendhaus jugendclub jugendzentrum
jugendherbergswerk jugendwerk jugendring jugendparlament jugendszene jugendkultur jugendsprache jugendmode
jugendbuch jugendliteratur jugendfilm jugendmusik jugendtheater jugendsport jugendfußball jugendfussball
jugendgruppe jugendverband jugendverein jugendorganisation jugendbewegung jugendpflege jugendhilfe jugendamt
jugendpsychologie jugendpsychiatrie jugendpsychotherapie jugendberatung jugendhilfeeinrichtung""")
_p(6, "kw_kids_school", "学校与学习（儿童视角）", """
school schule schulen klasse klassen classroom kindergarten kindergaerten vorschule preschool grundschule elementary
primaryschool schulkind schulkinder schueler schuler pupils student students kita krippe hort schulhof schulranzen
schultasche schulrucksack schultuete schulbuecher schulbuch schulheft schulaufgaben hausaufgaben homework nachhilfe
tutoring lernen lernspiele lernspiel lernhilfe lernmaterial educational education bildung schulbildung schulzeit
schulalltag schulweg schulbus schulessen schulhof schulfest schulfeier schulchor schulband schultheater schulradio
schulzeitung schuelerzeitung schülerzeitung schulprojekt schulprojekte schulreise klassenfahrt klassenausflug
wandertag schullandheim schulferien ferienbeginn schulbeginn einschulung schulantritt schulwechsel schulwechsel
schulabschluss schulentlassung zeugnis zeugnisse noten zensuren klassenarbeit klassenarbeiten pruefung pruefungen
klausur klausuren test tests diktat diktate vokabeln vokabelheft vokabeltraining grammatik rechtschreibung mathe
mathematik sachunterricht heimatkunde kunstunterricht musikunterricht sportunterricht religionsunterricht
ethikunterricht fremdsprachen englischunterricht deutschunterricht lesenlernen schreibenlernen rechnenlernen
einmaleins grundrechenarten geometrieunterricht experimentieren schuelerexperiment schülerexperiment jugend
forscht jugend-forscht schuelerwettbewerb schülerwettbewerb känguruwettbewerb kangaroo mathematikwettbewerb
lesewettbewerb vorlesewettbewerb schueleraustausch schüleraustausch partnerschule partnerschulen schulpartnerschaft
schulpatenschaft schulverein foerderverein schulförderverein elternbeirat schulelternbeirat klassenelternbeirat
schulpsychologie schulberatung schulsozialarbeit schulsozialarbeiter schulbegleitung integrationshelfer""")
_p(6, "kw_kids_activities", "儿童活动：游戏、绘本、手工、营地", """
coloring ausmalen ausmalbilder malvorlagen malbilder basteln bastelideen basteltipps bastelecke geschichten
maerchen fairy tales bedtime stories vorlesen vorlesegeschichten kindergeschichten kindermaerchen kindermärchen
lesen leseratte leseratten buecherwurm bücherwurm kidsbooks kinderbuch kinderbucher kinderbücher bilderbuch
bilderbuecher bilderbücher vorlesebuch vorlesebücher erstlesebuch leselernbuch lesestufe leseraupe leseecke
scouts pfadfinder pfadfindergruppe scout guides jugendclub jugendhaus jugendzentrum youthcenter ferienlager
feriencamp summercamp kidscamp jugendcamp zeltlager spielplatz spielplaetze playground kinderspielplatz
spielmobil spielraum spielzimmer spielhaus spielturm schaukel wippe rutsche klettergeruest klettergerüst
sandkasten planschbecken kinderspiele spielideen spieleideen kinderspiel kinderspiele-spiel kinderspass
kinderspaß kinderspass kinderspiele kinderspielzeug spielzeug toys toy spielwaren spielwarenladen spielwarenhandel
kindergeburtstag kindergeburtstagspiele kindergeburtstagsspiele kindereinladung kindereinladungen kinderschminken
kinderanimation kinderzauberer zauberer fußballschule fussballschule kindersport kinderturnen kindertanzen
kinderballett kinderschwimmen kindermusik kindermusical kindertheater kinderkino kinderfilm kinderfilme
kinderkonzert kindersingen kindermalwettbewerb kindermalkurs kinderkunst kinderkunstwerkstatt kindertöpfern
kindertopfern kinderkeramik kinderkochkurs kinderküche kinderkueche kinderexperiment kinderexperimente
kinderentdecken kindererlebnisse kinderabenteuer abenteuerspielplatz waldkindergarten naturkindergarten
waldspielgruppe spielgruppe spielgruppen krabbelgruppe krabbelstube muettercafe elterncafe elterntreff
kinderchor kindertanzgruppe kinderzirkus zirkusprojekt zirkusschule kinderzirkusschule jugendzirkus
kinderflohmarkt kinderbasar kindersachenflohmarkt kinderkleiderboerse kinderkleiderbörse""")
# ----------------------------------------------------------------- News (7)
_p(7, "kw_news_core", "新闻核心词", """
news nachrichten noticias nouvelles notizie nieuws wiadomosci novosti haber haberler novosti vesti vestnik novine
dnevnik dnevne noviny zpravy zprávy wiadomosci aktualnosci actualites attualita attualite aktuell aktuelle aktuelles
actual current breaking eilmeldung eilmeldungen live liveticker ticker headlines schlagzeilen schlagzeile newsroom
newsdesk newsroom newsportal nachrichtenportal nachrichtenseite nachrichtenmagazin nachrichtensendung
nachrichtensendungen nachrichtenlage nachrichtenüberblick nachrichtenueberblick nachrichtenticker nachrichtenagentur
nachrichtenagenturen newsagency newsagentur newswire pressemitteilung pressrelease pressemeldung pressedienst
pressedienst pressekonferenz pressegespraech pressegespräch pressefoto pressefotos pressebild pressebilder
presseinformation pressemappe presseportal presseverteiler presseverband presserat pressekodex journalist journalisten
journalistin journalismus journalism reporter reporters reporterin redaktion redaktionell editorial editor editors
redakteur redakteurin redaktionsschluss redaktionsplan redaktionssystem nachrichtenredaktion zeitungsredaktion
fernsehredaktion hoerfunkredaktion online-redaktion online-redaktion socialmedia-redaktion""")
_p(7, "kw_news_paper", "报纸杂志与出版周期", """
newspaper zeitung zeitungen periodico diario journal journals magazine magazines magazin zeitschrift zeitschriften
revista rivista presse press journalism gazette gazet herald tribune chronicle courier post daily weekly monthly
quarterly bulletin newsletter newsletters digest roundup briefing lokal lokalnachrichten localnews stadt stadtanzeiger
stadtblatt stadtmagazin stadtzeitung bezirksblatt bezirkszeitung kreisblatt kreiszeitung landkreiszeitung
regionalzeitung regionalblatt regionalmagazin tageszeitung tageszeitungen wochenzeitung wochenzeitungen
wochenblatt wochenblätter monatsmagazin monatszeitschrift quartalszeitschrift jahresmagazin sonderheft sonderbeilage
beilage beilagen magazin heft abo abonnement abonnieren abbestellen leserservice leserbrief leserbriefe leserreise
leserreisen leseraktion leseraktionen leserclub leserforum leserumfrage leserbefragung anzeigenannoncen
kleinanzeigen stellenanzeigen immobilanzeigen traueranzeigen familienanzeigen anzeigenannahme anzeigenschluss
verlag verlage verlagshaus verlagsgruppe zeitungshaus zeitungsgruppe druckerei druckhaus rotationsdruck
zeitungsdruck zeitungszustellung zustellung aboträger abotraeger zeitungsausträger zeitungsaustraeger""")
_p(7, "kw_news_brands", "知名新闻机构与媒体品牌", """
bbc cnn reuters dpa afp ap apnews nytimes washingtonpost guardian telegraph independent dailymail mirror thesun
express times ft economist forbes fortune businessweek bloomberg cnbc wsj marketwatch npr pbs abcnews cbsnews
nbcnews foxnews usatoday latimes nypost chicagotribune bostonglobe sfgate seattletimes denverpost dallasnews
houstonchronicle miamiherald orlandosentinel inquirer philly cleveland detroitnews startribune mercurynews sacbee
sandiegounion washingtontimes thehill politico axios vox slate salon huffpost huffingtonpost buzzfeed vice
dailybeast time newsweek usnews theatlantic newyorker esquire tagesschau tagesschau-heute zdf ard rtl ntv n24
euronews aljazeera dw france24 rfi elpais elmundo lavanguardia abc correodelahoraleonardo corriere repubblica
lastampa ilfoglio lefigaro lemonde liberation nos nu volkskrant telegraaf nrc standaard rp wyborcza gazeta idnes
novinky aktualne index origo hvg blikk dnes pravda sme delo dnevnik blic klix zaman hurriyet milliyet sabah ahaber
trt ria tass interfax izvestia kommersant vedomosti rbk xinhua cctv chinadaily scmp straitstimes
channelnewsasia bangkokpost nation thairath kompas detik tempo inquirer rappler philstar manilatimes thehindu
indiatimes timesofindia hindustantimes ndtv tribune dawn thenews dailymirror theage smh newscomau nzherald stuff
scoop cbc ctv globalnews nationalpost globeandmail thestar news24 iol citizen standardmedia nationafrica punchng
vanguardngr premiumtimes spiegel zeit faz sueddeutsche tagesspiegel welt bild rp-online fnp fr-online
suedwestpresse nordbayern mz-web ln-online shz kn-online haz rponline waz wa.de nwzonline noz fnn hna fnp
merkur tz sz-online srf rts rsi bluewin nzz tagesanzeiger blick ch""")
_p(7, "kw_news_weather_traffic", "天气、交通与生活资讯", """
weather wetter forecast meteo meteorologia klima weatherforecast wetterbericht wettervorhersage wetterwarnung
wetterwarnungen unwetterwarnung unwetter sturm stuerme storm storms hurricane hurricanes tornado tornados cyclone
cyclones typhoon taifun blizzard schneesturm hagel gewitter thunderstorm hochwasser flood floods ueberschwemmung
überschwemmung hochwasserschutz flutwelle tsunami erdbeben earthquake earthquakes beben seismisch hitzewelle
kaeltewelle kältewelle kaeltewelle frost frostwarnung glatteis glatteiswarnung schnee schneefall schnechaos
regen regenfall regenwarnung niederschlag niederschlaege niederschläge luftdruck barometer temperatur temperaturen
grad celsius fahrenheit wind windstaerke windstärke windgeschwindigkeit boeen böen orkan orkanböen orkanboeen
nebel fog smog feinstaub luftqualitaet luftqualität luftverschmutzung ozon ozonwerte uv-index sonnenschein
sonnenstunden regenradar niederschlagsradar wetterradar wetterkarte wettermodelle wetterstation wetterstationen
wettercam wetterkamera webcam-webcam verkehr traffic verkehrslage verkehrsinfo verkehrsinfos verkehrsmeldung
verkehrsmeldungen verkehrsfunk verkehrsfunkmeldungen stau staumeldung staumeldungen stauprognose stauprognosen
stauinfo staukarte verkehrskarte baustelle baustellen baustellenmeldung baustellenmeldungen strassensperrung
straßensperrung strassensperrungen umleitung umleitungen schienenersatzverkehr ersatzverkehr zugausfall
zugausfaelle zugausfälle flugausfall flugausfaelle flugausfälle flugverspaetung flugverspätung
verspaetung verspätung verspaetungen verspaetungsmeldungen pendler pendlerinfo pendlerinfos
oeffentlicher-nahverkehr öffentlicher-nahverkehr oepnv öpnv nahverkehr fernverkehr""")
# ------------------------------------------------------------ Recreation (8)
_p(8, "kw_travel", "旅行与度假", """
travel reise reisen reisebuero reisebüro viaje viajes voyage voyages viaggio viaggi viagem viagens reis reizen vakantie
vacance vacances vacation vacations urlaub ferien holiday holidays ferie ferienwohnung ferienhaus tour tours touren
ausflug ausfluege excursion trip trips daytrip rundfahrt rundreise kreuzfahrt cruise kreuzfahrtschiff kreuzfahrten
backpacking backpacker rucksack interrail railpass sightseeing staedtereise städtereise citytrip city-trip
staedtetrip städtetrip lastminute last-minute pauschalreise pauschalreisen allinclusive all-inclusive flugreise
weltreise worldtrip reisefuehrer reiseführer guidebook travelguide lonelyplanet tripadvisor booking bookings
reservierung reservation urlaubsangebote urlaubsreise urlaubsplanung urlaubsziel urlaubsziele reiseziel reiseziele
reisetipps reisebericht reiseberichte reiseblog reiseblogs reisemagazin reiseportal reiseveranstalter reiseagentur
reisegutschein reiseversicherung reisegepaeck reisegepäck reiseapotheke reiseimpfung reisewarnung reisewarnungen
sicherheitshinweise einreisebestimmungen visum visa impfpass flughafeninfo flughafeninformationen
ferienkalender ferientermine schulferien ferienbeginn ferienende brueckentage brückentage feiertage feiertagskalender""")
_p(8, "kw_lodging", "住宿与营地", """
hotel hotels motel hostel hostels jugendherberge jugendherbergen herberge herbergen pension pensionen gasthaus
gasthof gasthoefe gasthöfe bedandbreakfast bnb resort resorts ferienwohnung ferienwohnungen ferienhaus ferienhaeuser
ferienhäuser ferienzimmer ferienappartement ferienappartements apartmenthotels aparthotel boardinghouse
gastehaus gästehaus gastehaeuser gaestehaeuser gastehäuser pensionat hotelzimmer hotelbuchung hotelreservierung
hotelbewertung hotelbewertungen hoteltest hoteltests hotelsuche hotelvergleich hotelangebote hotelangebot
hotelkette hotelketten hotelgruppe hoteliers hotelier hotelbetrieb hotelfachfrau hotelfachmann hotelausbildung
hotelmanagement hotelgewerbe gastgewerbe gastwirt gastwirte unterkunft unterkuenfte unterkünfte uebernachtung
übernachtung uebernachtungen uebernachtungsmöglichkeiten uebernachtungsmoeglichkeiten zimmervermittlung
zimmerbuchung zimmerpreise zimmerausstattung fruehstueck frühstück fruehstuecksbuffet halbpension vollpension
all-inclusive-urlaub camping camp campen camper campingplatz campingplaetze campingplätze zeltplatz zeltplaetze
zeltplätze zelt zelte tent tents caravan caravans wohnmobil wohnmobile wohnwagen wohnwagencamping stellplatz
stellplaetze stellplätze campingausruestung campingausrüstung campingleben campingurlaub campingreise
campingfuehrer campingführer campingplatzverzeichnis glamping""")
_p(8, "kw_transport", "交通出行：航空、铁路、公路、自行车", """
flug flight flights fliegen flugzeug airplane aircraft aviation flughafen airport airports flughafeninfo
flughafentransfer flughafenzubringer flughafenparkplatz flughafenbus flughafenhotel fluggesellschaft
fluggesellschaften airline airlines fluglinie fluglinien flugticket flugtickets flugbuchung flugreise
flugreisen flugplan flugplaene flugpläne flugverspaetung flugverspätung flugausfall flugausfaelle
gepaeck gepäck gepaeckbestimmungen gepäckbestimmungen handgepaeck handgepäck fluggepaeck fluggepäck
einchecken check-in boarding passbordkarte sitzplatzreservierung bahn train trains zug zuege züge railway railroad
bahnhof bahnhoefe bahnhöfe bahnreise bahnreisen bahnticket bahntickets bahncard bahnangebote bahnverbindung
bahnverbindungen fahrplan fahrplaene fahrpläne zugfahrplan zugverbindung zugverbindungen zugticket zugtickets
speisewagen schlafwagen liegewagen fernverkehr nahverkehr regionalbahn regionalexpress s-bahn ubahn u-bahn
strassenbahn straßenbahn tram bus busse busreise busreisen busbahnhof bushaltestelle haltestelle haltestellen
fahrrad fahrradfahren bike biking bicycle bicycles cycling radfahren radweg radwege radtour radtouren
fahrradtour fahrradtouren fahrradverleih fahrradhändler fahrradladen fahrradwerkstatt fahrradreifen
fahrradschloss fahrradhelm motorrad motorcycle motorcycles motorbike motorbikes biker bikers motorradfahrer
motorradtour motorradtouren motorradtreffen motorradclub motorradclub motorradwerkstatt motorradzubehoer
motorradhelm motorradbekleidung motorradkette motorradreifen roadtrip road-trip roadtrips strasse straße
strassen strassenkarte landkarte route routes routenplaner routenplanung navigationsgeraet navigationsgerät
navigationssystem fahrgemeinschaft fahrgemeinschaften mitfahrgelegenheit mitfahrzentrale fahren driving
führerschein fuehrerschein fahrerlaubnis fahrschule fahrunterricht fahrstunde fahrprüfung fahrpruefung""")
_p(8, "kw_outdoor", "户外与自然：徒步、登山、水上、露营", """
trekking wandern hike hiking wander wandern wanderung wanderungen wanderweg wanderwege klettern climb climbing kletter
kletterhalle klettern-klettern bergsteigen mountaineering bergtour bergtouren bergfuehrer bergführer berghutte
berghütte berghuetten alpiner verein alpenverein alpen club alpine ski skiing skifahren snowboard snowboarden
rodeln sledding schlittenfahren schneeschuhwandern langlauf langlaufen skiloipe loipe skigebiet skigebiete
skilift liftanlagen seilbahn gondelbahn pisten pistenplan schneebericht schneehöhe schneehoehe lawinen
lawinenwarnung lawinenbericht tauchen dive diving tauch taucher tauchschule tauchgang tauchplatz tauchrevier
tauchbasis tauchshop tauchkurs segeln sail sailing segel segelboot segelboote segelyacht yacht yachts yachtcharter
bootsverleih bootsvermietung boot bootsfahrt bootsfahrt bootsreise bootsreisen bootsurlaub bootstour bootstouren
schifffahrt schiffahrtsgesellschaft fischen fishing angeln angel angler angelrute angelköder angelschein
angelkarte angelteich forellenteich fischteich fischereiverein fischereiverband jagd jagen jaeger jagdrecht
jagdschein jagdgebiet jagdrevier jagdverband jagdhund schiessen schützen shooting schuetzen schützenverein
schiesssport schießsport reiten riding reitweg reitwege pferdehof pferdehaltung outdoor outdoors adventure abenteuer
erlebnisse erlebnis erlebnispark natur nature naturpark nationalpark nationalparks naturschutzgebiet
naturschutzgebiete naturerlebnis naturfreunde naturfreundehaus naturfreundehaeuser wanderheim wanderhuette
wanderhütte schutzhutte schutzhütte rastplatz raststaette raststätte trail trails fernwanderweg
hoehenweg höhenweg kuestenweg küstenweg strand beach playa plage spiaggia meer sea ocean kueste küste coast
insel island isla ile isola eiland gebirge mountains berge alpen alps alpenpanorama gipfel gipfelkreuz
wasserfall wasserfaelle wasserfälle hoehle höhle cave canyon schlucht klamm tal valley fluss river see seen
wald forest waldweg waldpfad walderlebnispfad waldlehrpfad naturlehrpfad baumwipfelpfad kletterwald
hochseilgarten seilgarten klettergarten bouldern boulderhalle bouldern""")
_p(8, "kw_food_drink", "餐饮与酒吧", """
essen food trinken drink drinks bar bars pub pubs kneipe kneipen restaurant restaurants ristorante trattoria
pizzeria cafe kaffee coffee bistro bier beer beers brauerei brewery brauhaus brauereigasthof wein wine wines
winery weingut vineyard vineyards vin vino wijngaard bodega tapas sushi burger grill bbq barbecue weinstube
weinhaus weinbar weinlokal vinothek weinkarte weinprobe weinproben weinverkostung weinfest weintage
biergarten biergärten biergarten bierdeckel bierkrug bierbrauerei braukunst braumeister hausbrauerei
gasthaus gasthof wirtshaus wirtschaft wirtshaeuser wirtshäuser lokal lokale kneipenwirt kneipenwirtin
barkeeper bartender mixen cocktails mixologie cocktailbar cocktailkarte longdrinks weinbar spirituosen
liquor schnapsbrennerei destillerie brennerei obstbrennerei likoerfabrikation weinbrand cognac armagnac
whiskybrennerei whiskybar whiskyclub rumbar ginbar wodkabar speisekarte menue menuekarte speisen karte
tageskarte wochenkarte mittagstisch mittagsmenue abendmenue degus degus-menu kindermenue vegetarisch vegan
vegane kueche vegane-kueche vegetarische-kueche glutenfrei laktosefrei allergiker allergiehinweise
speiseallergene zusatzstoffe naehrwertangaben naehrwerte kalorienangaben fruehstuecksbuffet frühstücksbuffet
brunch mittagsbuffet abendbuffet buffet catering partyservice lieferservice bringdienst bestellservice
reservierung tischreservierung tischbestellung onlinebestellung speisenbestellung""")
_p(8, "kw_hobbies", "业余爱好与收藏", """
hobby hobbies freizeit leisure sammeln sammler sammlerinnen collecting collectors collectibles philatelie
briefmarken stamps stamp sammelbriefmarken briefmarkensammler briefmarkenkatalog briefmarkenhandel
briefmarkenboerse briefmarkenbörse briefmarkentausch briefmarkenausstellung briefmarkenmesse coins muenzen
münzen numismatik muenzkunde münzkunde muenzsammlung münzsammlung muenzhandel münzhandel muenzboerse
muenzkatalog medaillen orden ehrenzeichen abzeichen pins buttons telefonwertkarten telefonkarten sammelkarten
sammelbildchen sticker stickers tradingcards sportkarten baseballkarten fussballkarten sammelalben
modelleisenbahn modelrailway modelleisenbahnen modellbahn modellbahner modellbahnhof modellbauanlage
modellbau modellbau modellflugzeug modellflugzeuge modellhubschrauber modellautos modellschiffe
fernsteuerung rc-modell rc-modelle ferngesteuert ferngesteuerte drohne drohnen quadrocopter kopter
modellbauboerse modellbaumesse modellbauausstellung modellbauverein modellbauclub bastler bastlerinnen
bastelbogen papiermodelle holzmodelle schiffsmodellbau flugmodellbau autodriften slots slotcars
rennbahnen Carrera autorennbahn eisenbahnfreunde eisenbahnverein eisenbahnclub eisenbahngeschichte
bahnfreunde bahnfan eisenbahnfan modelleisenbahnfreunde märklin maerklin fleischmann roco trix
puppen puppensammler puppenmuseum teddybaeren teddybär kuscheltiere stofftiere plueschtiere plüschtiere
mineralien mineraliensammler mineralienboerse mineralienmesse edelsteine kristalle fossilsammler
versteinerungen""")
_p(8, "kw_attractions", "景点与休闲娱乐场所", """
freizeitpark themenpark themenparks amusementpark disneyland phantasialand europapark heidepark moviepark
legoland zooverein zoo zoos tierpark tierparks wildpark wildparks wildgehege gehege safari safaripark
safariwelt vogelpark schmetterlingshaus insektarium aquarium aquarienhaus terrarienhaus reptilienhaus
seewasseraquarium delphinarium delfine seehundstation robbenstation pinguinanlage affenhaus
elefantenhaus giraffenhaus raubtierhaus tropenhaus regenwaldhaus botanischer-garten botanischergarten
botanische-gaerten pflanzenpark stadtpark stadtwald volkspark kurpark schlosspark schlossgarten
gartenlandschaft gartenschau gartenausstellung buga iga lgs seenland seenplatte seengebiet
sehenswuerdigkeiten sehenswürdigkeiten attractions landmarks denkmal denkmaeler denkmäler monument
monuments gedenkstaette gedenkstätte gedenkstaetten gedenkstätten erinnerungsstaette erinnerungsstätte
burg burgen castle schloss schloesser schlösser ruine ruinen festung festungen festungsanlage
festungsmauer stadtmauer stadttor stadttore turm türme tuerme kirchturm aussichtsturm leuchtturm
leuchttuerme leuchttürme windmuehle windmühle windmuhlen windmühlen muehle mühlen mühlenmuseum
freilichtmuseum dorfmuseum heimatmuseum stadtmuseum schlossmuseum burgmuseum klostermuseum
industriemuseum bergbaumuseum bergwerk besucherbergwerk stollen schaubergwerk salzbergwerk
weltkulturerbe unesco unesco-welterbe welterbe welterbestaette welterbestätte kulturdenkmal
kulturdenkmaeler kulturdenkmäler denkmalschutz denkmalpflege bodendenkmal bodendenkmaeler
ausgrabungen ausgrabung archaeologiepark archaeologiepark roemerpark römerpark roemermuseum
römermuseum keltenpark keltenmuseum germanendorf wikingerdorf mittelalterdorf mittelaltermarkt
mittelalterfest ritterspiele ritterspiel turnierfest spectaculum histotainment
veranstaltungen veranstaltung events event termine veranstaltungskalender veranstaltungsplan
veranstaltungsprogramm veranstaltungstipps ausgeh-tipps ausgehtipps freizeittipps freizeitgestaltung
freizeitaktivitaeten freizeitaktivitäten freizeitmoeglichkeiten freizeitmöglichkeiten
ausflugsziele ausflugstipps ausflugsideen wandertipps radtourentipps""")
# ------------------------------------------------------------- Reference (9)
_p(9, "kw_ref_encyclopedia_dict", "百科、词典与翻译", """
reference referenz referencia referentiel riferimenti referentie nachschlagewerk lexikon lexicon encyclopedia
enzyklopaedie enzyklopädie enzyklopadie enzyklopädisch wiki wikipedia wikis wiktionary wikisource wikiquote
wiktionary dictionary dictionaries woerterbuch wörterbuch woerterbuecher wörterbücher dict dict.cc leo pons
langenscheidt duden translation translate uebersetzung übersetzung uebersetzungen traducion traducciones
traduzione traduzioni traduction traductions vertaling vertalingen tlumaczenie tłumaczenie perevod perevody
translator translators interpreter dolmetscher dolmetscherin sprache sprachen language languages idioma idiomas
langue langues lingua lingue taal talen jezyk jezyki język języki sprachkurs sprachkurse sprachunterricht
sprachschule sprachschulen sprachlernen sprachtraining sprachreise sprachreisen sprachaufenthalt
sprachzertifikat sprachpruefung sprachprüfung sprachtest sprachlevel sprachniveau fremdsprache fremdsprachen
zweitsprache muttersprache sprachkenntnisse sprachfertigkeiten vokabeln vokabeltraining vokabelheft
grammatik grammatikregeln grammatikbuch rechtschreibung rechtschreibregeln zeichensetzung satzbau
wortschatz wortschatztraining synonym woerterbuch-suche fremdwoerterbuch fachwoerterbuch fachwörterbuch
abkuerzungen abkürzungen abkuerzungsverzeichnis acronyms akronyme initialen glossar glossare glossaire
glosario glossario thesaurus zitate quotes quotations proverbe sprichwoerter sprichwörter sprichwort
redewendungen idiome idioms sprachgebrauch sprachgeschichte etymologie wortherkunft
enzyklopaedieartikel lexikonartikel wikiartikel nachschlagewerke handbuch handbuecher handbücher
fachbuch fachbuecher fachbücher lehrbuch lehrbuecher lehrbücher schulbuch schulbuecher schulbücher
wissensdatenbank wissensportal wissensdatenbanken wissensnetz wissensgraph""")
_p(9, "kw_ref_education", "教育：学校、大学、课程、学位", """
education bildung educacion educazione enseignement onderwijs oswiata edukacja school schools schule schulen
hochschule hochschulen universitat universität universitaet university universities universite universites
universita universites universidad universidades college colleges campus faculty fakultaet fakultät institut
institute academy akademie berufsschule berufsschulen fachhochschule fachhochschulen fh tu eth oxford cambridge
harvard yale stanford berkeley ucla nyu columbia chicago student students studium studieren studierende
studenten studentin kurs kurse kursus lehrgang lehrgaenge lehrgänge lesson lessons lektion lektionen unterricht
lernen learn learning lernenlernen bachelor master phd doctorate diplom degree abschluss abschlüsse
studiengang studiengaenge studiengänge vorlesung vorlesungen seminar seminars vorlesungsverzeichnis
semester semesters semesterferien pruefungsamt prüfungsamt pruefungsordnung prüfungsordnung pruefung prüfungen
klausur klausuren pruefungsvorbereitung nachhilfe tutoring repetitorium schulung schulungen weiterbildung
weiterbildungen fortbildung fortbildungen ausbildung ausbildungen lehre lehrstelle lehrstellen duales
duales-studium berufsausbildung berufsschulunterricht meisterbrief meisterkurs gesellenbrief gesellenpruefung
ihk handwerkskammer ausbildungsordnung ausbildungsrahmenplan ausbildungsberuf ausbildungsberufe
erziehungswissenschaft paedagogik pädagogik bildungswissenschaft bildungsforschung bildungspolitik
bildungsserver bildungsportal bildungsnetz bildungsangebot bildungsangebote bildungseinrichtung
bildungseinrichtungen bildungstraeger bildungsträger bildungsurlaub bildungsgutschein bildungskredit
bafoeg bafög stipendium stipendien scholarship scholarships foerderung förderung hochschulfoerderung
hochschulförderung hochschulzulassung zulassung immatrikulation einschreibung exmatrikulation
studienplatz studienplaetze studienplätze studienbewerbung bewerbungsfrist nc-fach zulassungsbeschraenkung
hochschulreife fachhochschulreife abitur abiturzeugnis hochschulabschluss universitaetsabschluss
universitätsabschluss promotionsstudium habilitation doktorarbeit dissertation masterarbeit bachelorarbeit
hausarbeit hausarbeiten seminararbeit referat referate pruefungstermine pruefungsfristen
erasmus daad austauschprogramm austauschstudent auslandsstudium auslandssemester
hochschulsport hochschulsportzentrum studentenwerk studentenwohnheim studentenwohnheime
mensa mensen studierendenwerk studierendenausweis studierendenausweis campusleben campusnews
hochschulzeitung hochschulmagazin hochschulradio hochschulsender""")
_p(9, "kw_ref_library_museum", "图书馆、博物馆与档案", """
library libraries bibliothek bibliotheken bibliotheek biblioteca bibliotecas bibliotheque bibliotheques biblioteka
biblioteki knihovna knihovny konyvtar museum museums musee musees museo museos muzeum muzea muzei archive archives
archiv archive archivo archivos catalog katalog kataloge opac bibliothekskatalog bibliotheksverzeichnis
bibliothekssuche ausleihe ausleihen fernleihe fernleihen leihverkehr mahngebuehren mahngebühren
bibliotheksausweis leseausweis lesesaal lesesaele lesesäle leseplatz leseplaetze leseplätze buchbestand
buchbestände medienbestand medienbestände zeitschriftenbestand zeitungsbestand sammlung sammlungen
sonderausstellung sonderausstellungen dauerausstellung dauerausstellungen ausstellungsraum ausstellungsraeume
ausstellungsräume ausstellungskatalog ausstellungskataloge museumsfuehrer museumsführung museumsfuehrungen
museumspaedagogik museumspädagogik museumswerkstatt museumsbesuch museumsfreunde museumsverein
museumsverband museumsdirektor museumsleiter kurator kuratoren kuratorin sammlungsleiter
archivgut archivalien archivbestand archivbestaende archivbestände aktenbestand nachlass nachlaesse
nachlässe familienarchiv stadtarchiv staatsarchiv bundesarchiv landesarchiv kirchenarchiv wirtschaftsarchiv
archivierung archivieren archivgut-recherche findbuch findbücher findbuecher aktenzeichen bestandssignatur
lesesaalplatz benutzerordnung benutzerordnung leseordnung archivordnung
denkmalpflege denkmalschutz denkmalbehoerde denkmalbehörde denkmalrat denkmalverein denkmaltag
denkmalschutzbehoerde denkmalschutzbehörde bodendenkmalpflege bau-denkmalpflege
heimatmuseum heimatmuseum heimatstube heimatverein heimatgeschichte ortsgeschichte stadtgeschichte
regionalgeschichte landesgeschichte""")
_p(9, "kw_ref_history_genealogy", "历史、家谱与传记", """
history geschichte histoire historia storia geschiedenis historie istoriya historie geschichtsforschung
geschichtswissenschaft geschichtsschreibung geschichtsschule geschichtsverein geschichtsunterricht
geschichtskurs geschichtsvorlesung geschichtsseminar historiker historikerin historisch historische
genealogy genealogie genealogisch ancestry familienforschung familienchronik familiengeschichte
stammbaum stammbaeume stammbäume ahnen ahnentafel ahnenforschung ahnenpass ahnenarchiv familienarchiv
familienbuch familienregister kirchenbuch kirchenbuecher kirchenbücher taufbuch traubuch sterbebuch
personenstandsbuch standesamt standesamtsbuch geburtsurkunde heiratsurkunde sterbeurkunde
heraldry heraldik wappen wappenkunde wappenrolle wappenbuch familienwappen flaggen flags fahnen
flaggenkunde vexillologie biografie biographie biographien biography biographies lebenslauf lebenslaeufe
lebensläufe lebensbeschreibung lebensbild erinnerungen memoiren memoir tagebuch tagebuecher tagebücher
briefe briefsammlung briefwechsel zeitzeuge zeitzeugen zeitzeugenbericht oral-history
zeitgeschichte zeitgeschichtlich vorgeschichte urgeschichte urzeit fruehgeschichte frühgeschichte
mittelalter mittelalterlich antike antik roemer römer roemisch römisch griechisch griechenland
byzanz byzantinisch renaissance barock rokoko klassizismus historismus jugendstil
erster-weltkrieg zweiter-weltkrieg weltkrieg weltkriege kriegsgeschichte gefallene gefallenen
kriegsgräber kriegsgraeber kriegsgräberstätten volkstrauertag gedenktag gedenktage
nationalsozialismus ns-zeit ns-verfolgung widerstand widerstandskaempfer widerstandskämpfer
holocaust shoah judenverfolgung kriegsende befreiung kriegsgefangenschaft vertreibung
wiedervereinigung ostpolitik westpolitik bundesrepublik ddr brd""")
_p(9, "kw_ref_maps_time", "地图、时间、邮编与名录", """
maps map karte karten mapa mapas carte cartes cartography kartographie kartografie kartograph atlas atlanten
gazetteer landkarte landkarten strassenkarte strassenkarten wanderkarte wanderkarten radkarte radkarten
seekarte seekarten fliegerkarte stadtplan stadtplaene stadtpläne lageplan lageplaene lagepläne
topografie topographie topografisch topographisch hoehenlinien höhenlinien reliefkarte
geodaten geodateninfrastruktur geoportal geodatenportal geoinformation geoinformationssystem
zeit time timezones zeitzonen zeitzone weltzeituhr weltuhr uhrzeit uhrzeiten kalender calendar
kalendarium jahreskalender monatskalender wochenkalender feiertagskalender schulferienkalender
ferienkalender mondkalender mondphasen sonnenaufgang sonnenuntergang sonnenstand mondstand
gezeiten tide tiden hub tidehub ebbe flut mondfinsternis sonnenfinsternis
postcode postcodes postleitzahl postleitzahlen plz zip zipcodes zipcode postal postalcode
postleitzahlenverzeichnis postleitzahlensuche strassenverzeichnis strassennamen strassennamen
ortsverzeichnis ortsnamen ortsnamensverzeichnis gemeindeverzeichnis gemeindeschluessel
telefonbuch telefonbuecher telefonbücher phonebook phonebooks fernsprechbuch adressbuch adressbuecher
adressbücher whitepages gelbeseiten yellowpages branchenbuch branchenverzeichnis firmenverzeichnis
firmenadressen personensuche personenverzeichnis namensverzeichnis
umrechnung conversion umrechner umrechnen einheiten einheitenumrechner masseinheiten maßeinheiten
waehrungsumrechner währungsumrechner wechselkursrechner masseinheit laengenmasse gewichtseinheiten
temperaturumrechner""")
# --------------------------------------------------------------- Science (10)
_p(10, "kw_sci_core", "科学核心词：研究、实验室、实验", """
science sciences wissenschaft wissenschaften ciencia ciencias scienza scienze wetenschap nauka scientific
forschung forschen forschungseinrichtung forschungsinstitut forschungszentrum forschungsgruppe
forschungsprojekt forschungsprojekte forschungsergebnisse forschungsbericht forschungsfoerderung
forschungsförderung investigacion ricerca recherche onderzoek badania laboratory labor laboratoire
laboratorio laboratori lab labs laborarbeit laborversuch laborversuche experiment experiments
experimentieren versuch versuche versuchsreihe versuchsaufbau versuchsauswertung
naturwissenschaft naturwissenschaften naturwissenschaftlich naturforscher naturforscherin
naturkunde naturgeschichte erkenntnis erkenntnisse theorie theorien hypothese hypothesen
beweis beweise beweisfuehrung beweisführung widerlegung falsifikation verifikation validierung
reproduzierbarkeit reproduktion replikation peer-review peerreview begutachtung gutachten
fachartikel fachaufsatz fachzeitschrift fachjournal fachpublikation publikation publikationen
veroeffentlichung veröffentlichung veroeffentlichungen preprint preprint-server
scientific-journal science-journal naturwissenschaftliche-zeitschrift
schuelerlabor schülerlabor schuelerexperiment schülerexperiment jugend-forscht jugendforsch
jugend-forscht-wettbewerb science-fair sciencefair wissenschaftswettbewerb
buergerwissenschaft bürgerwissenschaft citizen-science citizenscience crowdscience
wissenschaftskommunikation wissenschaftsjournalismus wissenschaftsmagazin wissenschaftsblog
wissenschaftsportal wissenschaftsnetz wissenschaftspreise wissenschaftspreis nobelpreis
nobelpreistraeger nobelpreisträger fields-medaille""")
_p(10, "kw_sci_physics_chem", "物理与化学", """
physics physik fisica physique fizika quantum quanten quantenphysik quantenmechanik relativitat relativität
relativitaet relativity relativitaetstheorie teilchen particle teilchenphysik partikelphysik
atom atoms atomic atomphysik kernphysik nuclear kernkraft atomkraft kernenergie atomenergie
fusion kernfusion fission kernspaltung kernreaktor reaktor beschleuniger teilchenbeschleuniger
collider lhc cern femtometer hadron quark quarks lepton neutrino neutrinen
chemistry chemie chemia chimie chimica quimica chemical chemicals chemisch chemiker chemikerin
molekuel molekül molekuele moleküle molekular element elements periodensystem periodic
reaction reaktion reaktionen chemische-reaktion chemische-reaktionen chemieunterricht chemielabor
chemieexperiment chemieversuch chemiepraktikum chemievorlesung chemiepruefung chemieprüfung
organische-chemie anorganische-chemie physikalische-chemie analytische-chemie biochemie
elektrochemie thermochemie kinetik katalyse katalysator saeure säure base saeuren basen
salz salze ionen ionenbindung kovalente-bindung wasserstoffbruecke wasserstoffbrücke
redoxreaktion oxidation reduktion elektrolyse galvanische-zelle batterie akku
polymer polymere kunststoff kunststoffe monomer makromolekuel makromolekül
kristall kristalle kristallographie kristallgitter gitterstruktur festkoerper festkörper
halbleiter supraleiter supraleitung magnetismus magnetfeld elektromagnetismus
optik licht lichtwellen wellenoptik strahlenoptik laser laserphysik photon photonen
spektroskopie spektrum spektren spektralanalyse massenspektrometrie chromatographie
laborgeraete laborgeräte laborglas laborchemikalien laborbedarf laborausstattung""")
_p(10, "kw_sci_bio", "生物学与生命科学", """
biology biologie biologia biology biologisch biologe biologin genetics genetik genetica gene genes gen
genom genome genomics genomforschung dna rna mrna trna cell cells zelle zellen zellbiologie zytologie
evolution darwin darwinismus evolutionsbiologie evolutionslehre abstammung stammesgeschichte
phylogenie phylogenetik taxonomie taxonomisch systematik systematik
ecology oekologie ökologie ecologia ecologie oekosystem ökosystem ecosystem biodiversity biodiversitaet
biodiversität artenvielfalt species arten artenschutz artenvielfalt naturschutz naturschutzgebiet
conservation habitat lebensraum lebensraeume lebensräume biotop biotope oekoton ökoton
botany botanik botanica botanique botanisch botaniker pflanzenkunde pflanzenbestimmung
flora fauna zoology zoologie zoologia zoologie zoologisch zoologe tierkunde tierbestimmung
microbiology mikrobiologie mikrobiologisch bakterien bacteria bakterium keim keime
virology virologie virus viren virologisch immunologie immunology immun immunologie
epidemiology epidemiologie epidemiologisch infektionsepidemiologie seuchen
neuroscience neurobiologie neurobiology neurobiologisch gehirn brain hirn hirnforschung
nervensystem neuron neuronen synapse synapsen neurochemie neurophysiologie
biochemistry biochemie biochemisch protein proteins proteine enzym enzyme
hormon hormone hormonrezeptor stoffwechsel metabolismus metabolismus
genetic-engineering gentechnik gentechnisch gvo gv-ernaehrung gv-ernährung
klonen klonen cloning stammzellen stammzellenforschung zellkultur gewebekultur
mikroskop mikroskopie microscope lichtmikroskop elektronenmikroskop rasterelektronenmikroskop
preparat praeparat präparat objekttraeger objektträger deckglas faerbung färbung
botanischer-garten herbarium herbar samenbank saatgutbank genbank
tierversuch tierversuche versuchstier versuchstiere tierethik
artenschutzabkommen cites rotes-Liste rote-liste gefaehrdete-arten gefährdete-arten
endangered-species aussterben ausgestorben fossilien""")
_p(10, "kw_sci_earth_env", "地球科学、环境与能源", """
earth erde geology geologie geologia geologie geologisch geologe geologin mineral minerals mineralogie
mineralien rocks gesteine gesteinskunde petrologie petrografie fossil fossils fossilien versteinerungen
archaeology archeologie archaeologie archaeologisch archaeology archeo ausgrabung ausgrabungen
paleontology palaeontologie paläontologie palaeontologisch dinosaur dinosaurs dinosaurier
meteorology meteorologie meteorologia meteorologisch wetterkunde wetterdienst wetterstation
oceanography ozeanographie ozeanografie meereskunde meeresforschung meereswissenschaft
hydrology hydrologie gewaesserkunde gewässerkunde wasserwirtschaft wasserbau wasserkraft
geography geographie geografia geographie geografisch geographisch aardrijkskunde erdkunde
geophysics geophysik geophysikalisch seismology seismologie seismologisch earthquake erdbeben
erdbebenwarte seismograph volcano vulkan vulkane vulkanologie vulkanologisch eruption ausbruch
climate klima klimat klimatologie klimatisch treibhauseffekt greenhouse co2 kohlendioxid
carbon emission emissions emissionen klimawandel klimakrise klimaschutz klimapolitik
umwelt environment environmental umweltschutz umweltpolitik umweltamt umweltbehoerde umweltbehörde
conservation naturschutz naturschutzbehoerde naturschutzbehörde naturschutzverein naturschutzgebiet
renewable erneuerbar erneuerbare-energien solar solarenergie solartechnik photovoltaik photovoltaic
wind windkraft windenergie windrad windraeder windräder windpark windenergieanlage
biomass biomasse biogas biokraftstoff biofuel wasserstoff hydrogen geothermie geothermal
sustainability nachhaltigkeit nachhaltig sostenibilita durabilite duurzaamheid
recycling wertstoffhof wertstoff muelltrennung mülltrennung kreislaufwirtschaft
oekobilanz ökobilanz lebenszyklus life-cycle carbon-footprint co2-fussabdruck co2-fußabdruck
klimaneutral klimaneutralitaet klimaneutralität emissionshandel zertifikatehandel
artenvielfalt bodenschutz bodenerosion wuestenbildung wüstenbildung entwaldung
waldsterben saeuregehalt säuregehalt saurer-regen saurer-regen ozonloch ozonschicht
feinstaub stickoxid stickoxide schwefeldioxid luftverschmutzung luftreinhaltung
gewaesserschutz gewässerschutz trinkwasserschutz grundwasserschutz bodenschutz
laermschutz lärmschutz schallschutz immissionsschutz umweltvertraeglichkeit umweltverträglichkeit
umweltpruefung umweltprüfung umweltverträglichkeitspruefung umweltverträglichkeitsprüfung
umweltgutachten umweltbericht umwelterklaerung umwelterklärung""")
_p(10, "kw_sci_astro", "天文与航天", """
astronomy astronomie astronomi astronomia astronomie astronomisch astronom astronomer astronomin
space weltraum universe universum kosmos cosmos galaxy galaxies galaxie galaxien stern sterne stars
star sternwarte sternwarten planet planets planeten mond moon mars venus jupiter saturn pluto
sun sonne sonnensystem solar-system telescope teleskop teleskope fernrohr fernrohre observatory
observatorium observatorien nasa esa spacex rocket rakete raketen raketenstart satellite satellit
satelliten sat raumstation space-station iss raumfahrt raumfahrttechnik raumfahrtorganisation
raumfahrtbehoerde raumfahrtbehörde weltraumbehoerde weltraumbehörde weltraumorganisation
astro astrophysics astrophysik astrophysikalisch cosmology kosmologie kosmologisch
urknall bigbang urknalltheorie expansion hubsble rotverschiebung kosmische-strahlung
schwarzes-loch schwarze-loecher schwarze-löcher neutronenstern pulsare pulsar quasar quasare
supernova supernovae komet kometen comet comets meteor meteore meteorit meteoriten
sternschnuppe sternschnuppen milchstrasse milchstraße milchstrassensystem andromeda
sternbild sternbilder tierkreis tierkreiszeichen zodiac horoskop astrologie
sonnenfinsternis mondfinsternis finsternis transit bedeckung konjunktion opposition
planetenbeobachtung mondbeobachtung sonnenbeobachtung himmelsbeobachtung himmelsfotografie
astrofotografie astrophotography nachtfotografie milchstrassenfotografie
sternenkarte himmelskarte sternkarte himmelsatlas mondkarte marskarte
raumsonde sonde lander rover landefaehre landefähre landemodul
raketenwissenschaft raketentechnik raketentriebwerk triebwerk schubdüse
schwerelosigkeit mikrogravitation weltraummedizin weltraumrecht
alien ausserirdische außerirdische ausserirdisches leben im-all
exoplanet exoplaneten exoplanetenforschung""")
_p(10, "kw_sci_math", "数学与统计", """
math maths mathematics mathematik mathe matematica matematicas mathematiques wiskunde matematyka
matematico mathematisch algebra geometry geometrie geometria geometrie geometrisch
trigonometry trigonometrie trigonometrisch calculus analysis infinitesimalrechnung
differentialrechnung integralrechnung differentialgleichung differentialgleichungen
statistics statistik statistica statistiques statistisch statistician statistiker
probability wahrscheinlichkeit wahrscheinlichkeitsrechnung stochastik stochastisch
zahl zahlen numbers number zahlentheorie numbertheory primzahl primzahlen prime
topology topologie topologisch logic logik logica logique logisch
set-theory mengenlehre menge mengen combinatorics kombinatorik kombinatorisch
graph-theory graphentheorie graph graphen graphentheoretisch
linear-algebra lineare-algebra matrix matrizen vektor vektoren vektorrechnung
numerik numerische-mathematik numerisch approximation interpolation
optimierung optimizationsproblem lineare-optimierung nichtlineare-optimierung
mathematikunterricht matheunterricht matheaufgaben matheuebungen matheübungen
mathematikuebungen mathematikübungen mathebuch mathebuecher mathebücher
matheformel matheformeln formelsammlung formel formeln
mathematikvorlesung mathematikseminar mathematikpruefung mathematikprüfung
mathematikwettbewerb mathewettbewerb känguru kangaroo-mathematik
bundeswettbewerb-mathematik olympiade mathematik-olympiade
mathematiksoftware geogebra matlab mathematica maple sage
beweis beweise beweisfuehrung beweisführung theorem satz lemmas korollar
axiom axiome postulate konjektur vermutung beweisversuch
bruch brueche brüche bruchrechnung prozentrechnung prozent
dreieck kreis rechteck quadrat wuerfel würfel kugel zylinder kegel
flaeche fläche volumen umfang durchmesser radius
funktion funktionen funktionsgraph kurve kurven
ableitung ableitungen integral integrale grenzwert lim
reihe reihen konvergenz divergenz
wahrscheinlichkeitsverteilung normalverteilung binomialverteilung poissonverteilung
hypothesentest signifikanztest konfidenzintervall p-wert
regression korrelation varianz standardabweichung mittelwert median""")
_p(10, "kw_sci_tech_eng", "技术、工程与材料", """
technology technik technologia technologie technology technologisch technologic
engineering ingenieur ingenieure ingenieurwesen ingenieurwissenschaften ingenieurbueros
ingenieurbüro ingenieurbuero maschinenbau maschinenbauer mechanical mechanik
elektrotechnik elektrotechniker electrical elektronik electronics elektroniker
mechatronik mechatronisch robotik robotiktechnik automation automatisierungstechnik
steuerungstechnik regelungstechnik messtechnik sensorik sensortechnik
materials materialwissenschaft materialwissenschaften werkstoff werkstoffe werkstoffkunde
werkstofftechnik werkstoffpruefung werkstoffprüfung metallurgie metallurgisch
nanotechnology nanotechnologie nanotechnik nano nanotech nanotechnologisch
biotech biotechnologie biotechnik biotechnologisch bioinformatics bioinformatik
verfahrenstechnik prozesstechnik prozessentwicklung prozesstechnik
energietechnik kraftwerkstechnik antriebstechnik getriebetechnik
fabrikplanung produktionsplanung produktionstechnik fertigungstechnik
zerspanungstechnik umformtechnik verbindungstechnik
oberflaechentechnik oberflächentechnik beschichtungstechnik
kunststofftechnik kunststoffverarbeitung kunststoffspritzguss
textiltechnik textilmaschinen textilverarbeitung
drucktechnik druckverfahren druckmaschinen
bautechnik bautechnologie baukonstruktion tragwerksplanung statik
vermessungstechnik geodaesie geodäsie geodatisch
verkehrstechnik fahrzeugtechnik fahrzeugbau fahrzeugentwicklung
luftfahrttechnik raumfahrttechnik schiffbautechnik schiffbau
medizintechnik medizintechnisch biomedizinische-technik
agrotechnik agrartechnik landtechnik
technikerschule techniker schule technikerschulen
technische-akademie technische-hochschule technische-universitaet
technische-universität technikum polytechnikum
invention erfindung erfindungen patent patents patentanmeldung
innovator innovationen innovationsmanagement forschung-entwicklung
entwicklungslabor entwicklungsabteilung prototyp prototypen
konstruktion konstruktionsbuero konstruktionsbüro cad-software
simulation simulationssoftware finite-elemente fem
rapid-prototyping 3d-druck 3ddruck drucker3d""")
_p(10, "kw_sci_research_community", "科研社区与出版", """
arxiv jstor pubmed scholar google-scholar researchgate academia orcid doi crossref
peer-review peerreview preprint preprints open-access openaccess open-science openscience
reproducibility reproducibility-project open-data opendata openresearch
science-journal sciencejournal naturwissenschaftliche-zeitschrift
zeitschrift zeitschriften fachzeitschrift fachzeitschriften journal journals
artikel aufsatz aufsätze paper papers abstract abstracts
zitieren zitat zitate zitierweise zitierstil literaturverzeichnis bibliography bibliografie
literaturdatenbank literaturrecherche fachdatenbank datenbank-recherche
forschungsdatenbank forschungsdaten forschungsdatenmanagement
forschungsfoerderung forschungsförderung forschungsantrag forschungsantraege
drittmittel drittmittelforschung drittmittelprojekt drittmittelprojekte
forschungsgruppe forschungsgruppen forschungsverbund forschungsnetzwerk
forschungsinstitut forschungsinstitute forschungseinrichtung forschungseinrichtungen
wissenschaftsrat wissenschaftsgemeinschaft wissenschaftsgesellschaft
wissenschaftsakademie akademie-der-wissenschaften leopoldina
wissenschaftspreis wissenschaftspreise forschungspreis forschungspreise
nachwuchsfoerderung nachwuchsförderung nachwuchswissenschaftler
doktorand doktoranden promotionsstudent promotionsstudium
postdoc postdocs habilitand habilitanden
konferenz konferenzen kongress kongresse symposium symposien tagung tagungen
vortrag vortraege vorträge vortragsreihe vortragsreihen
kolloquium kollquien seminar seminars
science-communication wissenschaftskommunikation science-slam scienceslam
wissensschaftsmagazin wissenschaftsmagazin populärwissenschaft
populaerwissenschaftlich populärwissenschaftlich
museums-educator museumspaedagogik
planetarium planetarien sternwarte
science-center sciencecenter technorama phaenomenta
naturkundemuseum naturkundenmuseum mineralogisches-museum
geologisches-museum paläontologisches-museum
zoologisches-museum botanisches-museum
schmetterlingshaus insektarium""")
# ------------------------------------------------------------- Shopping (11)
_p(11, "kw_shop_core", "购物核心词：商店、购买、销售、配送", """
shop shops shopping shoppen einkaufen einkauf tienda tiendas loja lojas negozio negozi boutique store stores shoponline
onlineshop onlineshopping webshop webshops webshopping marketplace marktplatz markt market kaufen buy buying kauf
purchase verkauf sale sales discount rabatt gutschein coupon coupons vouchers deal deals angebot angebote offer offers
billig cheap guenstig preis price prices preise preisvergleich pricecomparison geizhals idealo outlet second hand
secondhand gebraucht used refurbished warenkorb cart checkout kasse bestellung order orders versand shipping lieferung
delivery retoure umtausch garantie warranty kundenservice customerservice impressum agb widerruf
onlineshoppen internetkauf internet-shopping versandhandel versandhaus katalogversand katalogbestellung
filialen filiale standorte storelocator oeffnungszeiten öffnungszeiten openinghours
waren warengruppe warengruppen sortiment produktpalette artikelnummer bestellnummer artikelbeschreibung
produktbeschreibung produkttest produkttests testbericht testberichte kaufberatung kauftipps kaufempfehlung
kaufempfehlungen preisvergleichsportal preissuchmaschine preisvergleichsseite shoppingportal shoppingmall
einkaufszentrum einkaufszentren shoppingcenter kaufhaus kaufhaeuser kaufhäuser warenhhaus warenhäuser
einkaufsmarkt einkaufsmaerkte einkaufsmärkte supermarkt supermaerkte supermärkte verbrauchermarkt
verbrauchermaerkte verbrauchermärkte fachmarkt fachmaerkte fachmärkte baumarkt baumaerkte baumärkte
drogeriemarkt drogerie drogerien apothekenmarkt reformhaus naturkostladen biosupermarkt
wochenmarkt bauernmarkt flohmarkt flohmaerkte flohmärkte troedelmarkt trödelmarkt gebrauchtwaren
versandkosten versandkostenfrei lieferzeit lieferzeiten liefertermin versandart versandoption
zahlungsarten zahlungsmoeglichkeiten zahlungsmöglichkeiten rechnungskauf vorkasse nachnahme paypal
kreditkarte lastschrift ratenzahlung finanzierung kauf auf-rechnung kauf-auf-rechnung
geschenkgutschein geschenkgutscheine gutscheincodes rabattcodes aktionscodes promo-codes
warenruecksendung warenrücksendung ruecksendung rücksendung reklamation reklamationen beschwerde
kundenzufriedenheit bewertungen kundenbewertungen erfahrungsberichte erfahrungen meinungen
testbericht testsieger testsieger""")
_p(11, "kw_shop_brands", "零售与电商平台品牌", """
amazon ebay aliexpress alibaba zalando otto quelle neckermann baur hse tchibo lidl aldi rewe edeka kaufland real metro
mediamarkt saturn conrad reichelt pollin voelkner alternate cyberport douglas thalia hugendubel mayersche waterstones
fnac darty boulanger bestbuy walmart target costco ikea hm zara ca gap uniqlo primark mango zalando asos boohoo
next newlook riverisland marksandspencer johnlewis selfridges harrods liberty houseoffraser debenhams
macy bloomingdales nordstrom saksoff5th neimanmarcus saks sephora ulta bathandbodyworks victoriasecret
hm.com zarahome hmhome ikeaonline ikeashop ikeastore amazonde amazonuk amazonus ebayde ebayuk
alibabagroup aliexpressde aliexpressru taobao tmall jd pinduoduo shopee lazada tokopedia bukalapak
cdiscount rakuten fnac darty auchan carrefour monoprix intermarche leclerc systemeuromarche
rewe-online bringmeister knuspr gurkerl getnow flink gorillas picard
dm-drogerie rossmann mueller dm drogerie-markt
apotheke-online medpex medikamente-per-klick shop-apotheke
thalia.de hugendubel.de mayersche.de buchhandel buchhandlung-online
modepark roemer young-fashion hirmer peterhahn breuninger kaufland-galeria galeria-karstadt
kaufhaus-online warenhaus-online
b2b-shop grosshandel großhandel grosshandelsshop wholesale-shop""")
_p(11, "kw_shop_fashion", "服饰、鞋包、珠宝与美妆", """
mode fashion kleidung clothing clothes moda vetement kleding schuhe shoes zapato scarpe schoenen stiefel boots jacke
jacken hose hosen shirt shirts tshirt hemd bluse kleid kleider dress dresses anzug suit krawatte tie hut hat muetze cap
brille glasses eyewear sonnenbrille sunglasses tasche taschen bag bags handbag handtasche rucksack koffer luggage
suitcase geldbörse wallet guertel belt parfuem perfume kosmetik cosmetics makeup schoenheit beauty hautpflege frisur
hairstyle schmuck jewelry jewellery juwelier gioielleria joyeria bijouterie ring rings trauringe hochzeitsringe uhr
uhren watch watches reloj orologio montre
herrenmode damenmode kindermode babymode schwangerschaftsmode uebergroessen übergrößen grossgroessen
modehaus modehaus-kette modegeschaeft modegeschäft modeboutique moden moden-schauen modenschau
kollektion kollektionen saisonware neuheiten trends trendprodukte
damenbekleidung herrenbekleidung kinderkleidung babykleidung kleidungsgeschaeft kleidungsgeschäft
schuhgeschaeft schuhgeschäft schuhladen schuhhaus schuhcenter schuhversand
lederwaren leder taschenladen kofferladen reisegepaeck reisegepäck
schmuckladen schmuckgeschaeft schmuckgeschäft juweliergeschaeft juweliergeschäft gold goldwaren
silberwaren perlen diamanten edelsteine edelmetall
uhrenladen uhrengeschaeft uhrengeschäft chronometer
parfuemerie parfümerie parfuemladen kosmetikstudio kosmetiksalon schoenheitssalon schönheitssalon
nagelstudio friseursalon haarstudio
modeversand modekatalog modeonline-shop modeoutlet factory-outlet lagerverkauf werksverkauf fabrikverkauf""")
_p(11, "kw_shop_books_media", "图书、音像与数字内容零售", """
books book buchhandel bookstore buchhandlung libreria librairie boekenwinkel ebook ebooks kindle taschenbuch
paperback hardcover cd cds dvd dvds bluray vinyl schallplatten records kassetten tonbaender tonbänder
buchversand buecherversand bücherversand buchshop buechershop büchershop onlinebuchhandel online-buchhandel
buchpreisbindung buchhandelspreis buchhandelsrabatt
hoerbuch hörbuch hoerbuecher hörbücher audiobook audiobooks
musikversand cdversand dvdversand blurayversand schallplattenversand vinylversand
konsolenkauf konsolenshop gameshop spiele-shop spielekauf
softwareversand softwarehandel programmshop lizenzshop lizenzen
digitale-gueter digitale-güter downloadshop downloadsshop keyshop keysshop
abonnement abo monatsabo jahresabo geschenkabo
leseprobe leseproben buchvorschau buchvorstellung buchbesprechung
bestseller bestsellerliste buecherbestseller bücherbestseller
buchmesse buechermesse büchermesse buchmessen buchpraesentation buchpräsentation
signierstunde autogrammstunde lesung lesungen""")
_p(11, "kw_shop_toys_baby", "玩具、母婴与儿童用品", """
spielzeug toys toy spielwaren spielwarenladen spielwarenhandel spielwarengeschaeft spielwarengeschäft
spielzeugladen spielzeuggeschaeft spielzeuggeschäft spielzeugversand spielzeugkatalog
kinderwagen buggy windeln diapers babyausstattung babybedarf babyshop babyladen babyfachmarkt
babymarkt babyflohmarkt babybasar kinderflohmarkt kinderbasar
kinderbett babybett kinderstuhl hochstuhl kindersitz autositz kindersitz
babynahrung babybrei beikost babymilch milchpulver
babykleidung babysachen babygeschenke babygeschenk
kinderkleidung kinderschuhe kindermode kinderausstattung kinderbedarf kinderladen kinderfachmarkt
holzbaukloetze holzbauklötze baukloetze bauklötze baukasten baukästen
puppen puppenhaus puppenwagen kuscheltiere stofftiere plueschtiere plüschtiere teddy teddybaer teddybär
modellbau modellbausaetze modellbausätze modelleisenbahn
spielkarten gesellschaftsspiele brettspiele lernspiele lernspielzeug
fahrrad-kinderfahrrad kinderfahrrad roller dreirad
kinderwagen-kauf kinderwagen-test kinderwagen-testbericht
windeltest windeltests windelvergleich
spielsachen spielzeugtest spielzeugtests spielzeugtestbericht""")
_p(11, "kw_shop_home_diy", "家居、建材与电子配件零售", """
haushaltswaren haushaltsbedarf haushaltsartikel haushaltsgeraete haushaltsgeräte kuechenbedarf küchenbedarf
kuechentextilien küchentextilien tischwaesche tischwäsche geschirr besteck
moebelhaus möbelhaus moebelgeschaeft möbelgeschäft moebelladen möbelladen moebelversand möbelversand
einrichtungshaus einrichtungsgeschaeft einrichtungsgeschäft wohnaccessoires wohnaccessoires
dekoration dekoartikel dekokissen kerzen vasen bilderrahmen
baumarkt baumaerkte baumärkte heimwerkermarkt heimwerkerbedarf
baustoffe baustoffhandel baustoffmarkt baumaterial buildingmaterials
werkzeug werkzeuge werkzeugmaschinen werkzeugkoffer werkzeugwagen
elektroartikel elektrobedarf elektromarkt elektrofachmarkt elektrogeraete elektrogeräte
lampen leuchten leuchtmittel gluehbirnen glühbirnen led-lampen
kabel stecker adapter steckdosen schalter sicherungen verteiler
akku batterie batterien ladekabel ladegeraet netzteil
hifi lautsprecher speaker kopfhoerer kopfhörer earbuds
kamera cameras objektiv lens fernglas binoculars
handy smartphone tablet laptop notebook drucker monitor
zubehoer zubehör accessories gadget gadgets
ersatzteile spareparts verschleissteile verschleißteile
pflegemittel reinigungsmittel putzmittel waschmittel
gartenbedarf gartencenter gartenmarkt pflanzenhandel blumenhandel
sanitaerbedarf sanitärbedarf badbedarf
heizungsbedarf klimatechnik lueftungstechnik
kuechenarmaturen küchenarmaturen badarmaturen
fliesenhandel bodenhandel parketthandel teppichhandel
tapetenhandel farbenhandel malerbedarf""")
_p(11, "kw_shop_auto_parts", "汽车、摩托车与配件", """
auto autos car cars autozubehoer autozubehör autoteile autoteil kfz kfz-teile kfz-zubehoer kfz-zubehör reifen tires
tyres felgen rims tuning motorrad motorcycle motorbike ersatzteile spareparts zubehoer accessories
autohaus autohaendler autohändler autohandler autoverkauf autokauf autokaufberatung
gebrauchtwagen gebrauchtwagenhandel gebrauchtwagenboerse gebrauchtwagenbörse jahreswagen jungwagen
neuwagen neuwagenkauf neuwagenrabatt
autoreparatur autowerkstatt werkstatt kfz-werkstatt kfz-meisterbetrieb inspektion wartung
tuev tüv hauptuntersuchung abgasuntersuchung asu
reifenwechsel reifenservice reifenhandel reifenversand reifenmontage
autopflege autopflegemittel autowaschanlage waschanlage
autoersatzteile verschleissteile bremsen bremsbeläge bremsscheiben filter ölfilter luftfilter
zündkerzen zundkerzen keilriemen zahnriemen stossdaempfer stoßdämpfer federn
auspuff katalysator schalldaempfer schalldämpfer
scheibenwischer frontscheibe windschutzscheibe
autolack lackierung karosserie karosseriebau
autotuning chiptuning tieferlegung sportauspuff
motorradzubehoer motorradzubehör motorradteile motorradersatzteile motorradreifen
roller mofa moped quad atv
fahrradersatzteile fahrradteile fahrradzubehoer fahrradzubehör
bootzubehoer bootzubehör bootszubehör bootsausstattung
wohnmobilzubehoer wohnmobilzubehör campingzubehoer campingzubehör
anhänger anhaenger anhängerkupplung ahk""")
# -------------------------------------------------------------- Society (12)
_p(12, "kw_soc_politics_gov", "政治、政府与公共行政", """
politics politik politica politique politiek polityka politika political politician politiker partei parteien parties
wahl wahlen election elections waehler wähler voter voting abstimmung referendum plebiszit parliament parlament
bundestag reichstag landtag gemeinderat stadtrat council citycouncil countycouncil municipal municipality gemeinde
stadtverwaltung rathaus cityhall townhall mayor buergermeister bürgermeister governor regierung government gobierno
governo gouvernement overheid rzad vlada kormany hükümet ministry ministerium ministere ministerio minister ministers
chancellor kanzler bundeskanzler president praesident präsident presidente staat state federal bund bundesland land
county kreis bezirk province region regio oblast krai okrug prefecture city stadt ville ciudad citta stad miasto gorod
grad belediye kommune commune comuna localgovernment publicservice publicservices civilservice beamte behoerde behörde
authority authorities department dept bureau office amt aemter finanzamt arbeitsamt agentur jobcenter socialsecurity
sozialversicherung rentenversicherung
regierungserklaerung regierungserklärung regierungsprogramm regierungspartei regierungskoalition koalition
opposition regierungspartei staatsregierung landesregierung bundesregierung kommunalregierung
kommunalpolitik kommunalverwaltung kommunalwahl kreistag kreistagswahl stadtratswahl buergermeisterwahl
bürgermeisterwahl landratswahl volksentscheid volksabstimmung buergerentscheid bürgerentscheid
gesetzgebung gesetzentwurf gesetzesentwurf bundesgesetzblatt gesetzblatt verordnung verordnungen
verwaltungsvorschrift erlass verfuegung verfügung bescheid widerspruch klage
verwaltungsgericht verwaltungsgerichtshof verfassungsgericht bundesverfassungsgericht
verfassungsbeschwerde verfassungsklage normenkontrolle
buergerbeteiligung bürgerbeteiligung buergerbefragung bürgerbefragung buergerdialog bürgerdialog
buergerhaushalt bürgerhaushalt ratssitzung ratssitzungen gemeinderatssitzung stadtratssitzung
ausschuss ausschuesse ausschüsse fraktion fraktionen ratsfraktion bezirksvertretung bezirksamt
senat senatsverwaltung magistratsverwaltung landratsamt kreisverwaltung regierungsbezirk
praesidialverwaltung präsidialverwaltung bundespraesidialamt bundespräsidialamt
botschaft konsulat generalkonsulat honorarkonsul auswaertiges-amt auswärtiges-amt
diplomatie diplomatisch diplomatische-beziehungen staatsvertrag staatsverträge
volkerrecht völkerrecht menschenrechte menschenrechtspolitik""")
_p(12, "kw_soc_law_crime", "法律、犯罪与司法", """
law recht gesetz gesetze laws legal juridique juridico giuridico rechtsanwalt anwalt lawyer lawyers attorney attorneys
advocate advocates solicitor barrister notariat notar notary notario notaio kanzlei lawfirm rechtsberatung gericht
courts gerichte judge richter justice justiz prosecutor staatsanwalt trial prozess lawsuit klage litigation
urheberrecht copyright lizenz license crime kriminalitaet kriminalität criminal criminals criminaljustice prison
gefaengnis gefängnis jail penal penitentiary corrections probation parole fraud betrug scam corruption korruption
mafia terrorism terrorismus terror extremism extremismus radicalization hatecrime hatespeech antisemitism racism
rassismus discrimination diskriminierung mobbing bullying harassment belaestigung belästigung
strafrecht strafgesetzbuch stgb strafprozessrecht stpo zivilrecht zivilprozessrecht zpo
familienrecht erbbrecht erbrecht mietrecht arbeitsrecht sozialrecht verwaltungsrecht steuerrecht
strafverteidiger verteidiger pflichtverteidiger strafanzeige strafantrag anzeige
ermittlungsverfahren staatsanwaltschaft polizei kriminalpolizei kriminalkommissariat
verhaftung festnahme untersuchungshaft haftbefehl haftpruefung haftprüfung
prozesskostenhilfe beratungshilfe rechtsschutz rechtsschutzversicherung
schiedsgericht schiedsverfahren mediation schlichtung schlichtungsstelle
verbraucherschutz verbraucherzentrale verbraucherrechte verbraucherverband
opferhilfe opferschutz zeugenschutz victimsupport kriminalitaetsopfer
kriminalitaetspraevention kriminalitätsprävention gewaltpraevention gewaltprävention
jugendkriminalitaet jugendkriminalität jugendstrafrecht jugendgericht
strafvollzug justizvollzugsanstalt jva gefaengnisstrafe freiheitsstrafe geldstrafe
bewaehrung bewährung bewaehrungshilfe bewaehrungsstrafe resozialisierung
kriminologie kriminologisch kriminalistik kriminalistisch forensik forensisch
tatort täter taeter tatverdacht verdacht ermittlung ermittlungen beweisaufnahme
urteil urteile rechtskraft rechtskraeftig rechtskräftig berufung revision
verfassungsbeschwerde menschenrechtsbeschwerde egmr
patentanwalt patentanwaelte patentanwälte markenanwalt markenrecht
urheberrechtsverletzung abmahnung unterlassungserklaerung unterlassungserklärung
lizenzvertrag lizenzverträge nutzungsrecht nutzungsrechte""")
_p(12, "kw_soc_social_services", "社会服务、慈善与援助", """
socialservices sozialdienst sozialarbeit socialwork wohlfahrt welfare sozialhilfe caritas diakonie redcross roteskreuz
rotes-kreuz redcrescent unicef amnesty greenpeace wwf oxfam msf foodbank tafel suppenkueche suppenküche homeless
obdachlos wohnungslos poverty armut unemployment arbeitslosigkeit gewerkschaft tradeunion behinderung disability
barrierefrei inklusion deaf blind gebaerdensprache gebärdensprache selbsthilfe supportgroup helpline telefonseelsorge
hotline suizid organspende blutspende ehrenamt volunteer spenden donation donate fundraising stiftung foundation
charity humanitaer humanitär humanitarian disasterrelief katastrophenhilfe crisis krise shelter frauenhaus victims opfer
sozialverband sozialverbaende sozialverbände sozialverein sozialstation sozialzentrum
nachbarschaftshilfe nachbarschaftshaus nachbarschaftstreff nachbarschaftsladen
hilfswerk hilfsorganisation hilfsorganisationen entwicklungshilfe nothilfe noodhulp
fluechtlingshilfe flüchtlingshilfe migrationshilfe integrationshilfe integrationskurs
asylbewerber asylsuchende asylunterkunft sammelunterkunft
obdachlosenhilfe obdachlosenheim wohnungslosenhilfe wohnungslosenunterkunft
suppenkuechen essensausgabe essenstisch tafel-ausgabe kleiderkammer kleiderausgabe
moebelspende möbelspende sachspenden geldspenden spendenkonto spendenaktion spendenlauf
foerderverein förderverein freundeskreis unterstuetzerkreis unterstützerkreis
ehrenamtsboerse ehrenamtsbörse ehrenamtsagentur ehrenamtszentrum freiwilligendienst
bundesfreiwilligendienst fsj fwd soziales-jahr freiwilliges-soziales-jahr
zivildienst zivi jugendfreiwilligendienst
stiftungen stifter stifterin stiftungsrat stiftungsvorstand stiftungszweck
gemeinnuetzig gemeinnützig gemeinnuetzigkeit gemeinnützigkeit mildtaetig mildtätig
sammlung sammlungen sammelaktion spendenaktionen hausammlung strassensammlung
hilfeleistung hilfeleistungen fuersorge fürsorge fuersorgestelle fürsorgestelle""")
_p(12, "kw_soc_religion", "宗教与信仰", """
religion religioes religiös religia religie geloof faith glaube christian christlich christen church kirche kirchen
eglise iglesia chiesa kerk kosciol crkva cathedral dom kathedrale mosque moschee masjid synagogue synagoge temple tempel
shrine schrein monastery kloster abbey abtei priest priester pfarrer pastor bishop bischof pope papst vatican bible bibel
koran quran torah talmud buddhism buddhismus buddhist hinduism hinduismus islam islamisch muslim jewish juedisch
judaism judentum sikh tao zen shinto pagan wicca witchcraft hexen occult okkult esoteric esoterik astrology astrologie
horoscope horoskop tarot numerology paranormal ufo ghost geister spiritual spirituell meditation newage sekte cult
theology theologie seminary mission evangelisch katholisch catholic protestant orthodox baptist methodist lutheran
anglican episcopal presbyterian pentecostal mormon lds scientology atheism atheismus agnostic humanism humanismus
christentum christliche kirchengemeinde kirchengemeinden kirchenkreis kirchenprovinz kirchenbund kirchenrat
kirchensteuer kirchgeld kirchenaustritt kircheneintritt taufe konfirmation kommunion firmung
gottesdienst gottesdienste andacht andachten gebet gebete gebetbuch gesangbuch chor kirchenchor
kirchenmusik kirchenjahr weihnachten ostern pfingsten advent fastenzeit passionszeit
bibelkreis bibelstunde bibellesung schriftlesung predigt predigten
seelsorge seelsorger seelsorgerin beichte beichtstuhl
missionar missionare missionswerk missionsgesellschaft missionsstation
entwicklungsdienst kirchliche-entwicklungsarbeit brot-fuer-die-welt brotfuerdiewelt
kirchliche-hilfswerke kirchliche-stiftungen diakonisches-werk diakoniewerk
caritasverband caritasstation caritaszentrum
islamische-gemeinde moscheegemeinde muslime islamischer-verein
juedische-gemeinde jüdische-gemeinde synagogengemeinde judentum
buddhistisches-zentrum zen-zentrum sangha dharma
hinduistische-gemeinde tempelgemeinde
sikhtempel gurdwara
esoterikforum esoterikmesse schamanismus schamane
okkultismus spiritismus seance
kirchenbau kirchengebaeude kirchengebäude kirchenarchitektur kirchenkunst kirchenschatz
klosteranlage klosterkirche stiftskirche domkirche
wallfahrt wallfahrtsort pilger pilgerreise pilgern
kirchensteuer kirchensteuerpflicht""")
_p(12, "kw_soc_philosophy_ethics", "哲学与伦理", """
philosophy philosophie philo filosofia filosofie filozofia ethics ethik metaphysik metaphysics epistemology
aesthetik aesthetics existentialism stoicism confucianism humanism humanismus
philosophisch philosoph philosophin philosophen philosophische philosophisches
ethikkommission ethikrat ethikunterricht moral moralisch moralphilosophie sittenlehre
tugendethik deontologie utilitarismus konsequentialismus
erkenntnistheorie ontologie logik logica logique phaenomenologie phänomenologie
hermeneutik dialektik rhetorik argumentation argumentationslehre
kant hegel nietzsche schopenhauer kierkegaard heidegger sartre camus wittgenstein popper kuhn
platon aristoteles socrates sokrates epikur stoiker
philosophiegeschichte philosophiehistorisch ideengeschichte geistesgeschichte
philosophisches-seminar philosophisches-institut philosophische-fakultaet
philosophieunterricht philosophiekurs philosophievorlesung
ethikrat ethikkommission bioethik medizinethik tierethik umweltethik
technikethik wirtschaftsethik unternehmensethik
moraltheologie ethiktheologie
angewandte-ethik praktische-philosophie
skeptizismus relativismus absolutismus idealismus realismus materialismus
naturphilosophie kulturphilosophie sprachphilosophie religionsphilosophie
geschichtsphilosophie rechtsphilosophie staatsphilosophie
philosophie-zeitschrift philosophiejournal philosophiemagazin""")
_p(12, "kw_soc_social_science", "社会科学：社会学、人类学、人口", """
sociology soziologie sociologia sociologie soziologisch soziologe soziologin
anthropology anthropologie anthropologisch anthropologe ethnology ethnologie ethnologisch ethnologe
ethnografie ethnographie ethnographisch volkskunde völkerkunde völkerkundlich
socialscience sozialwissenschaft sozialwissenschaften socialresearch demography demografie
bevoelkerung bevölkerung bevoelkerungswissenschaft bevoelkerungsstatistik census zensus volkszaehlung volkszählung
urbanplanning stadtplanung stadtentwicklung stadtsoziologie stadtgeographie
publicpolicy publicadministration verwaltungswissenschaft verwaltungswissenschaften
policy politikanalyse politikwissenschaft politikwissenschaften politologie
international-relations internationale-beziehungen aussenpolitik außenpolitik
geopolitics geopolitik geostrategie sicherheitspolitik friedensforschung
conflictstudies konfliktforschung konfliktanalyse
socialpsychology sozialpsychologie gruppendynamik
culturalstudies kulturwissenschaft kulturwissenschaften kulturwissenschaftlich
medienwissenschaft medienwissenschaften kommunikationswissenschaft kommunikationswissenschaften
journalistik journalismus journalismus-studium
bildungswissenschaft erziehungswissenschaft erziehungswissenschaften
demografie-statistik bevoelkerungspyramide bevoelkerungsentwicklung bevoelkerungswachstum
migration migrationsforschung migrationshintergrund migrationsbewegung
integration integrationsforschung integrationpolitik
soziale-ungleichheit ungleichheit armutsforschung armutsbericht
sozialstaat sozialstaatsanalyse wohlfahrtsstaat wohlfahrtsstaaten
sozialforschung sozialforschungsinstitut sozialforschungsinstitute
sozialwissenschaftliches-institut sozialwissenschaftliche-fakultaet
soziologische-gesellschaft gesellschaft-fuer-soziologie
ethnologisches-institut anthropologisches-institut
volkskundliches-museum ethnographisches-museum völkerkundemuseum""")
_p(12, "kw_soc_activism_rights", "社会运动、权利与意识形态", """
activism aktivismus protest demonstration demo streik strike boycott petition movement bewegung grassroots
civilsociety zivilgesellschaft ngo nonprofit humanrights menschenrechte civilrights civilliberties freedom freiheit
democracy demokratie constitution verfassung feminism feminismus frauenrechte womensrights gender geschlecht lgbt
lgbtq gay lesbian schwul lesbisch transgender transsexuell queer bisexual homosexual abortion abtreibung prolife
prochoice euthanasia sterbehilfe deathpenalty todesstrafe humantrafficking slavery sklaverei childabuse
kindesmissbrauch domesticviolence haeusliche-gewalt violenceagainstwomen peace frieden pacifism pazifismus
nonviolence conflict konflikt war krieg genocide holocaust shoah nazi wehrmacht resistance widerstand revolution
uprising coup regime dictatorship diktatur authoritarianism totalitarianism communism kommunismus socialism
sozialismus capitalism kapitalismus marxism marxismus leninism stalinism anarchism anarchismus liberalism
liberalismus conservatism konservatismus nationalism nationalismus fascism faschismus patriotism patriotismus
buergerrecht bürgerrecht buergerrechte bürgerrechte buergerbewegung bürgerbewegung
buergerinitiative bürgerinitiative buergerinitiativen bürgerinitiativen
friedensbewegung friedensmarsch friedensdemonstration kriegsgegner kriegsgegnerin
anti-atomkraft anti-atomkraftbewegung atomkraftgegner kernkraftgegner
umweltbewegung oekobewegung ökobewegung klimabewegung klimastreik klimaprotest
frauenbewegung frauenrechtlerinnen feministische feministisch
schwulenbewegung schwulen- und-lesbenbewegung lgbt-bewegung pride parade csd
menschenrechtsorganisation menschenrechtsorganisationen
amnesty-international humanrights-watch reporter-ohne-grenzen
attac globalisierungskritiker globalisierungskritik globalisierung
sozialforum weltsozialforum
nationalismus nationalsozialismus neonazismus rechtsextremismus linksextremismus extremismus
radikalisierung deradikalisierung praevention
gleichberechtigung gleichstellung gleichstellungspolitik
diskriminierungsverbot antidiskriminierung antidiskriminierungsstelle
inklusion inklusionspolitik barrierefreiheit
minderheitenschutz minderheitenrechte minderheitenpolitik
indigene-voelker indigene-völker urvoelker urvölker""")
_p(12, "kw_soc_military_foreign", "军事、外交与移民", """
military militaer militär army armee armedforces bundeswehr nato defense veterans consulate konsulat embassy botschaft
diplomatic immigration migration asylum asyl refugee fluechtling refugees citizenship staatsbuergerschaft passport
nationality diaspora exile immigrant migrant indigenous native aboriginal minority minderheit ethnicity ethnic
europeanunion europa europe unitednations uno oecd worldbank imf wto g7 g20 police polizei policia gendarmerie
feuerwehr firedepartment civildefense zivilschutz
militaerdienst militärdienst wehrdienst wehrpflicht bundeswehrdienst freiwilligendienst
soldat soldaten soldatinnen offizier offiziere unteroffizier feldwebel
militaerische militaerisch militärisch militaerangehoerige militärangehörige
militaerbundnis militärbündnis militaerbuendnis verteidigungsbuendnis verteidigungsbündnis
verteidigung verteidigungspolitik verteidigungsministerium verteidigungsminister
sicherheitspolitik bundessicherheitsrat nationaler-sicherheitsrat
friedensmission friedenssicherung friedenssoldaten blauhelm blauhelme
auslandseinsatz auslandseinsätze soldatenfriedhof kriegsgräberfürsorge
veteranenverband veteranenverbände kriegsopfer kriegsopferversorgung
wehrmachtsangehoerige wehrmachtsangehörige bundeswehrangehoerige bundeswehrangehörige
militaerhistoriker militärhistoriker militaergeschichte militärgeschichte
militaermuseum militärmuseum militaersammlung militärsammlung
waffenrecht waffengesetz waffenschein waffenbesitz
auslaenderbehoerde ausländerbehörde auslaenderamt ausländeramt aufenthaltserlaubnis
aufenthaltstitel arbeitserlaubnis einbuergerung einbürgerung staatsangehoerigkeit staatsangehörigkeit
familiennachzug familienzusammenfuehrung familienzusammenführung
fluechtlingsheim flüchtlingsheim fluechtlingslager flüchtlingslager
asylverfahren asylantrag asylbewerberleistung asylb-lg
abschiebung abschiebungen ausweisung ausweisungen
migrationsbeirat migrationsrat migrationsbeauftragte
integrationsbeauftragte integrationsrat
diaspora-organisation auslandsdeutsche auswanderer auswanderung
entwicklungspolitik entwicklungshilfe entwicklungszusammenarbeit
aussenpolitik außenpolitik aussenministerium außenministerium
botschafter botschafterin gesandter gesandtschaft
konsul konsulin honorarkonsul honorarkonsulin
volkerrecht völkerrecht internationales-recht""")
_p(12, "kw_soc_community_local", "社区、地方与社团", """
society gesellschaft sociedad societe societa samenleving spolecznosc spoleczeństwo social sozial community
gemeinschaft comunidad communaute comunita gemeenschap verein vereine association verband verbände federation
confederation club clubs local lokale regional neighborhood nachbarschaft village dorf town rural urban suburb
ortsverein ortsgemeinschaft dorfgemeinschaft dorfverein dorfhaus dorffest dorfleben
stadtteil stadteilprojekt stadtteilinitiative stadtteilverein stadtteilfest stadtteilzeitung
bezirksverein bezirksverband bezirksamt bezirksbeirat
quartiersmanagement quartiersinitiative quartierstreff nachbarschaftsverein
buergerverein bürgerverein buergervereine bürgervereine buergertreff bürgertreff
heimatverein heimatfreunde heimatpflege heimatstube heimatmuseum
ortsring ortsausschuss ortsvorsteher ortsvorsteherin
gemeinschaftshaus gemeinschaftshaus dorfgemeinschaftshaus
vereinsheim vereinshaeuser vereinshäuser vereinssitz vereinsregister vereinssatzung
vereinsvorstand vereinsvorsitzender vereinsmitglieder mitgliederversammlung
jahreshauptversammlung jhv vorstandswahl kassenwart kassenpruefer kassenprüfer
satzung satzungen geschaeftsordnung geschäftsordnung beitragsordnung
ehrenmitglied ehrenmitglieder ehrenvorsitzender ehrenvorsitzende
foerdermitglied fördermitglied passives-mitglied
verband verbaende verbände dachverband bundesverband landesverband kreisverband bezirksverband
ortsverband stadtverband regionalverband
zunft zünfte zunftverein zunftversammlung
gemeinnuetziger-verein eingetragener-verein e-v
buergerschaftliches-engagement bürgerschaftliches-engagement ehrenamtliches-engagement""")
# --------------------------------------------------------------- Sports (13)
_p(13, "kw_sport_core", "体育核心词：俱乐部、球队、场馆、赛事报道", """
sport sports sportart sportarten sportverein sportvereine sportclub sportclubs sporting deportivo sportivo sportief
sportowy sporter sporten sportler sportlerin sportlerinnen athlete athletes trainer coach coaches coaching
schiedsrichter referee linesman stadion stadium arena spielfeld pitch court halle gym sportplatz sportanlage
sportzentrum vereinsheim clubhaus fan fans fanklub fanclub ultras tifo choreo tickets eintrittskarten spielplan
spieltag tabelle standings results ergebnisse resultate live liveticker statistics tore goals torjaeger topscorer
transfer transfers transfermarkt kicker sportbild spox goalcom whoscored sofascore flashscore livescore fixtures
lineup aufstellung formation taktik tactics sportschau sport1 ran eurosport espn cbssports nbcsports foxsports
bleacherreport theathletic skysports bbcsport sportnews sportnachrichten sportmagazin sportjournalist
sportreporter sportbericht sportberichte sportuebertragung sportübertragung sportfernsehen sportsendung
sportsendungen sportstudio sportreportage sportinterview sportkommentar
sportverband sportverbaende sportverbände sportbund sportorganisation sportorganisationen
sportfoerderung sportförderung sportstiftung sportpreis sportpreise sportlerehrung
sportausruestung sportausrüstung sportartikel sportgeschaeft sportgeschäft sportladen sportfachhandel
sportbekleidung sportswear sportkleidung sportschuhe sportsocken
sportverletzung sportverletzungen sportschaden sportschäden sportmedizin sportmediziner sportarzt sportärzte
sportphysiotherapie sportrehabilitation sportvorsorge sportcheck sporttauglichkeit
sportrecht sportgericht sportschiedsgericht sportvertrag spielerberater spieleragent
sportwetten sportwette sportwettenanbieter wettanbieter""")
_p(13, "kw_sport_football", "足球与相关组织", """
football fussball fußball futbol futebol calcio voetbal pilka soccer dfb fifa uefa bundesliga premierleague seriea
laliga eredivisie championsleague europaleague realmadrid barcelona manchester arsenal chelsea liverpool tottenham
manutd mancity bayern dortmund schalke gladbach leverkusen wolfsburg frankfurt stuttgart werder hamburg hertha
union koeln fc vfb vfl bvb fsv spvgg tsv sv sc footballclub fussballclub fussballverein fussballspieler
fussballtrainer fussballbund fussballverband fussballliga fussballspiel fussballspiele fussballfeld fussballplatz
fussballstadion fussballfan fussballfans fussballmagazin fussballnews fussballbericht fussballuebertragung
fussball-em fussball-wm weltmeisterschaft Europameisterschaft em wm
nationalspieler nationalmannschaft nationalelf auswahlspieler
torwart torhueter torhüter abwehrspieler verteidiger mittelfeldspieler stuermer stürmer sturm
trainerbank trainersuche trainerwechsel sportdirektor geschaeftsfuehrer geschäftsführer
schiedsrichterwesen schiedsrichterausschuss schiedsrichterverband
jugendfussball jugendfußball jugendspieler jugendtrainer jugendabteilung
herrenfussball herrenfußball damenfussball frauenfussball mädchenfussball maedchenfussball
fussballcamp fußballcamp fussballschule fußballschule soccercamp soccercamps
fussballcamp fussballtraining fussballtrainingseinheit fussballuebung fußballübung
fussballregeln fußballregeln abseits elfmeter freistoss freistoß ecke einwurf
trikot trikots trikotnummer spielerpass spielberechtigung
stadionzeitung stadionmagazin fanartikel fanzine""")
_p(13, "kw_sport_basket_base", "篮球、棒球、橄榄球与其它球类", """
basketball basket basquet pallacanestro hoops nba ncaa fiba euroleague baseball beisbol mlb softball cricket
ipl t20 rugby handball handbal volleyball voleibol pallavolo badminton tischtennis tafeltennis pingpong squash
hockey eishockey icehockey nhl del khl
basketballclub basketballverein basketballspieler basketballtrainer basketballbund basketballverband
basketballspiel basketballspiele basketballhalle basketballfeld basketballkorb basketballregeln
baseballclub baseballverein baseballspieler baseballfeld baseballstadion baseballbund
softballverein softballclub softballteam
cricketclub cricketverein cricketbund cricketspieler cricketplatz cricketstadion
rugbyclub rugbyverein rugbybund rugbyspieler rugbyfeld rugbystadion
handballclub handballverein handballbund handballspieler handballhalle handballfeld handballregeln
volleyballclub volleyballverein volleyballbund volleyballspieler volleyballhalle volleyballfeld volleyballregeln
beachvolleyball beachvolleyballturnier
badmintonclub badmintonverein badmintonbund badmintonspieler badmintonhalle badmintonfeld
tischtennisverein tischtennisclub tischtennisbund tischtennisspieler tischtennisplatte tischtennishalle
squashclub squashverein squashhalle squashfeld
hockeyclub hockeyverein hockeybund hockeyspieler hockeyhalle hockeyfeld
eishockeyclub eishockeyverein eishockeybund eishockeyspieler eishockeystadion eishockeyhalle
eishockeyspiel eishockeyspiele eishockeyliga
inlinehockey streethockey rollhockey
lacrosse lacrosseclub lacrosseverein
futsal beachsoccer strandfussball strandsoccer
flagfootball americanfootball nfl ncaa-football footballteam footballliga""")
_p(13, "kw_sport_racket_golf", "网球、高尔夫与其它小球", """
tennis tenis atp wta wimbledon rolandgarros usopen australianopen golf golfen pga lpga rydercup darts dart
bowling kegeln snooker billiards
tennisclub tennisverein tennisbund tennisspieler tennisspielerin tennistrainer tennisplatz tennisplaetze
tennisplätze tennishalle tennisanlage tennisstadion tennisturnier tennisturniere tennisspiel tennisspiele
tennisregeln tennisschlaeger tennisschläger tennisball tennisbaelle tennisbälle tennissaite tennissaiten
tennisunterricht tenniskurs tenniskurse tennisschule tennisacademy tennisakademie
golfschule golfclub golfclubs golfverein golfverband golfspieler golfer golferin golfplatz golfplaetze golfplätze
golfanlage golfclubhaus golfturnier golfturniere golfschlaeger golfschläger golfball golfbaelle golfbälle
golftasche golfbag golfhandschuh golfbekleidung golfreise golfurlaub golfresort
minigolf minigolfanlage minigolfplatz
dartclub dartverein dartliga dartturnier dartboard dartpfeile
bowlingbahn bowlingcenter bowlingclub bowlingverein kegelbahn kegelclub kegelverein kegeln
snookerclub snookerverein snookerturnier billardclub billardverein billardtisch billardqueue
billiards poolbillard pooltisch""")
_p(13, "kw_sport_combat", "格斗与武术", """
boxing boxen boxeo boxe pugilato mma ufc wrestling ringen catchen wwe judo karate taekwondo kungfu kampfsport
martialarts kickboxen kickboxing kickbox muaythai bjj jiujitsu aikido kendo fencing fechten esgrima scherma escrime
schermen archery bogenschiessen bogenschießen
boxclub boxverein boxsport boxen boxkampf boxkaempfe boxkämpfe boxhalle boxring boxer boxerin boxtrainer
boxverband boxbund boxlizenz boxhandschuh boxhandschuhe
ringer ringkampf ringverein ringbund ringhalle ringmatte
judoverein judoclub judobund judoanzug judogi judogurtel judogürtel judotrainer judoschule
karateverein karateclub karateschule karatedojo karateka karategurtel karategürtel
taekwondo taekwondoverein taekwondoclub taekwondoschule
kickboxverein kickboxclub kickboxschule
aikido aikidoverein aikidoclub aikidoschule aikidolehrer
kendo kendoclub kendoverein kendolehrer kendoschule
kungfu kungfuschule wushu wushuschule
selbstverteidigung selbstverteidigungskurs selbstverteidigungstraining
frauenboxen frauenringen frauenkampfsport
sumo sumoringen sumo-kaempfer
bogenschiessen bogenschützen bogenschuss bogenschussverein bogensport
fechtverein fechtclub fechtschule fechtbund fechten
schwertkampf schwertkunst historische-fechtkunst""")
_p(13, "kw_sport_water", "水上运动", """
swimming schwimmen swim natacion nuoto zwemmen plywanie waterpolo wasserball synchronised artistic diving
tauchen tauchsport schwimmsport schwimmverein schwimmclub schwimmbund schwimmer schwimmerin
schwimmbad schwimmbaeder schwimmbäder schwimmhalle freibad hallenbad naturfreibad badesee
schwimmkurs schwimmkurse schwimmunterricht schwimmschule schwimmlehrer schwimmlehrerin
schwimmwettkampf schwimmwettkaempfe schwimmwettkämpfe schwimmturnier schwimmveranstaltung
schwimmdisziplin schwimmdisziplinen kraulschwimmen brustschwimmen rueckenschwimmen rueckenschwimmen
schmetterlingsschwimmen lagenschwimmen staffelschwimmen
wasserballverein wasserballclub wasserballbund wasserballspieler wasserballspiel
synchronschwimmen kunstschwimmen
springen turmspringen brettspringen sprungturm sprungbrett
rettungsschwimmen rettungsschwimmer rettungsverein dLRG
wracktauchen tauchgang tauchrevier tauchbasis tauchschule tauchkurs
schnorcheln schnorchelkurs
surfen surfbrett surfkurs surfschule windsurfen kitesurfen kitesurf
segeln segelsport segelverein segelclub segelbund segelschule segelkurs segelboot
rudern rudersport ruderverein ruderclub ruderbund ruderboot ruderregatta
kanu kanusport kanuverein kajak kajakfahren kanufahren kanutour kanutouren
stand-up-paddling sup paddleboard
wasserski wasserski fahren wakeboard wakeskate
jetski jetboot motorbootfahren
angeln angelsport angelverein angelverband""")
_p(13, "kw_sport_track_cycling", "田径、自行车与冰雪运动", """
athletics leichtathletik atletiek trackandfield sprint hurdles hochsprung weitsprung kugelstossen diskuswerfen
speerwerfen decathlon marathon laufen running joggen jogging triathlon ironman radsport rennrad mtb mountainbike
bmx skate skateboard skateboarding skaten inline inlineskating rollschuh rollerskating rollerblade ski alpin
slalom
leichtathletikverein leichtathletikclub leichtathletikbund leichtathlet leichtathletin
laufverein laufclub laufsport laufevent laufveranstaltung lauflern laufgruppe lauftreff lauftraining
laufwettkampf laufwettkaempfe laufwettkämpfe halbmarathon volkslauf straßenlauf strassenlauf
crosslauf cross-country berglauf trailrunning traillauf
marathonlauf marathonveranstaltung marathonstrecke
triathlonverein triathlonclub triathlonveranstaltung triathlonszene
radsportverein radsportclub radsportbund radrennen radrennveranstaltung radrennfahrer radprofi
rennradverein rennradclub rennradszene radtourenfahrt radsportveranstaltung
mountainbikeverein mtb-verein mtb-club mtb-trail mtb-park bikepark
bmx-verein bmx-club bmx-bahn
skateboardclub skateboardpark skatepark skatehalle
inlineskaten inliner inlinehockey
rollschuhlaufen rollschuhbahn rollschuhclub
skiclub skiverein skiverband skifahrer skifahrerin skilauf skirennen skiwettkampf
alpinski alpinrennen abfahrtslauf riesenslalom super-g
langlauf langlaufverein langlaufloipe
snowboardverein snowboardclub snowboarder snowboarden snowboardkurs
biathlon biathlonverein biathlonstadion
eiskunstlauf eiskunstlaufverein eislaufen eisbahn eishalle
eishockey eishockeyverein eishockeyclub
curling curlingverein curlingclub curlinghalle
bobsport bobfahren rennschlitten rodeln rodelverein rodelbahn
skeleton skeletonfahren
freestyle-skiing freestyleskiing ski-cross""")
_p(13, "kw_sport_motor", "赛车与摩托车运动", """
motorsport motorsports autorennen racing race races rennen formel1 formula1 f1 nascar indycar rallye rally
motocross motogp superbike kart karting gokart dragster drifting
rennsport rennfahrer rennfahrerin rennteam rennstall rennwagen rennauto rennmotorrad
formel-1 formel1-weltmeisterschaft formel1-rennen formel1-team formel1-fahrer
grand-prix grosser-preis großer-preis gp-von
rallye-championschaft rallye-fahrer rallye-auto rallye-strecke
motocrossverein motocrossclub motocrossstrecke motocrossrennen motocrossfahrer
motogp-rennen motogp-fahrer motogp-team
superbike-rennen superbike-wm
kartbahn kartbahnen kartfahren kartclub kartverein kartrennen
dragster-rennen drag-racing dragstrip
driften drift-event driftveranstaltung
tourenwagen tourenwagenrennen dtm
gt-rennen gt-serie gt-meisterschaft
prototypenrennen le-mans langstreckenrennen
rennstrecke rennstrecken rennkurs rennveranstaltung motorsportveranstaltung
motorsportverein motorsportclub motorsportverband
rennsportverband motorsportbund
simracing sim-racing esports-racing racing-simulator
slotcar slotcars autorennbahn Carrera
oldtimerrennen oldtimer-rallye klassik-rennen historischer-motorsport""")
_p(13, "kw_sport_events", "赛事、联赛与奥林匹克", """
olympia olympic olympics olympische paralympics paralympic worldcup weltmeisterschaft wm em europameisterschaft
championship championships meisterschaft turnier tournament tournaments pokal cup liga league division kreisliga
bezirksliga landesliga regionalliga oberliga bundesliga 2bundesliga 3liga
sportfest sportfeste sportveranstaltung sportveranstaltungen sportwettkampf sportwettkaempfe sportwettkämpfe
wettkampf wettkaempfe wettkämpfe wettkampfregeln wettkampfbestimmungen
turnier turniere turnierplan turnierbaum turniermodus turnierleitung
pokal pokalspiel pokalsieger pokalfinale
ligaspiel ligaspiele ligatabelle ligaspieltag spieltag spieltage
landesmeisterschaft bundesmeisterschaft europameisterschaft weltmeisterschaft
olympiade olympiamannschaft olympiasieger olympionike olympionikin
olympische-spiele olympische-winterspiele sommerspiele winterspiele
jugendolympiade jugendspiele schuelerolympiade schülerolympiade
schulsport schulsportwettbewerb jugendsport jugendsportspiele
sportfestspiele bundessportfest landessportfest kreissportfest
sportabzeichen sportabzeichenpruefung sportabzeichenprüfung
deutsches-sportabzeichen schwimmabzeichen rettungsschwimmabzeichen
ehrung sportlerehrung sportlerwahl sportler-des-jahres
hallenmasters hallenturnier hallenwettkampf
freiluftturnier freiluftveranstaltung open-air-turnier""")

# ---------------------------------------------------------------------------
# matching engine
# ---------------------------------------------------------------------------
#: 3-letter stems that are safe as prefixes (``art`` -> ``artgallery``); all other
#: 3-letter stems only match whole tokens (or the token's plural).
SAFE_PREFIX3 = {"art", "law", "job", "gym", "bio", "geo", "uni", "edu", "gov", "org", "web", "net", "air", "dog",
                "kid", "bus", "biz"}
_TOKEN_RE = re.compile(r"[a-z]+")
_STEM_TO_PREDS: dict[str, list[int]] = {}
for _i, (_pid, _cls, _meaning, _stems) in enumerate(KEYWORD_PREDICATES):
    for _s in _stems:
        _STEM_TO_PREDS.setdefault(_s, []).append(_i)
_VOCAB = frozenset(_STEM_TO_PREDS)
_TOKEN_CACHE: dict[str, tuple[int, ...]] = {}
_TLD_INDEX: dict[str, list[int]] = {}
for _j, (_pid, _cls, _meaning, _tlds) in enumerate(TLD_PREDICATES):
    for _t in _tlds:
        _TLD_INDEX.setdefault(_t, []).append(_j)


def _token_preds(tok: str) -> tuple[int, ...]:
    """Indices of keyword predicates hit by one token (cached)."""
    hit = _TOKEN_CACHE.get(tok)
    if hit is not None:
        return hit
    L = len(tok)
    out: set[int] = set()
    if L >= 3:
        prefix = False
        for i in range(3, L + 1):
            s = tok[:i]
            if s in _VOCAB and (i == L or i >= 4 or s in SAFE_PREFIX3):
                out.update(_STEM_TO_PREDS[s])
                prefix = True
        suffix_ok = prefix or (VERSION == "v1.1" and L >= 6)
        if suffix_ok and L >= 6:
            for i in range(0, L - 2):
                s = tok[i:]
                if s in _VOCAB and (prefix or s in SUFFIX_STEMS_V11):
                    out.update(_STEM_TO_PREDS[s])
    hit = tuple(sorted(out))
    _TOKEN_CACHE[tok] = hit
    return hit


def parse_domain(domain: str) -> tuple[str, str, list[str]]:
    """``(tld, sld, subdomains)``; multi-part suffixes such as ``co.uk`` are handled."""
    d = str(domain).lower().strip().rstrip(".")
    labels = d.split(".")
    n = len(labels)
    k = 1
    if n >= 3 and ".".join(labels[-2:]) in MULTI_SUFFIXES:
        k = 2
    tld = ".".join(labels[-k:])
    sld = labels[-k - 1] if n > k else ""
    subs = labels[: n - k - 1]
    return tld, sld, subs


PREDICATE_META: list[dict] = (
    [{"id": p, "expected_class": c, "kind": "tld", "meaning": m, "n_terms": len(t), "provenance": "a_priori"}
     for p, c, m, t in TLD_PREDICATES]
    + [{"id": p, "expected_class": c, "kind": "keyword", "meaning": m, "n_terms": len(s), "provenance": "a_priori"}
       for p, c, m, s in KEYWORD_PREDICATES]
)
SEMANTIC_COLUMNS = [m["id"] for m in PREDICATE_META]
STRUCT_COLUMNS = [
    "str_len_le4", "str_len_5_8", "str_len_9_12", "str_len_13_18", "str_len_ge19",
    "str_labels_2", "str_labels_3", "str_labels_ge4", "str_has_hyphen", "str_hyphens_ge2",
    "str_has_digit", "str_starts_digit", "str_all_digits", "str_sld_2char", "str_sld_3char",
    "str_has_www", "str_has_sub", "str_tokens_1", "str_tokens_2", "str_tokens_ge3",
    "str_is_idn", "str_cc_tld", "str_tld_len_ge4", "str_has_underscore", "str_ends_s",
]
ALL_COLUMNS = SEMANTIC_COLUMNS + STRUCT_COLUMNS


def semantic_features(domains: Sequence[str]) -> pd.DataFrame:
    """Binary predicate matrix (semantic + structural columns), index = row order."""
    n = len(domains)
    cols = SEMANTIC_COLUMNS + STRUCT_COLUMNS          # depends on the version switch
    X = np.zeros((n, len(cols)), dtype=np.float32)
    n_tld = len(TLD_PREDICATES)
    for r, dom in enumerate(domains):
        tld, sld, subs = parse_domain(dom)
        for j in _TLD_INDEX.get(tld, ()):
            X[r, j] = 1.0
        toks = _TOKEN_RE.findall(sld)
        for sub in subs:
            if sub != "www":
                toks.extend(_TOKEN_RE.findall(sub))
        for tok in toks:
            for i in _token_preds(tok):
                X[r, n_tld + i] = 1.0
        o = len(SEMANTIC_COLUMNS)
        L = len(sld)
        X[r, o + (0 if L <= 4 else 1 if L <= 8 else 2 if L <= 12 else 3 if L <= 18 else 4)] = 1.0
        nl = len(subs) + 2
        X[r, o + (5 if nl == 2 else 6 if nl == 3 else 7)] = 1.0
        nh = sld.count("-")
        if nh:
            X[r, o + 8] = 1.0
        if nh >= 2:
            X[r, o + 9] = 1.0
        digits = sum(ch.isdigit() for ch in sld)
        if digits:
            X[r, o + 10] = 1.0
        if sld[:1].isdigit():
            X[r, o + 11] = 1.0
        if L and digits == L:
            X[r, o + 12] = 1.0
        if L == 2:
            X[r, o + 13] = 1.0
        if L == 3:
            X[r, o + 14] = 1.0
        if "www" in subs:
            X[r, o + 15] = 1.0
        if any(s != "www" for s in subs):
            X[r, o + 16] = 1.0
        nt = len(_TOKEN_RE.findall(sld))
        X[r, o + (17 if nt <= 1 else 18 if nt == 2 else 19)] = 1.0
        if "xn--" in dom:
            X[r, o + 20] = 1.0
        if len(tld) == 2 and "." not in tld:
            X[r, o + 21] = 1.0
        if len(tld.split(".")[-1]) >= 4:
            X[r, o + 22] = 1.0
        if "_" in sld:
            X[r, o + 23] = 1.0
        if sld.endswith("s"):
            X[r, o + 24] = 1.0
    return pd.DataFrame(X, columns=cols)

# ---------------------------------------------------------------------------
# growth round v1.1 (designed AFTER looking at train errors of v1 -> selection-bias flagged)
# ---------------------------------------------------------------------------
#: predicates retired in v1.1: expected-class precision on train < 0.06 with >= 300 hits
RETIRED_V11 = {"kw_home_pets", "kw_home_improve", "kw_home_family", "kw_home_realestate", "kw_home_cooking",
               "kw_news_brands", "kw_news_weather_traffic", "kw_game_guides", "kw_ref_history_genealogy",
               "kw_ref_maps_time", "kw_kids_school", "kw_sci_tech_eng", "kw_sci_physics_chem", "kw_shop_brands",
               "kw_news_paper", "kw_sci_bio", "kw_soc_community_local", "kw_sci_astro", "kw_attractions"}
#: "format" stems that may match at the END of a token without a known prefix
#: (``portlincoln`` + ``times``, ``bambus`` + ``spiele``)
SUFFIX_STEMS_V11 = {
    "news", "herald", "times", "tribune", "gazette", "journal", "chronicle", "examiner", "sentinel", "dispatch",
    "ledger", "banner", "courier", "bulletin", "observer", "mirror", "telegraph", "tidning", "krant", "blad",
    "diario", "gazeta", "haber", "zeitung", "magazin", "magazine", "zeitschrift", "revista", "rivista", "periodico",
    "spiele", "spiel", "games", "game", "gamer", "cheats", "cheater", "poker", "casino", "sudoku", "mahjong",
    "scrabble", "lotto", "lottery", "bingo", "slots", "schach", "chess",
}
GROWTH_PREDICATES: list[tuple[str, int, str, list[str]]] = []


def _g(cls: int, name: str, meaning: str, stems: str) -> None:
    GROWTH_PREDICATES.append((name, cls, meaning, [s for s in stems.split() if s]))


_g(7, "kw2_news_local_formats", "地方报纸 / 通讯社 / 广电的格式词（后缀或前缀）", """
news herald times tribune gazette journal chronicle examiner sentinel dispatch ledger banner courier bulletin observer
mirror telegraph tidning krant blad diario gazeta haber zeitung magazin magazine zeitschrift revista rivista periodico
press radio tv telewizja televizja radiostation newsroom newsdesk newspaper newsportal nachrichtenportal
nachrichtenagentur newsagency newswire pressemitteilung pressrelease pressedienst pressekonferenz
redakcja redaccion redazione redaction editorial journalism journalismus journalist dziennikarz novinar zpravodaj
reportaz felieton wywiad wydawca nakladatel vydavatel verlag publisher gazet prasa presse stampa prensa
wiadomosci novosti zpravy noviny denik dnevnik vestnik aktualnosci informacje informacion informazioni informations
nieuws noticias notizie nouvelles haberler gazetesi ajans agency agentur agentura agenzia agencia""")
_g(3, "kw2_game_chess", "国际象棋与棋类俱乐部", """
schach chess schaak shakki sakk sah scacchi ajedrez echecs xadrez shogi xiangqi goban kbsb schachclub schachverein
schachturnier schachbund schachfreunde schachliga schachproblem schachtraining schachkurs schachjugend
schachverband schachbezirk schachkreis schachbundesliga schachbrett schachfiguren schachpartie schachaufgabe
schachunterricht schachlandesverband schachspieler schachspielerin schachweltmeister schacholympiade
chessclub chessgames chessvariants chessproblem chessbase chessdiagram chessnotation chess960
bridgeclub bridgeverein bridgeturnier skatclub skatverein doppelkopf jass tarock romme rommee canasta rummy
brettspiel brettspiele kartenspiel kartenspiele cardgame boardgame tabletop wuerfelspiel wuerfelspiele dice""")
_g(3, "kw2_game_quests_sims", "游戏名与类型词（任务、模拟、攻略站）", """
quest quests questzone siedler fsx flightsimulator flight-simulator sims simcity wow warcraft travian starcraft diablo
minecraft pokemon zelda mario sonic sega atari commodore amiga retro arcade emulator roms rom mod mods modding
rpg mmorpg mmo mmog fps rts moba dota dota2 lol league guildwars gw2 ffxiv ffxi finalfantasy runescape tibia metin
roblox fortnite pubg apex valorant overwatch counterstrike csgo hearthstone heroes hyperiums horadric eradain
spiele spielen spiel games game gaming gamer gamers gameplay zocken daddeln play playing
guide guides walkthrough walkthroughs loesung loesungen komplettloesung tipps tricks cheats cheat cheater cheatsheet
savegame savegames saves speedrun speedruns letsplay demo demos trainer keygen crack cracks serial serials
level levels levelguide maps map pack packs addon addons dlc patch patches""")
_g(5, "kw2_home_recipes", "食谱与家庭烹饪（窄化）", """
recipe recipes rezept rezepte ricetta ricette receta recetas recette recettes recept recepten przepis przepisy
cooking kochen kochrezept kochrezepte kochbuch kochbuecher cookbook cookbooks backrezept backrezepte backen bake
baking kitchen kueche kuechen cuisine culinary kulinaria kulinarny gotowanie gotowac cocina cocinar cucina cucinare
cozinha cozinhar koken matlagning madlavning resepti recepti kuharica kuhinja pastry patisserie konditorei
cake cakes kuchen torte torten dessert desserts cookie cookies kekse plaetzchen bread brot sourdough sauerteig
grillen grillrezepte bbq barbecue marinade saucen salsa pesto pasta salad salate suppe soup soups eintopf braten
einkochen einmachen canning sauerkraut kimchi kombucha foodblog foodblogs kochblog kochblogs foodblogger
yummy delicious lecker schnellrezept einfachrezepte hausmannskost familienrezepte lieblingsrezepte
kitchenstories chefkoch chefkochde lecker.de""")
_g(5, "kw2_home_garden", "园艺与植物（窄化）", """
garten garden giardino tuin jardin ogrod orchidee orchid orchids rhododendron bonsai ikebana pflanzen planten
wilde-planten jardipedia rosen rose rozen blumen flowers flower seeds saatgut baumschule gaertnerei gartenbau
landschaftsbau gartenpflege gartenplanung gartengestaltung gartencenter pflanzenhandel blumenhandel stauden
gehoelze strauch baeume obstbaum obstbaeume beeren erdbeeren himbeeren brombeeren johannisbeeren stachelbeeren
reben weinreben kletterpflanzen rankgitter pergola tulpen narzissen krokusse dahlien gladiolen lilien
sonnenblumen lavendel kraeuter kraeutergarten gemuese gemueseanbau salat tomaten gurken karotten moehren
radieschen erbsen bohnen kartoffeln kuerbis zucchini auberginen paprika chili knoblauch zwiebeln lauch sellerie
fenchel spargel rhabarber kompost kompostierung humus blumenerde duenger duengung mulch torf pflanzenschutz
schaedlinge schaedlingsbekaempfung unkraut schnecken blattlaeuse ameisen wespen hornissen bienen vogelhaus
vogelfutter nistkasten igel maeuse ratten wuehlmaeuse marder fuchs waschbaer reh hase kaninchen
gartenhaus gewachshaus treibhaus hochbeet beet beete rasen rasenmaeher rasenroboter bewaesserung sprinkler
brunnen brunnenbau teich teichbau pool schwimmbad whirlpool sauna terrasse terrassenbau pflaster pflastersteine
naturstein steinarbeiten landschaftsgaertner gartenlandschaftsbau""")
_g(5, "kw2_home_parenting", "家庭、育儿与家政（窄化）", """
mom moms mama mamas dad dads papa parenting parents parent family families familie familien familyeducation
dziecko dzieci mam tata baby babies saeugling kleinkind kleinkinder kinderwagen buggy windeln diapers diaper
kinderbett babybett hochstuhl kinderstuhl babyausstattung babysachen babykleidung babyspielzeug babynahrung
babybrei beikost schnuller babyflasche kita krippe kindergarten kindergaerten vorschule kinderbetreuung
kinderpflege tagesmutter tagespflege kinderhort schulkind schulkinder einschulung schulranzen schultuete
hausaufgaben nachhilfe kindergeburtstag kinderfest kinderparty kinderschminken kinderanimation kinderzauberer
haushalt haushaltswaren haushaltsgeraete haushaltsbedarf reinigung reinigungsfirma putzen putzfrau putzmittel
waschen waesche laundry buegeln waschmaschine trockner geschirrspueler kuehlschrank herd backofen mikrowelle
kaffeemaschine staubsauger muell muelltonne abfall entsorgung wertstoff wertstoffhof recyclinghof sperrmuell
haushaltshilfe familienhilfe familienberatung familienzentrum familienhaus familienkreis familienrat
erziehung erziehungsberatung erziehungstipps erziehungsratgeber kindererziehung kinderpsychologie
kinderentwicklung sprachentwicklung sprachfoerderung logopaedie ergotherapie fruehfoerderung
mobilitaetserziehung verkehrserziehung schwimmkurs schwimmunterricht musikunterricht musikschule kunstunterricht
malkurs kindertanz kinderballett kinderturnen kinderschwimmen kinderfussball kinderfreizeit ferienlager
feriencamp summercamp kidscamp jugendcamp zeltlager spielmobil spielraum spielzimmer kinderzimmer
kinderbett kinderhochstuhl kindersitz kindersicherung kinderschutz kinderunfall kinderkrankheiten kinderarzt
kinderarzte kinderklinik kinderheilkunde kinderpflege kinderbetreuung kindererziehung kinderernaehrung
kinderschuhe kinderkleidung kindermode kinderfahrrad kinderroller dreirad kinderhelm schulrucksack schultasche
maeppchen stifte bleistift buntstifte filzstifte wachsmaler knete kneten basteln bastelideen basteltipps
malen malvorlagen ausmalbilder ausmalen mandala mandalas kinderlieder kinderreime kinderwitze kinderbibel
kinderbuch kinderbucher kinderzeitschrift kindermagazin kinderfilm kinderkino kindertheater kindermusical
kinderkonzert kinderzirkus kinderfest kinderflohmarkt kinderbasar babyflohmarkt babymarkt babyschwimmen
babymassage babykurs babygymnastik elternkurs geburtsvorbereitung rueckbildung wochenbett
jugendamt jugendhilfe jugendschutz kinderjugendhilfe jugendpsychiatrie jugendpsychotherapie schulpsychologie
schulberatung bildungsberatung erziehungsberatungsstelle beratungsstelle familienberatungsstelle""")
_g(6, "kw2_kids_scouts_youth", "儿童组织：童军、青少年中心、营地、才艺班", """
scout scouts scouting troop troop893 pack cub cubscouts guides guide guidestas brigade brigades scoutgroup
youth youthclub youthcenter jugend jugendclub jugendhaus jugendzentrum jugendtreff juze jz kjg jungschar
ministranten ymca ywca boysandgirlsclub bgc boys girls kids kid kinder children child teens teen teenager
kidsplaza seventeen zui cavallfort midisegni dziecionline kinderland kinderwelt kinderzeit kinderdorf kinderhaus
kidsworld kidz kinderclub kidsclub kinderchor kindertanz kinderballett kinderturnen kinderschwimmen
kinderfussball kindergeburtstag kinderfreizeit kinderferien kinderprogramm kindersendung kinderfernsehen
kinderfilm kinderkino kindertheater kindermusical kinderkonzert kinderzirkus kinderfest kinderflohmarkt
kinderbasar kinderkleiderboerse kinderchor kinderorchester jugendchor jugendorchester jugendmusik jugendtheater
jugendfilm jugendkunst jugendkultur jugendszene jugendsprache jugendmode jugendbuch jugendliteratur
jugendmagazin jugendblog jugendportal jugendforum jugendparlament jugendring jugendwerk jugendverband
jugendverein jugendorganisation jugendbewegung jugendpflege jugendhilfe jugendamt jugendpsychologie
jugendpsychiatrie jugendpsychotherapie jugendberatung jugendhilfeeinrichtung jugendherbergswerk
camp camps campkinderland kindercamp kidscamp summercamp ferienlager zeltlager spielplatz playground
coloring ausmalbilder malvorlagen kidsgames kinderspiele jugendspiele lernspiele leerspiele
dancecenter dancecenter schoolofdance dance-school danceacademy balletstudio musiclessons
mathvids engineergirl formulaconversion verkeersborden cografya leerlingen scholieren studentville
leonardodavinci inventor inventors sciencefair scienceproject kidsscience sciencekids
nintendo gamesforkids kidsgamesonline freegamesforkids""")
_g(12, "kw2_soc_civic_local", "地方社团、教会与公益组织（窄化）", """
verein vereine verband verbaende dachverband bundesverband landesverband kreisverband bezirksverband ortsvorband
stadtverband regionalverband ortsverein ortsgemeinschaft dorfgemeinschaft dorfverein dorfhaus dorffest dorfleben
stadtteilverein bezirksverein buergerverein buergertreff heimatverein heimatfreunde heimatpflege heimatstube
vereinsheim vereinsregister vereinssatzung vereinsvorstand mitgliederversammlung jahreshauptversammlung
vorstandswahl kassenwart satzung geschaeftsordnung beitragsordnung ehrenmitglied foerderverein freundeskreis
unterstuetzerkreis ehrenamt ehrenamtsboerse ehrenamtsagentur ehrenamtszentrum freiwilligendienst
bundesfreiwilligendienst fsj fwd zivildienst jugendfreiwilligendienst
stiftung stiftungen stifter stiftungsrat stiftungsvorstand stiftungszweck gemeinnuetzig mildtaetig
sammlung sammelaktion spendenaktion hausammlung strassensammlung hilfswerk hilfsorganisation
entwicklungshilfe nothilfe fluechtlingshilfe migrationshilfe integrationshilfe integrationskurs
obdachlosenhilfe obdachlosenheim wohnungslosenhilfe suppenkueche essensausgabe kleiderkammer moebelspende
sachspenden geldspenden spendenkonto spendenlauf tafel foodbank
kirchengemeinde kirchenkreis kirchenprovinz kirchenbund kirchenrat kirchensteuer kirchgeld kirchenaustritt
gottesdienst andacht gebet gesangbuch kirchenchor kirchenmusik kirchenjahr taufe konfirmation kommunion firmung
seelsorge beichte missionar missionswerk missionsstation diakonie caritas
moscheegemeinde synagogengemeinde tempelgemeinde buddhistisches-zentrum zentrum sangha
pfadfinder jungschar ministranten kirchenjugend jugendpastoral
nachbarschaftshilfe nachbarschaftshaus nachbarschaftstreff nachbarschaftsladen quartierstreff
buergerinitiative buergerinitiativen friedensinitiative umweltinitiative verkehrsinitiative
elternbeirat elternvertretung schulelternbeirat klassenelternbeirat foerderverein schulverein""")

# ---------------------------------------------------------------------------
# version switch: v1 = a-priori set; v1.1 = v1 - retired + growth + suffix stems
# ---------------------------------------------------------------------------
import os as _os  # noqa: E402

VERSION = _os.environ.get("CURLIE_SEM_VERSION", "v1")
if VERSION == "v1.1":
    KEYWORD_PREDICATES = [p for p in KEYWORD_PREDICATES if p[0] not in RETIRED_V11] + GROWTH_PREDICATES
    _STEM_TO_PREDS = {}
    for _i, (_pid, _cls, _meaning, _stems) in enumerate(KEYWORD_PREDICATES):
        for _s in _stems:
            _STEM_TO_PREDS.setdefault(_s, []).append(_i)
    _VOCAB = frozenset(_STEM_TO_PREDS)
    _TOKEN_CACHE.clear()

PREDICATE_META = (
    [{"id": p, "expected_class": c, "kind": "tld", "meaning": m, "n_terms": len(t), "provenance": "a_priori"}
     for p, c, m, t in TLD_PREDICATES]
    + [{"id": p, "expected_class": c, "kind": "keyword", "meaning": m, "n_terms": len(s),
        "provenance": "growth_v1.1" if p in {g[0] for g in GROWTH_PREDICATES} else "a_priori"}
       for p, c, m, s in KEYWORD_PREDICATES]
)
SEMANTIC_COLUMNS = [m["id"] for m in PREDICATE_META]
