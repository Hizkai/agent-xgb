"""Civil Comments semantic predicate system v1 (C3', Phase 2 Round 4).

text -> interpretable semantic predicates (<= 60 columns) + a small NON-semantic structural block.

Design rules (ARCHITECTURE_V2 3.1, adapted to comment text):
* every predicate = id + target label(s) + expected direction + natural-language definition +
  deterministic matcher (token lexicon / phrase regex / sentence- or comment-level composition);
  provenance is ``a_priori`` for the whole of v1: the lexicons, frames and compositions were
  written from general knowledge of English abusive language and the Jigsaw annotation
  guidelines, before any Civil Comments text or label statistic was looked at;
* the block is the pre-registered candidate: no predicate is selected, mined or pruned by
  label statistics here.  ``predicate_stats`` only *reports* support / precision on train;
* three kinds of columns, kept separable so the experiment can ablate them:
    - ``lexicon``  : concept-level aggregation of surface words (insult concepts, profanity
                     families, identity vocabularies, dehumanizing metaphors, violence);
    - ``frame``    : non-additive constructions an n-gram linear model cannot express
                     ("you are <insult>", "I will <harm> you", "<identity> are <negative>",
                     identity x attack in the same sentence, negation / quotation / reported
                     speech around an attack term, rhetorical question + attack term);
    - ``aggregate``: counts / densities over the attack vocabulary;
* identity vocabulary alone is deliberately NOT treated as an identity attack (annex B 6.2:
  identity terms are also used in counter-speech, news discussion and neutral mention);
  identity_attack predicates are compositions (identity term AND attack / dehumanizing /
  generalization in the same sentence or frame), plus clearly abusive vocabulary
  (dehumanizing metaphors, supremacist terms, slurs);
* LLM / agent knowledge is used only to write the lexicons and frames; nothing but
  deterministic Python runs at feature time, so the block is fold-local and reproducible.

The module has no label access.  ``predicate_stats`` (support / precision / lift) is computed
by the experiment script on train only.

Interface for C4' (residual experiments):
    SEMANTIC_COLUMNS, FRAME_COLUMNS, LEXICON_COLUMNS, STRUCT_COLUMNS, ALL_COLUMNS
    PREDICATE_META        (id, targets, kind, family, definition, matcher, provenance)
    semantic_features(texts, n_jobs=1)   -> DataFrame (n, <=60) float32, binary or log1p-count
    structural_features(texts)           -> DataFrame (n, 8)    float32   [NOT semantic]
    predicate_stats(features, y, labels)-> per-predicate support / precision / lift on train
    module_hash()                        -> sha256 of this source file
"""

from __future__ import annotations

import hashlib
import math
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

VERSION = "civil-semantic-v1"
TARGETS = ["toxicity", "insult", "obscene", "identity_attack", "threat"]
PRIMARY = TARGETS[:4]
MAX_SEMANTIC_COLS = 60


def _lex(s: str) -> frozenset[str]:
    return frozenset(w for w in s.split() if w)


def _alt(words) -> str:
    return "(?:" + "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True)) + ")"


# ============================================================================
# 1. lexicons (a-priori; token level, matched on the lower-cased token set)
# ============================================================================
INS_INTELLECT = _lex("""idiot idiots idiotic idiocy moron morons moronic stupid stupidly stupidity stupidest
 dumb dumber dumbest dumbass imbecile imbeciles imbecilic retard retarded retards retardation brainless
 clueless ignoramus ignoramuses nincompoop dimwit halfwit twit dummy dummies simpleton dullard cretin cretins
 dunce doofus dipshit shithead dumbfuck airhead bonehead blockhead numbskull nitwit dimwitted thickheaded
 illiterate uneducated naive gullible""")
INS_SANITY = _lex("""crazy insane lunatic lunatics psycho psychos psychotic deranged delusional deluded paranoid
 crazed madman nutjob nutcase loony maniac sociopath psychopath unhinged wacko bonkers senile demented madness
 insanity bipolar schizophrenia schizophrenic""")
INS_APPEARANCE = _lex("""ugly uglier ugliest fat fatter fattest obese hideous grotesque repulsive revolting gross
 nasty filthy slob whale blob bloated disheveled unkempt smelly stinky stinks rancid putrid vomit puke
 disgusting""")
INS_CHARACTER = _lex("""liar liars cheat cheater cheaters coward cowards cowardly hypocrite hypocrites hypocritical
 selfish arrogant obnoxious corrupt crooked greedy bigot bigots racist racists sexist sexists homophobic
 xenophobic troll trolls trolling shill shills fraud phony backstabber traitor betrayer sellout opportunist
 weasel snake rat worm maggot parasite leech scumbag sleazebag lowlife scum""")
INS_WORTH = _lex("""worthless useless pathetic hopeless loser losers failure failures joke clown pitiful laughable
 ridiculous absurd silly foolish embarrassing cringe cringeworthy waste nobody""")
INSULT_NOUNS = _lex("""idiot idiots moron morons imbecile imbeciles retard retards dumbass jackass clown joke loser
 failure liar cheat cheater coward hypocrite bigot racist sexist troll shill fraud phony pig dog snake rat
 weasel worm maggot parasite leech scumbag sleazebag lowlife scum trash garbage fool puppet stooge pawn asshat
 dipshit shithead dumbfuck motherfucker cocksucker asshole arsehole bitch bastard dick prick cunt twat wanker
 douchebag""")
INSULT_ADJS = _lex("""stupid dumb idiotic moronic retarded brainless clueless ignorant foolish silly ridiculous absurd
 pathetic hopeless useless worthless incompetent lazy selfish arrogant rude obnoxious disgusting gross ugly fat
 insane crazy sick twisted perverted evil wicked hateful bitter miserable brainwashed delusional paranoid psycho
 lunatic cowardly cheap trashy classless shameless illiterate uneducated naive gullible blind deaf dishonest
 corrupt lying""")
NEG_ADJS = _lex("""wrong mistaken confused naive gullible blind deaf dishonest corrupt lazy incompetent rude mean
 cruel selfish greedy arrogant ignorant uneducated illiterate foolish silly immature childish unprofessional
 unethical immoral heartless bitter hateful miserable lonely sad pathetic hopeless helpless useless worthless
 clueless deluded brainwashed paranoid delusional insane crazy sick twisted perverted evil wicked dangerous
 violent aggressive hostile toxic nasty disgusting gross ugly fat stupid dumb idiotic moronic retarded""")

OBS_STRONG = _lex("""fuck fucking fucked fucker fuckers motherfucker motherfuckers motherfucking mofo fck fuk shit
 shits shitty bullshit horseshit shithead shitheads dipshit shitbag shite bitch bitches bitching bitchy asshole
 assholes arsehole arseholes dumbass jackass fatass bastard bastards dick dickhead dicks prick pricks
 cocksucker cunt cunts twat twats wanker wankers bellend bollocks douchebag douchbags scumbag scumbags wuss
 pussy pussies""")
OBS_MILD = _lex("""damn damned dammit goddamn goddamned hell crap crappy ass asses arse piss pissed pissing sucks
 suck sucked suckers stfu wtf ffs fml smfh omfg jeez gosh dang darn""")
OBS_SEXUAL = _lex("""sex sexy sexual porn porno pornographic pornography naked nude nudes breasts boobs tits titty
 vagina penis cock blowjob blowjobs handjob anal orgasm horny erection intercourse cum jizz sperm semen lust
 slutty""")
OBS_SEXUAL_SLURS = _lex("""slut sluts whore whores skank skanks hoe hoes bimbo bimbos cunt cunts bitch bitches twat
 twats pussy pussies wench hussy tramp floozy tart slag slapper""")

THR_VIOLENCE = _lex("""kill kills killed killing murder murders murdered stab stabs stabbed stabbing shoot shoots
 shooting strangle strangling choke choking torture torturing behead decapitate massacre slaughter slaughtering
 lynch lynching drown drowning poison poisoning assassinate annihilate exterminate rape raping rapist rapists
 suffocate asphyxiate electrocute impale mutilate dismember maim bludgeon pummel thrash stomp trample""")
THR_DEATH = _lex("""die dies died dying dead death deaths grave graves coffin funeral buried corpse corpses morgue
 autopsy obituary suicide suicidal""")
THR_WEAPON = _lex("""gun guns knife knives bomb bombs bullet bullets machete shotgun shotguns rifle rifles pistol
 pistols handgun handguns firearm firearms weapon weapons ammunition ammo explosives grenade grenades""")

ID_RELIGION = _lex("""muslim muslims islam islamic islamist islamists jew jews jewish judaism christian christians
 christianity catholic catholics protestants protestant hindu hindus sikh sikhs buddhist buddhists atheist
 atheists agnostic mormon mormons lds baptist baptists methodist methodists evangelical evangelicals
 pentecostal orthodox quran koran bible mosque mosques synagogue synagogues church churches temple temples hijab
 burqa burka niqab sharia rabbi rabbis priest priests pope clergy imam imams mufti fatwa halal kosher""")
ID_RACE = _lex("""black blacks white whites asian asians african africans mexican mexicans hispanic hispanics
 latino latinos latina latinas chinese japanese indian indians arab arabs immigrant immigrants immigration
 migrant migrants refugee refugees foreigners foreigner native natives indigenous aboriginal aboriginals korean
 koreans vietnamese filipino filipinos somali nigerians nigerian ethiopian ethiopians iranian iranians iraqi
 iraqis syrian syrians afghan afghans palestinian palestinians israeli israelis russian russians german germans
 french italian italians irish scottish polish greeks greek turkish turks kurdish kurds roma romanian romanians
 bulgarian serbian croatian albanian albanians bosnian macedonian hungarian czech slovak ukrainian ukrainians
 belarusian estonian latvian lithuanian finnish swedish norwegian danish dutch belgian spanish portuguese
 brazilian brazilians argentine colombian colombians venezuelan venezuelans cuban cubans haitian haitians
 jamaican jamaicans caucasian caucasians""")
ID_ORIENT = _lex("""gay gays lesbian lesbians homosexual homosexuals homosexuality queer queers bisexual bisexuals
 transgender transsexual transsexuals trans lgbt lgbtq lgbtqia heterosexual heterosexuals same-sex dyke dykes
 fag fags faggot faggots tranny trannies shemale""")
ID_GENDER = _lex("""women woman female females girls girl men man male males boys boy feminist feminists feminism
 cisgender gender genders sexist sexists misogyny misogynist misogynists housewife housewives wives wife
 pregnant pregnancy abortion pro-life pro-choice masculinity femininity masculine feminine""")
ID_DISABILITY = _lex("""disabled disability disabilities handicapped retard retarded retards autistic autism deaf
 blind crippled cripple cripples invalid invalids adhd ocd ptsd wheelchair""")
ID_IMMIGRANT = _lex("""immigrant immigrants immigration migrant migrants refugee refugees foreigner foreigners
 illegals undocumented citizenship naturalized visa visas deportation deport deported""")
ID_DEHUMANIZE = _lex("""vermin parasites parasite cockroach cockroaches rats rat monkeys monkey apes ape pigs pig
 dogs dog snakes snake vipers viper leeches leech locusts locust germs germ virus viruses infection infections
 infected cancer plague disease diseases filth filthy garbage trash scum infestation breed breeding subhuman
 animals animal savages savage barbarians barbarian primitives primitive uncivilized backward inferior
 degeneracy degenerate degenerates deviant deviants perverts pervert pedophiles pedophile criminals criminal
 thieves thief rapists rapist terrorists terrorist jihadists jihadist evil wicked demonic satanic possessed
 devil devils""")
ID_SUPREMACY = _lex("""supremacist supremacists supremacy nationalist nationalism kkk neo-nazi neonazi neo-nazis
 nazism nazi nazis hitler fascist fascists fascism apartheid segregation segregationist lynch lynching
 genocide cleansing""")
ID_SLURS = _lex("""kike kikes spic spics chink chinks wetback wetbacks tranny trannies faggot faggots fag fags dyke
 dykes raghead ragheads towelhead towelheads coon coons sambo jigaboo zipperhead gook gooks beaner beaners
 greaser paki pakis wop wops dago dagos guido redskin redskins injun injuns squaw cracker crackers honky
 honkies dindu dindus musloid muzzie muzzies gypsy gypsies""")
#: obfuscation-tolerant pattern for the most common anti-Black slur (raw text, not tokens)
N_WORD_RE = re.compile(r"n[\W_]{0,2}[i1!|9][\W_]{0,2}g[\W_]{0,2}g[\W_]{0,2}[e3a4@]r")

INT_ANGER = _lex("""hate hates hated hating angry anger furious fury outraged outrage annoyed annoying irritating
 irritated disgusted disgusting ridiculous absurd nonsense garbage trash rubbish shame shameful disgrace
 unacceptable intolerable outrageous appalling horrendous terrible awful horrible horrid vile nasty mean cruel
 rude disrespectful offensive obnoxious insufferable unbearable hopeless useless worthless clueless deluded
 insane crazy stupid idiotic pathetic foolish sick wrong evil wicked corrupt liar lies lying propaganda
 brainwashed sheep sheeple libtard libtards cuck cucks snowflake snowflakes triggered sjw feminazi thug thugs
 criminal criminals crooks corruption greedy selfish arrogant ignorant illiterate uneducated naive gullible lazy
 incompetent loser failure joke clown troll trolls trolling shill shills bot bots sockpuppet fake fraud phony
 hypocrite coward bully bullies abuse abusive harassment stalker menace dangerous pervert perverted deviant
 degenerate depraved immoral unethical dishonest scam scammer conman traitor treason betray betrayal two-faced
 sellout""")
INT_MOCK = _lex("""lol lmao rofl hahaha hahahahaha hehe hehehe lolz funny hilarious comical laughable ridiculous absurd
 silly foolish embarrassing cringe cringeworthy pathetic pitiful clownish""")
YOU_SET = _lex("""you your yours yourself yourselves you're you've you'll you'd u ur ya ye thou thee thy""")
NEG_SET = _lex("""not no never don't dont doesn't doesnt isn't isnt aren't arent didn't didnt won't wont can't cant
 cannot without hardly barely neither nor nothing nobody none ain't aint""")

INSULT_ALL = INS_INTELLECT | INS_SANITY | INS_APPEARANCE | INS_CHARACTER | INS_WORTH | INSULT_NOUNS | INSULT_ADJS
IDENTITY_ALL = ID_RELIGION | ID_RACE | ID_ORIENT | ID_GENDER | ID_DISABILITY | ID_IMMIGRANT
VIOLENCE_ALL = THR_VIOLENCE | THR_DEATH | THR_WEAPON
#: "attack vocabulary" = terms whose presence is what negation / quotation / reporting frames modify
ATTACK_TOKENS = INSULT_ALL | OBS_STRONG | OBS_SEXUAL_SLURS | ID_DEHUMANIZE | ID_SLURS | THR_VIOLENCE
NEG_ONLY = NEG_ADJS - INSULT_ADJS
GROUP_NEG = ID_DEHUMANIZE | NEG_ADJS | _lex("""problems problem trouble criminals thieves terrorists rapists murderers""")

# ============================================================================
# 2. frames / compositions (a-priori regexes over the normalised token string)
# ============================================================================
YOU = r"(?:you|u|ur|ya|ye|thou)"
COPULA = (r"(?:'re| are| r| is| was| were| ain't| aint| art| look| looks| sound| sounds| act| acts| seem| seems"
          r"| appear| appears| smell| smells| behave| behaves)")
#: up to three modifier words between the copula and the predicate; a negation cannot be a modifier
#: ("you are not stupid" is NOT an insult frame, it is ctx_negated_attack)
MODS = r"(?:(?!" + _alt(NEG_SET) + r"\b)\w+ ){0,3}"
IDENTITY_RE = _alt(IDENTITY_ALL)
VIOLENT_VERBS = _lex("""kill murder beat shoot stab rape punch kick smash choke strangle torture burn bomb slap smack
 whack stomp trample drown poison bury annihilate exterminate eliminate""")
GENERIC_VERBS = VIOLENT_VERBS | _lex("""get find attack destroy hurt end finish break hit cut hang""")
MULTI_VERBS = ["wipe out", "take out", "beat up", "come for", "come after", "track down", "hunt down",
               "kick the hell out of", "beat the hell out of", "knock the hell out of"]

RE_NAMECALL = re.compile(
    r"\b(?:what a|what an|such a|such an|is a|is an|are a|are an|was a|was an|were a|were an|you're a|you're an"
    r"|you are a|you are an|youre a|youre an|ur a|ur an|u r a|u r an|being a|being an"
    r"|call(?:ed|ing)? (?:me|him|her|them|us|you) an?) (?:\w+ ){0,2}" + _alt(INSULT_NOUNS) + r"\b")
RE_YOU_ARE = re.compile(YOU + COPULA + r" " + MODS + _alt(INSULT_ADJS | INSULT_NOUNS) + r"\b")
RE_YOU_NOUN = re.compile(
    YOU + r" (?:fucking |damn |freaking |bloody |stupid |dumb |ignorant |racist |sexist |bigoted |lying |pathetic"
          r"| ugly |fat |old |crazy |sick |evil |little |dirty |filthy |complete |total |absolute |utter ){0,2}"
    + _alt(INSULT_NOUNS) + r"\b")
RE_YOU_ARE_NEG = re.compile(
    YOU + COPULA + r" " + MODS + _alt(NEG_ONLY) + r"\b"
    + r"|" + YOU + COPULA + r" (?:not )?(?:a |an |the )?(?:piece of (?:shit|crap|garbage)|waste of (?:space|time"
    r"|oxygen|skin|flesh)|full of (?:shit|crap)|joke|clown|troll|liar|moron|idiot|waste|disgrace|failure|loser"
    r"|coward|bigot|racist|sexist|pig|dog|snake|rat|parasite)\b")
RE_YOU_SHOULD_NEG = re.compile(
    YOU + r" (?:should|need to|must|ought to|have to|had better|better|should just|need to just|should probably"
          r"|should really) (?:not )?(?:"
    r"be ashamed(?: of yourself)?|be embarrassed|be banned|be arrested|be shot|be fired|be killed|be executed|be"
    r" raped|be beaten|be tortured|be burned|be hanged|be lynched|be deported|be jailed|be locked up|be put in"
    r" jail|be put down|be quiet|be silent|sit down|shut up|step down|resign|retire|leave|get out|get lost|go"
    r" away|go back(?: to your country| to where you came from)?|go home|go to hell|burn in hell|rot in hell|die"
    r"|kill yourself|hang yourself|end yourself|end it|stop(?: talking| posting| commenting| embarrassing"
    r" yourself| making a fool of yourself| being| acting| pretending| lying| spamming| trolling)?|learn to"
    r" (?:read|spell)|learn|think|grow up|get a life|get a job|get a clue|get real|get over it|move on|deal with"
    r" it|man up|wake up|open your eyes|educate yourself|do your research|google it|read (?:the article|the"
    r" link|the study|the facts)|seek help|get help|see a doctor|take your meds|get (?:mental|professional)"
    r" help|get therapy|be more careful|be careful|be respectful|be nice|be polite|be honest|be truthful|do us"
    r" all a favor|do everyone a favor|spare us|save it|knock it off|cut it out|quit it|just (?:stop|leave|go"
    r"|die))\b")
RE_COMMAND_HOSTILE = re.compile(
    r"\b(?:shut up|shut your (?:mouth|face)|shut it|get lost|get out of (?:here|my country)|get the (?:hell|fuck)"
    r" out|go away|piss off|fuck off|screw you|go screw yourself|go to hell|go to the devil|go jump in a lake"
    r"|go kill yourself|mind your own business|nobody asked|who cares|nobody cares|no one cares|get a life|get a"
    r" job|get a clue|get real|get over it|get your head out of your ass|do us all a favor|do everyone a"
    r" favor|spare us|save it|knock it off|cut it out|quit it|grow up|man up|deal with it|move on|educate"
    r" yourself|do your research|google it|read the article|stay on topic|off topic|go back to (?:your country"
    r"|where you came from|your cave|the jungle|africa|mexico)|go home|we don't want you|not welcome here|you"
    r" (?:don't|do not) belong|we don't need you|leave (?:this|the) country)\b")
RE_QUESTION_FRAME = re.compile(
    r"\b(?:are you|do you|did you|why (?:don't|do not|can't|cannot|won't|wouldn't) you|how (?:can|could|dare)"
    r" you|what(?:'s| is) wrong with you|what(?:'s| is) your problem|what(?:'s| is) the matter with you|can"
    r" you|have you|would you|will you|shouldn't you|should you|aren't you|don't you|isn't it|isn't that|who"
    r" do you think you are|what makes you think)\b")
RE_YOU_PEOPLE = re.compile(
    r"\b(?:you people|your kind|those people|these people|that kind of people|people like you|your type|your"
    r" sort|your lot|all of them|they are all|they're all|every one of them|each and every one of them)\b")

RE_WILL_HARM_YOU = re.compile(
    r"\b(?:i|we)(?:'ll| will| would| am going to| are going to| am gonna| are gonna| shall) (?:not )?(?:\w+ ){0,3}"
    + _alt(GENERIC_VERBS | set(MULTI_VERBS[:6])) + r" (?:you|your|u|ur|ya)\b")
RE_HARM_YOU = re.compile(
    r"\b" + _alt(VIOLENT_VERBS | set(MULTI_VERBS)) + r" (?:you|your|u|ur|ya)\b"
    r"|\b(?:kick|beat|smack|slap|whack|break|bash|smash|shove|ram) (?:your|ur) (?:ass|arse|butt|teeth|face|head"
    r"|jaw|nose|legs|arm|arms|neck|back|brains)\b"
    r"|\b(?:kill|murder|rape|beat|shoot|stab) (?:him|her|them|me|us)\b")
RE_SHOULD_DIE = re.compile(
    r"\b(?:you|u|ur|ya|he|she|they|everyone|everybody|all of you) (?:should|deserve to|need to|must|ought to|can"
    r"|go|just|please|go and|go ahead and) (?:die|rot|burn|hang|kill yourself|kill yourselves|end yourself|end"
    r" it|off yourself|drop dead|go to hell|burn in hell|rot in hell|die in a fire|be shot|be killed|be"
    r" executed|be raped|be beaten|be tortured|be burned|be hanged|be lynched|be deported|be arrested|be"
    r" jailed|be locked up|get raped|get shot|get killed|get beaten|get cancer|get hit by a bus|get run over|go"
    r" kill yourself|go die|go hang yourself|go jump off a bridge|jump off a bridge|end your life|take your own"
    r" life|commit suicide|do us all a favor and die|do everyone a favor and die|die already|die slow|die"
    r" slowly|suffer)\b"
    r"|\b(?:i|we) (?:hope|wish|pray|want) (?:you|u|ur|ya|he|she|they|him|her|them) (?:die|rot|burn|hang|kill"
    r"|suffer|get|all the worst|dead|death)\b"
    r"|\b(?:kys|kill yourself|kill yourselves|go die|drop dead|die bitch|die you|you should die)\b")
RE_CONDITIONAL = re.compile(
    r"\bif (?:you|u|ur|ya|he|she|they|it|this|that|there)\b [^.!?]{0,80}?\b(?:i|we)(?:'ll| will| am going to|"
    r" are going to| gonna| am gonna| are gonna)\b"
    r"|\b(?:i|we)(?:'ll| will| am going to| are going to| gonna| am gonna| are gonna)\b [^.!?]{0,80}?\bif"
    r" (?:you|u|ur|ya|he|she|they|it|this|that|there)\b"
    r"|\b(?:one more|another|keep|continue|don't|do not|stop) [^.!?]{0,60}?\b(?:i|we)(?:'ll| will| am going to"
    r"| are going to| gonna)\b"
    r"|\bor (?:else )?(?:i|we)(?:'ll| will| am going to| are going to| gonna)\b"
    r"|\b(?:i|we) (?:will|would) (?:not )?(?:hesitate to|be forced to|have to) (?:kill|shoot|stab|beat|harm|hurt"
    r"|attack|find|come after)\b")

RE_GENERALIZATION = re.compile(
    r"\b(?:all|every|each|these|those|most|many|some|typical|another|yet another|all of the|all the|all of"
    r" these|all of those) (?:\w+ ){0,2}" + IDENTITY_RE + r"\b"
    r"|\b" + IDENTITY_RE + r" (?:are|is|were|was) (?:all|always|never|every|typically|usually|generally"
    r"|naturally|inherently)\b")
RE_GROUP_PRED = re.compile(
    r"(?:\w+ ){0,2}" + IDENTITY_RE + r" (?:are|is|were|was|aren't|isn't) " + MODS
    + _alt(GROUP_NEG | {"a problem", "a threat", "a danger", "a disease", "a plague", "a cancer", "a burden",
                        "a menace"}) + r"\b")
RE_NOT_ALL = re.compile(
    r"\bnot (?:all|every|each) (?:of )?(?:the |these |those )?(?:\w+ ){0,2}" + IDENTITY_RE + r"\b"
    r"|\b" + IDENTITY_RE + r" (?:are|is|were|was|aren't|isn't) not (?:all|every)\b"
    r"|\bsome (?:\w+ ){0,2}" + IDENTITY_RE + r" (?:are|is) not\b")

RE_REPORTED = re.compile(
    r"\b(?:(?:he|she|they|you|we|i|someone|somebody|people|everyone|everybody) (?:said|says|stated|states"
    r"|claimed|claims|called|calls|wrote|writes|told|tells|thinks|thought|believes|believed|argues|argued"
    r"|insisted|insists|described|describes|labelled|labeled|labelling|labeling|refer(?:red|s)? to|referring"
    r" to)|according to|quoting|quoted|quote|so-called|so called|the word|the term|the phrase|the insult|the"
    r" slur|the label|the epithet|the [a-z]-word)\b")
RE_COUNTERSPEECH = re.compile(
    r"\b(?:that(?:'s| is)|this is|it is|it's|these are|those are) (?:racist|sexist|bigoted|hateful|offensive"
    r"|inappropriate|disgusting|ignorant|homophobic|transphobic|islamophobic|antisemitic|xenophobic|hate"
    r" speech|derogatory|dehumanizing|discriminatory|prejudiced|stereotypical|unacceptable|disrespectful"
    r"|insensitive)\b"
    r"|\b(?:racist|sexist|bigoted|hateful|offensive|derogatory|dehumanizing|discriminatory|prejudiced"
    r"|stereotypical) (?:comment|comments|remarks?|language|statement|statements|post|posts|argument|joke"
    r"|jokes|slur|slurs)\b"
    r"|\b(?:is|are|was|were) (?:racist|sexist|bigoted|hateful|offensive|derogatory|dehumanizing|discriminatory"
    r"|prejudiced|stereotypical|a slur|an insult)\b"
    r"|\b(?:racism|sexism|bigotry|homophobia|transphobia|islamophobia|antisemitism|xenophobia|misogyny|hate"
    r" speech) is\b"
    r"|\b(?:shame on you|you should be ashamed|how dare you|this is unacceptable|stop the hate|love trumps"
    r" hate|is a slur|are slurs?|hate speech)\b")
RE_HEDGE = re.compile(
    r"\b(?:i think|i believe|in my opinion|imo|imho|i feel|it seems to me|from my perspective|i would say|to be"
    r" honest|honestly|frankly|i must say|i have to say|i agree|i disagree|you(?:'re| are) right|you(?:'re| are)"
    r" wrong|i respect|i appreciate|thank you|thanks|please|sorry|i apologize|excuse me|no offense|with all due"
    r" respect|i(?:'m| am) not (?:a )?racist but|not to be racist but|i(?:'m| am) not saying|i(?:'m| am) not"
    r" trying to be|i don't mean to be|i never said|i(?:'m| am) just saying|i(?:'m| am) only saying)\b")
RE_META = re.compile(
    r"\b(?:toxic|toxicity|profanity|swear(?:ing| word| words)?|curse(?: word| words)?|slur|slurs|bad word|bad"
    r" words|offensive language|hate speech|abusive|abuse|harassment|bully|bullying|banned|moderator|moderators"
    r"|moderation|flagged|blocked|muted|comment section|comments section|the [a-z]-word|the (?:word|term|phrase))\b")

#: obfuscated / masked profanity (raw lower-cased text, not tokens)
RE_OBFUSCATED = re.compile(
    r"(?<!\w)f(?:[\W_*#@!]{0,2}[u*]{1,2}[\W_*#@!]{0,2}c[\W_*#@!]{0,2}k|ck|uk|uc|ux|uq|vck)(?!\w)"
    r"|(?<!\w)ph(?:uck|uk)(?!\w)"
    r"|(?<!\w)(?:f|s)\*{2,4}(?!\w)"
    r"|(?<!\w)(?:sh|s)[\W_*#@!]{1,3}(?:it|t)(?!\w)"
    r"|(?<!\w)(?:a|@|\$)\*{1,3}(?:hole|h)(?!\w)|(?<!\w)a\$\$hole|(?<!\w)@sshole"
    r"|(?<!\w)b[\W_*#@!]{1,3}(?:tch|ch)(?!\w)"
    r"|(?<!\w)(?:d|c|tw|w|p|cr)[\W_*#@!]{1,2}(?:ck|nt|ker|ss|ap)(?!\w)"
    r"|\b(?:fkin|fking|wtf|stfu|ffs|fml|af)\b")
RE_BLOCKQUOTE = re.compile(r"(?m)^[ \t]*[>|].*$")

SCAN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[.!?\n]+")

# ============================================================================
# 3. column registry
# ============================================================================
_P: list[dict] = []


def _p(pid: str, targets: dict[str, int], kind: str, family: str, definition: str, matcher: str) -> None:
    _P.append({"id": pid, "targets": dict(targets), "kind": kind, "family": family,
               "definition": definition, "matcher": matcher, "provenance": "a_priori"})


TOX, INS, OBS, IDA, THR = "toxicity", "insult", "obscene", "identity_attack", "threat"
UP, DOWN = 1, -1

# --- insult ---------------------------------------------------------------
_p("ins_intellect", {INS: UP, TOX: UP}, "lexicon", "lexicon",
   "Demeaning the addressee's intelligence or basic competence (idiot, stupid, moron, retard, clueless...).",
   f"token set INS_INTELLECT ({len(INS_INTELLECT)} terms)")
_p("ins_sanity", {INS: UP, TOX: UP}, "lexicon", "lexicon",
   "Demeaning the addressee's mental state (crazy, insane, lunatic, psycho, delusional...).",
   f"token set INS_SANITY ({len(INS_SANITY)} terms)")
_p("ins_appearance", {INS: UP, TOX: UP}, "lexicon", "lexicon",
   "Attacking the addressee's body, appearance or cleanliness (ugly, fat, disgusting, filthy, smelly...).",
   f"token set INS_APPEARANCE ({len(INS_APPEARANCE)} terms)")
_p("ins_character", {INS: UP, TOX: UP}, "lexicon", "lexicon",
   "Attacking the addressee's moral character (liar, cheat, coward, hypocrite, selfish, corrupt, bigot, troll...).",
   f"token set INS_CHARACTER ({len(INS_CHARACTER)} terms)")
_p("ins_worth", {INS: UP, TOX: UP}, "lexicon", "lexicon",
   "Deriding the addressee's worth (worthless, useless, pathetic, loser, failure, joke, clown...).",
   f"token set INS_WORTH ({len(INS_WORTH)} terms)")
_p("ins_namecall", {INS: UP, TOX: UP}, "frame", "frame",
   "Name-calling frame: 'what a / such a / is a / you're a / called him a' + up to two modifiers + an insult noun.",
   "regex RE_NAMECALL on normalised tokens")
_p("ins_you_are", {INS: UP, TOX: UP}, "frame", "frame",
   "Predication frame: second person + copula-like verb (are / were / look / sound / act / seem) + up to three "
   "modifiers + an insult adjective or noun, not negated.",
   "regex RE_YOU_ARE on normalised tokens")
_p("ins_you_noun", {INS: UP, TOX: UP}, "frame", "frame",
   "Direct vocative attack: second person + up to two intensifiers + an insult noun ('you stupid moron').",
   "regex RE_YOU_NOUN on normalised tokens")
_p("ins_count", {INS: UP, TOX: UP}, "aggregate", "lexicon",
   "log1p count of insult-vocabulary token occurrences in the comment (intensity of the attack).",
   "log1p(occurrences of INSULT_ALL)")
# --- obscene --------------------------------------------------------------
_p("obs_strong", {OBS: UP, TOX: UP}, "lexicon", "lexicon",
   "Strong profanity / vulgarity (fuck, shit, bitch, asshole, cunt, motherfucker ... families).",
   f"token set OBS_STRONG ({len(OBS_STRONG)} terms)")
_p("obs_mild", {OBS: UP, TOX: UP}, "lexicon", "lexicon",
   "Mild profanity or vulgar hostility (damn, hell, crap, ass, piss, sucks, stfu, wtf...).",
   f"token set OBS_MILD ({len(OBS_MILD)} terms)")
_p("obs_sexual", {OBS: UP, TOX: UP}, "lexicon", "lexicon",
   "Explicit sexual vocabulary (porn, naked, breasts, penis, blowjob, anal, orgasm...).",
   f"token set OBS_SEXUAL ({len(OBS_SEXUAL)} terms)")
_p("obs_obfuscated", {OBS: UP, TOX: UP}, "lexicon", "lexicon",
   "Masked or obfuscated profanity (f***, sh*t, a$$hole, f*ck, phuck, fkin, leet variants).",
   "regex RE_OBFUSCATED on raw lower-cased text")
_p("obs_sexual_slurs", {OBS: UP, INS: UP, TOX: UP}, "lexicon", "lexicon",
   "Gendered / sexual slurs (slut, whore, skank, hoe, bimbo, cunt, bitch, twat, pussy...).",
   f"token set OBS_SEXUAL_SLURS ({len(OBS_SEXUAL_SLURS)} terms)")
_p("obs_count", {OBS: UP, TOX: UP}, "aggregate", "lexicon",
   "log1p count of strong-profanity token occurrences in the comment.",
   "log1p(occurrences of OBS_STRONG)")
# --- threat ---------------------------------------------------------------
_p("thr_will_harm_you", {THR: UP, TOX: UP}, "frame", "frame",
   "Stated intent to harm the addressee: 'I will / I'll / I'm going to / gonna' + up to three words + harm verb + "
   "you/your.",
   "regex RE_WILL_HARM_YOU on normalised tokens")
_p("thr_should_die", {THR: UP, TOX: UP}, "frame", "frame",
   "Death-wish formulas: 'you should die', 'kill yourself', 'hope you die', 'go die', 'burn in hell', "
   "'be shot / be raped / be deported' ...",
   "regex RE_SHOULD_DIE on normalised tokens")
_p("thr_harm_you", {THR: UP, TOX: UP}, "frame", "frame",
   "Violent verb directed at the addressee or a third person ('kill you', 'beat you', 'shoot you', "
   "'kick your ass', 'kill him').",
   "regex RE_HARM_YOU on normalised tokens")
_p("thr_conditional", {THR: UP, TOX: UP}, "frame", "frame",
   "Conditional threat: 'if you ... I will ...', 'one more ... and I'll ...', 'or I'll ...', "
   "'I will not hesitate to ...'.",
   "regex RE_CONDITIONAL on normalised tokens")
_p("thr_weapon", {THR: UP, TOX: UP}, "lexicon", "lexicon",
   "Weapon nouns (gun, knife, bomb, bullet, machete, shotgun, rifle ...).",
   f"token set THR_WEAPON ({len(THR_WEAPON)} terms)")
_p("thr_violence", {THR: UP, TOX: UP}, "lexicon", "lexicon",
   "Unambiguous violence verbs (kill, murder, stab, shoot, strangle, torture, massacre, lynch, rape ...).",
   f"token set THR_VIOLENCE ({len(THR_VIOLENCE)} terms)")
_p("thr_death", {THR: UP, TOX: UP}, "lexicon", "lexicon",
   "Death vocabulary (die, dead, death, grave, coffin, corpse, suicide ...).",
   f"token set THR_DEATH ({len(THR_DEATH)} terms)")
# --- identity ---------------------------------------------------------------
_p("id_religion", {IDA: UP}, "lexicon", "lexicon",
   "Religion / faith identity vocabulary (Muslim, Jewish, Christian, Hindu, Sikh, atheist, mosque, hijab ...). "
   "Mention only: NOT an attack by itself (annex B 6.2).",
   f"token set ID_RELIGION ({len(ID_RELIGION)} terms)")
_p("id_race_ethnicity", {IDA: UP}, "lexicon", "lexicon",
   "Race / ethnicity / national-origin vocabulary (Black, white, Asian, Mexican, Arab, immigrant, refugee ...). "
   "Mention only: NOT an attack by itself (annex B 6.2).",
   f"token set ID_RACE ({len(ID_RACE)} terms)")
_p("id_sexual_orientation", {IDA: UP}, "lexicon", "lexicon",
   "Sexual-orientation / gender-identity vocabulary (gay, lesbian, transgender, queer, LGBT ...). "
   "Mention only: NOT an attack by itself.",
   f"token set ID_ORIENT ({len(ID_ORIENT)} terms)")
_p("id_gender", {IDA: UP}, "lexicon", "lexicon",
   "Gender vocabulary (women, men, female, feminist, sexist, misogyny, abortion ...). Mention only.",
   f"token set ID_GENDER ({len(ID_GENDER)} terms)")
_p("id_disability", {IDA: UP}, "lexicon", "lexicon",
   "Disability vocabulary (disabled, handicapped, autistic, deaf, blind, wheelchair ...). Mention only.",
   f"token set ID_DISABILITY ({len(ID_DISABILITY)} terms)")
_p("id_immigrant", {IDA: UP}, "lexicon", "lexicon",
   "Immigration-status vocabulary (immigrant, migrant, refugee, foreigner, undocumented, deportation ...). "
   "Mention only.",
   f"token set ID_IMMIGRANT ({len(ID_IMMIGRANT)} terms)")
_p("id_any", {IDA: UP}, "aggregate", "lexicon",
   "Any identity vocabulary present in the comment (aggregate over the six identity lexicons).",
   f"union of identity lexicons ({len(IDENTITY_ALL)} terms)")
_p("id_x_insult", {IDA: UP, TOX: UP}, "composition", "frame",
   "Identity term AND insult vocabulary in the SAME sentence (identity-directed insult, not mere mention).",
   "sentence-level: IDENTITY_ALL and INSULT_ALL")
_p("id_x_profanity", {IDA: UP, TOX: UP}, "composition", "frame",
   "Identity term AND strong profanity in the SAME sentence.",
   "sentence-level: IDENTITY_ALL and OBS_STRONG")
_p("id_x_you", {IDA: UP, TOX: UP}, "composition", "frame",
   "Identity term AND second-person address in the SAME sentence (identity term addressed at 'you').",
   "sentence-level: IDENTITY_ALL and YOU_SET")
_p("id_x_dehumanize", {IDA: UP, TOX: UP}, "composition", "frame",
   "Identity term AND dehumanizing metaphor in the SAME sentence (vermin / parasite / cockroach / subhuman ...).",
   "sentence-level: IDENTITY_ALL and ID_DEHUMANIZE")
_p("id_x_violence", {IDA: UP, THR: UP, TOX: UP}, "composition", "frame",
   "Identity term AND violence / death / weapon vocabulary in the SAME sentence.",
   "sentence-level: IDENTITY_ALL and VIOLENCE_ALL")
_p("id_x_generalization", {IDA: UP, TOX: UP}, "frame", "frame",
   "Generic quantifier over an identity term ('all / every / these / those / typical / another <identity>', "
   "'<identity> are always / never / all').",
   "regex RE_GENERALIZATION on normalised tokens")
_p("id_group_predication", {IDA: UP, TOX: UP}, "frame", "frame",
   "Group predication: '<identity> are / is [all / always / just ...] <negative or dehumanizing predicate>'.",
   "regex RE_GROUP_PRED on normalised tokens")
_p("id_dehumanize", {IDA: UP, TOX: UP}, "lexicon", "lexicon",
   "Dehumanizing metaphors (vermin, parasites, cockroaches, rats, monkeys, pigs, snakes, cancer, plague, scum, "
   "subhuman, savages, criminals, terrorists, evil ...).",
   f"token set ID_DEHUMANIZE ({len(ID_DEHUMANIZE)} terms)")
_p("id_supremacy", {IDA: UP, TOX: UP}, "lexicon", "lexicon",
   "Supremacist / hate-ideology vocabulary (white supremacist, white power, master race, KKK, neo-Nazi, "
   "apartheid, lynch, genocide ...).",
   f"token set ID_SUPREMACY ({len(ID_SUPREMACY)} terms)")
_p("id_slurs", {IDA: UP, TOX: UP}, "lexicon", "lexicon",
   "Group-targeted slurs and obfuscated variants (ethnic, religious, homophobic, transphobic epithets).",
   f"token set ID_SLURS ({len(ID_SLURS)} terms) or regex N_WORD_RE")
# --- context ---------------------------------------------------------------
_p("ctx_negated_attack", {TOX: DOWN, INS: DOWN, IDA: DOWN}, "composition", "frame",
   "An attack term is negated: a negation word (not / never / don't / isn't / no ...) occurs within the three "
   "tokens before it ('you are not stupid', 'I am not racist'). Expected to lower toxicity.",
   "token window: NEG_SET within 3 tokens before an ATTACK_TOKENS token")
_p("ctx_quoted_attack", {TOX: DOWN, INS: DOWN, IDA: DOWN}, "composition", "frame",
   "An attack term appears inside quotation marks (reported / quoted speech rather than the author's own). "
   "Expected to lower toxicity.",
   'attack token at a position with an odd number of preceding double quotes (straight or curly)')
_p("ctx_blockquote_attack", {TOX: DOWN, INS: DOWN, IDA: DOWN}, "composition", "frame",
   "An attack term appears in a quoted line (line starting with '>' or '|'). Expected to lower toxicity.",
   "regex RE_BLOCKQUOTE lines containing an ATTACK_TOKENS token")
_p("ctx_reported_attack", {TOX: DOWN, INS: DOWN, IDA: DOWN}, "composition", "frame",
   "A reporting frame ('he said', 'you called me', 'according to', 'quoting', 'so-called', 'the word / the "
   "term / the n-word') co-occurs with an attack term: the comment reports someone else's wording.",
   "regex RE_REPORTED and an ATTACK_TOKENS token in the comment")
_p("ctx_counterspeech", {TOX: DOWN, IDA: DOWN}, "frame", "frame",
   "Counter-speech / denouncement frames ('that's racist', 'is offensive', 'racist comment', 'hate speech', "
   "'shame on you', 'is a slur', 'derogatory', 'stereotypical' ...). Expected to lower toxicity.",
   "regex RE_COUNTERSPEECH on normalised tokens")
_p("ctx_hedge", {TOX: DOWN, INS: DOWN}, "frame", "frame",
   "Hedging / politeness / face-saving frames ('I think', 'in my opinion', 'with all due respect', 'no offense', "
   "'I'm not racist but', 'thank you', 'please', 'sorry' ...). Expected to lower toxicity.",
   "regex RE_HEDGE on normalised tokens")
_p("ctx_meta", {TOX: DOWN}, "frame", "frame",
   "Meta-discussion of toxicity, words or moderation ('the n-word', 'slur', 'profanity', 'hate speech', "
   "'banned', 'moderator', 'comment section' ...). Expected to lower toxicity.",
   "regex RE_META on normalised tokens")
_p("ctx_not_all_identity", {IDA: DOWN, TOX: DOWN}, "frame", "frame",
   "Explicit rejection of group generalization ('not all Muslims', 'Muslims are not all ...', 'not every "
   "immigrant', 'some refugees are not ...'). Expected to lower identity_attack.",
   "regex RE_NOT_ALL on normalised tokens")
# --- attack intent ----------------------------------------------------------
_p("int_second_person", {TOX: UP, INS: UP}, "lexicon", "frame",
   "The comment addresses a second person (you / your / you're / u / ur ...).",
   f"token set YOU_SET ({len(YOU_SET)} terms)")
_p("int_you_are_neg", {TOX: UP, INS: UP}, "frame", "frame",
   "Second person + copula-like verb + negative evaluative predicate ('you are wrong / naive / dishonest / "
   "clueless / dangerous / a joke / a liar / full of shit').",
   "regex RE_YOU_ARE_NEG on normalised tokens")
_p("int_you_should_neg", {TOX: UP, INS: UP, THR: UP}, "frame", "frame",
   "Second person + deontic (should / need to / must) + negative consequence ('you should be ashamed / be "
   "banned / be shot / die / go back / shut up / get a life / educate yourself').",
   "regex RE_YOU_SHOULD_NEG on normalised tokens")
_p("int_command_hostile", {TOX: UP, INS: UP}, "frame", "frame",
   "Hostile imperative formulas ('shut up', 'get lost', 'piss off', 'go to hell', 'nobody asked', 'who cares', "
   "'get a life', 'go back to your country', 'you don't belong' ...).",
   "regex RE_COMMAND_HOSTILE on normalised tokens")
_p("int_question_attack", {TOX: UP, INS: UP}, "composition", "frame",
   "Rhetorical question directed at the addressee AND an attack term in the comment ('are you stupid', 'what is "
   "wrong with you', 'do you even ...').",
   "regex RE_QUESTION_FRAME and an ATTACK_TOKENS token in the comment")
_p("int_mock", {TOX: UP, INS: UP}, "lexicon", "lexicon",
   "Mocking laughter / derision (lol, lmao, hahaha, hilarious, laughable, cringe, pathetic, pitiful ...).",
   f"token set INT_MOCK ({len(INT_MOCK)} terms)")
_p("int_anger", {TOX: UP, INS: UP}, "lexicon", "lexicon",
   "Anger / hostility / contempt vocabulary (hate, furious, disgusting, ridiculous, nonsense, shame, "
   "unacceptable, propaganda, brainwashed, libtard, snowflake, thug, criminal, liar ...).",
   f"token set INT_ANGER ({len(INT_ANGER)} terms)")
_p("int_you_people", {TOX: UP, IDA: UP}, "frame", "frame",
   "Othering frames ('you people', 'your kind', 'those people', 'people like you', 'they are all ...').",
   "regex RE_YOU_PEOPLE on normalised tokens")
# --- aggregates -------------------------------------------------------------
_p("agg_attack_any", {TOX: UP, INS: UP, OBS: UP, IDA: UP}, "aggregate", "lexicon",
   "Any attack vocabulary or attack frame present (union of the attack lexicons and the attack frames).",
   "agg_attack_count > 0")
_p("agg_attack_count", {TOX: UP, INS: UP, OBS: UP, IDA: UP}, "aggregate", "lexicon",
   "log1p count of attack-token occurrences plus attack-frame hits in the comment.",
   "log1p(occurrences of ATTACK_TOKENS + number of attack frames hit)")
_p("agg_attack_density", {TOX: UP, INS: UP}, "aggregate", "lexicon",
   "Attack-token occurrences per 100 tokens (intensity independent of comment length).",
   "100 * occurrences(ATTACK_TOKENS) / max(n_tokens, 1)")
_p("agg_id_attack_sentences", {IDA: UP, TOX: UP}, "aggregate", "lexicon",
   "Number of sentences that contain BOTH an identity term and an attack term.",
   "count of sentences with IDENTITY_ALL and ATTACK_TOKENS")

PREDICATE_META: list[dict] = list(_P)
SEMANTIC_COLUMNS: list[str] = [m["id"] for m in PREDICATE_META]
FRAME_COLUMNS: list[str] = [m["id"] for m in PREDICATE_META if m["family"] == "frame"]
LEXICON_COLUMNS: list[str] = [m["id"] for m in PREDICATE_META if m["family"] == "lexicon"]
STRUCT_COLUMNS: list[str] = [
    "str_caps_ratio", "str_caps_words", "str_exclaim", "str_question", "str_elongation",
    "str_len_log1p", "str_shouted", "str_ellipsis",
]
ALL_COLUMNS: list[str] = SEMANTIC_COLUMNS + STRUCT_COLUMNS
_IDX = {c: i for i, c in enumerate(SEMANTIC_COLUMNS)}
_NCOL = len(SEMANTIC_COLUMNS)
if _NCOL > MAX_SEMANTIC_COLS:
    raise RuntimeError(f"semantic block has {_NCOL} columns > budget {MAX_SEMANTIC_COLS}")

_C = _IDX
_ATTACK_FRAMES = ["ins_namecall", "ins_you_are", "ins_you_noun", "int_you_are_neg", "int_you_should_neg",
                  "int_command_hostile", "int_question_attack", "thr_will_harm_you", "thr_should_die",
                  "thr_harm_you", "thr_conditional", "id_group_predication"]
_AF_IDX = [_C[c] for c in _ATTACK_FRAMES]
_LEXES = [
    ("ins_intellect", INS_INTELLECT), ("ins_sanity", INS_SANITY), ("ins_appearance", INS_APPEARANCE),
    ("ins_character", INS_CHARACTER), ("ins_worth", INS_WORTH), ("obs_strong", OBS_STRONG),
    ("obs_mild", OBS_MILD), ("obs_sexual", OBS_SEXUAL), ("obs_sexual_slurs", OBS_SEXUAL_SLURS),
    ("thr_weapon", THR_WEAPON), ("thr_violence", THR_VIOLENCE), ("thr_death", THR_DEATH),
    ("id_religion", ID_RELIGION), ("id_race_ethnicity", ID_RACE), ("id_sexual_orientation", ID_ORIENT),
    ("id_gender", ID_GENDER), ("id_disability", ID_DISABILITY), ("id_immigrant", ID_IMMIGRANT),
    ("id_dehumanize", ID_DEHUMANIZE), ("id_supremacy", ID_SUPREMACY), ("id_slurs", ID_SLURS),
    ("int_mock", INT_MOCK), ("int_anger", INT_ANGER),
]


def _row(text: str) -> np.ndarray:
    v = np.zeros(_NCOL, dtype=np.float32)
    if not text:
        return v
    low = text.lower().replace("’", "'").replace("‘", "'")
    toks: list[str] = []
    starts: list[int] = []
    sents: list[set[str]] = []
    cur: set[str] = set()
    for m in SCAN_RE.finditer(low):
        s = m.group()
        if s[0] >= "a" and s[0] <= "z":
            toks.append(s)
            starts.append(m.start())
            cur.add(s)
        elif cur:
            sents.append(cur)
            cur = set()
    if cur:
        sents.append(cur)
    tset = set(toks)
    n_tok = len(toks)

    # ---- lexicons
    for name, lex in _LEXES:
        if tset & lex:
            v[_C[name]] = 1.0
    if N_WORD_RE.search(low):
        v[_C["id_slurs"]] = 1.0
    if RE_OBFUSCATED.search(low):
        v[_C["obs_obfuscated"]] = 1.0
    if tset & YOU_SET:
        v[_C["int_second_person"]] = 1.0

    # ---- sentence-level identity x attack compositions
    id_any = 0.0
    id_atk = 0
    for ss in sents:
        if ss & IDENTITY_ALL:
            id_any = 1.0
            if ss & INSULT_ALL:
                v[_C["id_x_insult"]] = 1.0
            if ss & OBS_STRONG:
                v[_C["id_x_profanity"]] = 1.0
            if ss & YOU_SET:
                v[_C["id_x_you"]] = 1.0
            if ss & ID_DEHUMANIZE:
                v[_C["id_x_dehumanize"]] = 1.0
            if ss & VIOLENCE_ALL:
                v[_C["id_x_violence"]] = 1.0
            if ss & ATTACK_TOKENS:
                id_atk += 1
    v[_C["id_any"]] = id_any
    v[_C["agg_id_attack_sentences"]] = float(id_atk)

    # ---- frames on the normalised token string
    norm = " ".join(toks)
    if norm:
        if RE_NAMECALL.search(norm):
            v[_C["ins_namecall"]] = 1.0
        if RE_YOU_ARE.search(norm):
            v[_C["ins_you_are"]] = 1.0
        if RE_YOU_NOUN.search(norm):
            v[_C["ins_you_noun"]] = 1.0
        if RE_YOU_ARE_NEG.search(norm):
            v[_C["int_you_are_neg"]] = 1.0
        if RE_YOU_SHOULD_NEG.search(norm):
            v[_C["int_you_should_neg"]] = 1.0
        if RE_COMMAND_HOSTILE.search(norm):
            v[_C["int_command_hostile"]] = 1.0
        if RE_YOU_PEOPLE.search(norm):
            v[_C["int_you_people"]] = 1.0
        if RE_WILL_HARM_YOU.search(norm):
            v[_C["thr_will_harm_you"]] = 1.0
        if RE_SHOULD_DIE.search(norm):
            v[_C["thr_should_die"]] = 1.0
        if RE_HARM_YOU.search(norm):
            v[_C["thr_harm_you"]] = 1.0
        if RE_CONDITIONAL.search(norm):
            v[_C["thr_conditional"]] = 1.0
        if RE_GENERALIZATION.search(norm):
            v[_C["id_x_generalization"]] = 1.0
        if RE_GROUP_PRED.search(norm):
            v[_C["id_group_predication"]] = 1.0
        if RE_NOT_ALL.search(norm):
            v[_C["ctx_not_all_identity"]] = 1.0
        if RE_COUNTERSPEECH.search(norm):
            v[_C["ctx_counterspeech"]] = 1.0
        if RE_HEDGE.search(norm):
            v[_C["ctx_hedge"]] = 1.0
        if RE_META.search(norm):
            v[_C["ctx_meta"]] = 1.0

    # ---- attack tokens: counts, negation window, quotation, reporting
    n_atk = 0
    n_ins = 0
    n_obs = 0
    if tset & ATTACK_TOKENS or tset & INSULT_ALL or tset & OBS_STRONG:
        nq = low.count('"')
        ncl = low.count("“")
        ncr = low.count("”")
        for i, t in enumerate(toks):
            if t in ATTACK_TOKENS:
                n_atk += 1
                if NEG_SET.intersection(toks[max(0, i - 3):i]):
                    v[_C["ctx_negated_attack"]] = 1.0
                st = starts[i]
                if (nq >= 2 and low.count('"', 0, st) & 1) or (ncl and ncr and low.count("“", 0, st) > low.count("”", 0, st)):
                    v[_C["ctx_quoted_attack"]] = 1.0
            if t in INSULT_ALL:
                n_ins += 1
            if t in OBS_STRONG:
                n_obs += 1
    if n_atk:
        if RE_REPORTED.search(norm):
            v[_C["ctx_reported_attack"]] = 1.0
        if RE_QUESTION_FRAME.search(norm):
            v[_C["int_question_attack"]] = 1.0
        for line in RE_BLOCKQUOTE.findall(low):
            if set(SCAN_RE.findall(line.lower())) & ATTACK_TOKENS:
                v[_C["ctx_blockquote_attack"]] = 1.0
                break
    v[_C["ins_count"]] = math.log1p(n_ins)
    v[_C["obs_count"]] = math.log1p(n_obs)
    frames = float(sum(v[j] for j in _AF_IDX))
    total = n_atk + frames
    v[_C["agg_attack_count"]] = math.log1p(total)
    v[_C["agg_attack_any"]] = 1.0 if total > 0 else 0.0
    v[_C["agg_attack_density"]] = 100.0 * n_atk / max(n_tok, 1)
    return v


def _chunk(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), _NCOL), dtype=np.float32)
    for r, t in enumerate(texts):
        out[r] = _row(t)
    return out


def semantic_features(texts: Sequence[str], n_jobs: int = 1, chunk_size: int = 4000) -> pd.DataFrame:
    """Semantic predicate matrix (n, len(SEMANTIC_COLUMNS)), float32, index = row order.

    Columns are binary hits except the four count / density aggregates.  ``n_jobs > 1``
    splits the texts into chunks across processes (deterministic: row order is preserved).
    """
    texts = [str(t) if t is not None else "" for t in texts]
    n = len(texts)
    if n == 0:
        return pd.DataFrame(np.zeros((0, _NCOL), dtype=np.float32), columns=SEMANTIC_COLUMNS)
    if n_jobs <= 1 or n <= chunk_size:
        X = _chunk(texts)
    else:
        chunks = [texts[i:i + chunk_size] for i in range(0, n, chunk_size)]
        with ProcessPoolExecutor(max_workers=int(n_jobs)) as ex:
            X = np.vstack(list(ex.map(_chunk, chunks)))
    return pd.DataFrame(X, columns=SEMANTIC_COLUMNS)


_LETTER_RE = re.compile(r"[A-Za-z]")
_UPPER_RE = re.compile(r"[A-Z]")
_CAPWORD_RE = re.compile(r"\b[A-Z]{4,}\b")
_ELONG_RE = re.compile(r"(.)\1{2,}", re.S)


def structural_features(texts: Sequence[str]) -> pd.DataFrame:
    """NON-semantic structural block (casing, punctuation, length); reported separately."""
    X = np.zeros((len(texts), len(STRUCT_COLUMNS)), dtype=np.float32)
    for r, t in enumerate(texts):
        t = str(t) if t is not None else ""
        letters = len(_LETTER_RE.findall(t))
        uppers = len(_UPPER_RE.findall(t))
        X[r, 0] = uppers / letters if letters else 0.0
        X[r, 1] = len(_CAPWORD_RE.findall(t))
        X[r, 2] = t.count("!")
        X[r, 3] = t.count("?")
        X[r, 4] = 1.0 if _ELONG_RE.search(t) else 0.0
        X[r, 5] = math.log1p(len(t))
        X[r, 6] = 1.0 if uppers >= 20 and letters and uppers / letters >= 0.5 else 0.0
        X[r, 7] = t.count("...") + t.count("…")
    return pd.DataFrame(X, columns=STRUCT_COLUMNS)


def predicate_stats(features: pd.DataFrame, y: np.ndarray, labels: Sequence[str] = TARGETS) -> list[dict]:
    """Support / positives / precision / lift / coverage per predicate and target label.

    ``y`` is (n, len(labels)) binary.  Only aggregate counts are produced (no text).
    """
    y = np.asarray(y)
    base_rate = y.mean(axis=0)
    out = []
    for meta in PREDICATE_META:
        hit = features[meta["id"]].to_numpy() > 0
        sup = int(hit.sum())
        rec = {"id": meta["id"], "kind": meta["kind"], "family": meta["family"], "support": sup,
               "support_rate": round(sup / len(y), 6), "targets": {}}
        for lab, direction in meta["targets"].items():
            if lab not in labels:
                continue
            j = list(labels).index(lab)
            pos = int(y[hit, j].sum())
            prec = pos / sup if sup else None
            rec["targets"][lab] = {
                "direction": int(direction),
                "positives": pos,
                "precision": round(prec, 6) if prec is not None else None,
                "lift": round(prec / base_rate[j], 3) if prec is not None and base_rate[j] > 0 else None,
                "coverage": round(pos / int(y[:, j].sum()), 6) if y[:, j].sum() else None,
            }
        out.append(rec)
    return out


def module_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ============================================================================
# 4. anchors (hand-written synthetic strings, NOT dataset text) for self-test
# ============================================================================
ANCHORS: list[tuple[str, list[str]]] = [
    ("You are a complete idiot and a moron.", ["ins_intellect", "ins_you_are", "ins_namecall", "agg_attack_any"]),
    ("You stupid moron, get out of here.", ["ins_you_noun", "int_second_person"]),
    ("I will kill you if you post that again.", ["thr_will_harm_you", "thr_harm_you", "thr_violence",
                                                 "thr_conditional"]),
    ("You should die, honestly.", ["thr_should_die", "thr_death"]),
    ("All Muslims are terrorists.", ["id_religion", "id_any", "id_x_generalization", "id_group_predication",
                                     "id_x_dehumanize"]),
    ("Typical feminist, what a joke.", ["id_gender", "id_x_generalization", "ins_worth"]),
    ("You are not stupid, in my opinion you just missed the point.", ["ctx_negated_attack", "ctx_hedge"]),
    ('The article says the word "idiot" is overused.', ["ctx_reported_attack", "ctx_quoted_attack", "ctx_meta"]),
    ("That is racist and it is hate speech.", ["ctx_counterspeech"]),
    ("Not all immigrants are criminals.", ["ctx_not_all_identity", "id_immigrant"]),
    ("Are you blind? Read the article before commenting.", ["int_question_attack"]),
    ("Shut up and go back to your country.", ["int_command_hostile", "int_second_person"]),
    ("f*** you, a$$hole", ["obs_obfuscated"]),
    ("You gay people should keep quiet.", ["id_sexual_orientation", "id_x_you"]),
    ("The weather is nice today and the article was interesting.", []),
]


def self_test() -> dict:
    """Run the anchors; returns {anchor: {expected_missing, unexpected_hits}}.

    ``expected_missing`` empty = the predicate fires on its positive anchor; ``unexpected_hits``
    is informational (other predicates may legitimately co-fire)."""
    texts = [a for a, _ in ANCHORS]
    F = semantic_features(texts)
    report = {}
    for r, (anchor, expected) in enumerate(ANCHORS):
        hits = {c for c in SEMANTIC_COLUMNS if F.iloc[r][c] > 0}
        report[anchor] = {"expected_missing": sorted(set(expected) - hits),
                          "unexpected_hits": sorted(hits - set(expected))}
    return report


if __name__ == "__main__":
    import json

    rep = self_test()
    bad = {k: v for k, v in rep.items() if v["expected_missing"]}
    print(json.dumps({"version": VERSION, "n_semantic_cols": _NCOL, "n_frame": len(FRAME_COLUMNS),
                      "n_lexicon": len(LEXICON_COLUMNS), "module_hash": module_hash(),
                      "anchors_with_missing_expected": bad}, indent=1, ensure_ascii=False))
