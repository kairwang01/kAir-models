"""Deterministic, template-based synthetic dataset generator.

No LLM API calls. Designed for the Round 0 smoke test: every sample is reproducible
from --seed alone, and every emitted line passes router_sample.schema.json
(see datasets/validate_jsonl.py).

CLI:
    python -m kair_models.datasets.build_synthetic --kind easy --n 1000 --seed 42 --out path.jsonl

Kinds:
    easy             single-intent, all args resolvable, needs_clarification false
    mixed            multi-intent or context-resolved; ~20% clarify
    hardcases        ambiguous / missing required args; >=70% clarify
    balance          per-tool balanced for stage `tool_specific_balance`
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys
from pathlib import Path
from typing import Iterator

from kair_models.contracts import (
    TOOL_IDS, REASON_CODES_BY_TOOL, default_args,
    ACTIVE_SURFACES, DAYPARTS, MOTION_CONTEXTS,
)

# ---------------------------------------------------------------------------
# Slot pools.
# Each entry is (display_in_utterance, canonical_value_for_args).
# For free-text args (recipient, message_body, destination, query) the two are equal.
# ---------------------------------------------------------------------------
SLOT_POOLS = {
    "mood": {
        "en": [("relaxing","relaxing"),("focus","focus"),("energetic","energetic"),
               ("sad","sad"),("romantic","romantic"),("party","party"),
               ("sleep","sleep"),("study","study")],
        "zh": [("放松","relaxing"),("专注","focus"),("活力","energetic"),("伤感","sad"),
               ("浪漫","romantic"),("派对","party"),("助眠","sleep"),("学习","study")],
    },
    "genre": {
        "en": [("lo-fi","lo-fi"),("classical","classical"),("rock","rock"),
               ("jazz","jazz"),("electronic","electronic"),("hip hop","hip hop")],
        "zh": [("华语流行","mandopop"),("古典","classical"),("摇滚","rock"),
               ("爵士","jazz"),("电子","electronic")],
    },
    "artist": {
        "en": [("Taylor Swift","Taylor Swift"),("The Weeknd","The Weeknd"),
               ("Adele","Adele"),("Drake","Drake")],
        "zh": [("周杰伦","周杰伦"),("邓紫棋","邓紫棋"),("陈奕迅","陈奕迅"),("林俊杰","林俊杰")],
    },
    "activity": {
        "en": [("commuting","commute"),("a workout","workout"),("studying","study"),
               ("cooking","cooking"),("driving","drive")],
        "zh": [("通勤","commute"),("健身","workout"),("学习","study"),
               ("做饭","cooking"),("开车","drive")],
    },
    "contact": {
        "en": [("Alice","Alice"),("Bob","Bob"),("Mom","Mom"),("Dad","Dad"),("Mike","Mike")],
        "zh": [("小明","小明"),("妈妈","妈妈"),("李哥","李哥"),("张三","张三"),("王经理","王经理")],
    },
    "msg_body": {
        "en": [("I'll be late","I'll be late"),("On my way","On my way"),
               ("Sounds good","Sounds good"),("Send me the address","Send me the address"),
               ("Can we reschedule?","Can we reschedule?")],
        "zh": [("我会晚点到","我会晚点到"),("在路上了","在路上了"),
               ("改个时间行吗","改个时间行吗"),("好的","好的"),("把地址发我","把地址发我")],
    },
    "destination": {
        "en": [("downtown Toronto","downtown Toronto"),("Pearson Airport","Pearson Airport"),
               ("the office","the office"),("home","home"),("Costco","Costco")],
        "zh": [("公司","公司"),("家里","家里"),("机场","机场"),
               ("市中心","市中心"),("图书馆","图书馆")],
    },
    "mode": {
        "en": [("transit","transit"),("walking","walk"),("driving","drive"),("biking","bike")],
        "zh": [("公交","transit"),("走路","walk"),("开车","drive"),("骑车","bike")],
    },
    "query": {
        "en": [("the weather in Vancouver","the weather in Vancouver"),
               ("WWDC keynote highlights","WWDC keynote highlights"),
               ("OPEC meeting outcome","OPEC meeting outcome"),
               ("how to season a cast iron pan","how to season a cast iron pan")],
        "zh": [("今天多伦多天气","今天多伦多天气"),("iPhone 18 发布","iPhone 18 发布"),
               ("加币兑人民币汇率","加币兑人民币汇率"),("如何煮咖啡","如何煮咖啡")],
    },
    "smalltalk": {
        "en": [("thanks!","Thanks for letting me know."),
               ("you're awesome","Glad I could help."),
               ("good morning","Good morning! Ready to go.")],
        "zh": [("谢谢","不客气，有需要随时叫我。"),
               ("早上好","早安，今天有什么计划？"),
               ("晚安","晚安，明天见。")],
    },
}

LANG_FOR = {"en": "en-CA", "zh": "zh-CN"}

UTTERANCE_PREFIXES = {
    "en": ["", "", "hey kAir, ", "kAir, ", "please ", "can you "],
    "zh": ["", "", "小空，", "kAir，", "请", "帮我"],
}
UTTERANCE_SUFFIXES = {
    "en": ["", "", " please", " for me", " if you can"],
    "zh": ["", "", "吧", "一下", "可以吗"],
}


def pick(rng: random.Random, slot: str, lang: str):
    return rng.choice(SLOT_POOLS[slot][lang])


# ---------------------------------------------------------------------------
# Templates per (kind, tool).
# Each template:
#   utt:    pattern with {slot} placeholders (display value substituted)
#   slots:  list of slot names to fill from SLOT_POOLS
#   args:   dict from arg_key to either "@<slot>" (use canonical) or a literal
#   reason: reason_code (must be in labels.yaml)
#   clarify, clarify_q (template, may use {slot}), conf: (lo, hi)
# ---------------------------------------------------------------------------
TEMPLATES: dict[tuple[str,str], list[dict]] = {
    # ===== easy =====
    ("easy","music.search_play"): [
        {"lang":"en","utt":"play some {mood} music","slots":["mood"],"args":{"mood":"@mood","play_now":True},"reason":"mood_request","clarify":False,"conf":(0.88,0.97)},
        {"lang":"en","utt":"put on {artist}","slots":["artist"],"args":{"artist":"@artist","play_now":True},"reason":"artist_request","clarify":False,"conf":(0.90,0.98)},
        {"lang":"en","utt":"play {genre}","slots":["genre"],"args":{"genre":"@genre","play_now":True},"reason":"genre_request","clarify":False,"conf":(0.86,0.96)},
        {"lang":"en","utt":"music for {activity}","slots":["activity"],"args":{"activity":"@activity","play_now":True},"reason":"activity_soundtrack","clarify":False,"conf":(0.83,0.93)},
        {"lang":"zh","utt":"放点{mood}的音乐","slots":["mood"],"args":{"mood":"@mood","play_now":True},"reason":"mood_request","clarify":False,"conf":(0.88,0.97)},
        {"lang":"zh","utt":"我想听{artist}","slots":["artist"],"args":{"artist":"@artist","play_now":True},"reason":"artist_request","clarify":False,"conf":(0.90,0.98)},
        {"lang":"zh","utt":"来点{genre}","slots":["genre"],"args":{"genre":"@genre","play_now":True},"reason":"genre_request","clarify":False,"conf":(0.85,0.95)},
        {"lang":"zh","utt":"{activity}的时候放点音乐","slots":["activity"],"args":{"activity":"@activity","play_now":True},"reason":"activity_soundtrack","clarify":False,"conf":(0.82,0.92)},
    ],
    ("easy","message.compose_send"): [
        {"lang":"en","utt":"tell {contact} {msg_body}","slots":["contact","msg_body"],"args":{"recipient":"@contact","message_body":"@msg_body","send_now":False},"reason":"direct_send","clarify":False,"conf":(0.88,0.97)},
        {"lang":"en","utt":"text {contact} that {msg_body}","slots":["contact","msg_body"],"args":{"recipient":"@contact","message_body":"@msg_body","send_now":False},"reason":"direct_send","clarify":False,"conf":(0.86,0.96)},
        {"lang":"zh","utt":"告诉{contact}{msg_body}","slots":["contact","msg_body"],"args":{"recipient":"@contact","message_body":"@msg_body","send_now":False},"reason":"direct_send","clarify":False,"conf":(0.88,0.97)},
        {"lang":"zh","utt":"给{contact}发消息说{msg_body}","slots":["contact","msg_body"],"args":{"recipient":"@contact","message_body":"@msg_body","send_now":False},"reason":"direct_send","clarify":False,"conf":(0.85,0.95)},
    ],
    ("easy","route.plan_navigate"): [
        {"lang":"en","utt":"navigate to {destination}","slots":["destination"],"args":{"destination":"@destination","navigate_now":True},"reason":"direct_navigate","clarify":False,"conf":(0.90,0.98)},
        {"lang":"en","utt":"how do I get to {destination} by {mode}","slots":["destination","mode"],"args":{"destination":"@destination","mode":"@mode","navigate_now":True},"reason":"direct_navigate","clarify":False,"conf":(0.87,0.96)},
        {"lang":"zh","utt":"导航到{destination}","slots":["destination"],"args":{"destination":"@destination","navigate_now":True},"reason":"direct_navigate","clarify":False,"conf":(0.90,0.98)},
        {"lang":"zh","utt":"{mode}怎么去{destination}","slots":["mode","destination"],"args":{"destination":"@destination","mode":"@mode","navigate_now":True},"reason":"direct_navigate","clarify":False,"conf":(0.87,0.96)},
    ],
    ("easy","search.web"): [
        {"lang":"en","utt":"search for {query}","slots":["query"],"args":{"query":"@query"},"reason":"factual_lookup","clarify":False,"conf":(0.90,0.98)},
        {"lang":"en","utt":"look up {query}","slots":["query"],"args":{"query":"@query"},"reason":"exploratory","clarify":False,"conf":(0.85,0.94)},
        {"lang":"zh","utt":"搜一下{query}","slots":["query"],"args":{"query":"@query"},"reason":"factual_lookup","clarify":False,"conf":(0.90,0.98)},
        {"lang":"zh","utt":"查查{query}","slots":["query"],"args":{"query":"@query"},"reason":"exploratory","clarify":False,"conf":(0.85,0.94)},
    ],
    ("easy","answer.direct"): [
        {"lang":"en","utt":"{smalltalk}","slots":["smalltalk"],"args":{"response_text":"@smalltalk"},"reason":"small_talk","clarify":False,"conf":(0.88,0.96)},
        {"lang":"zh","utt":"{smalltalk}","slots":["smalltalk"],"args":{"response_text":"@smalltalk"},"reason":"small_talk","clarify":False,"conf":(0.88,0.96)},
        {"lang":"en","utt":"what is kAir","slots":[],"args":{"response_text":"kAir is your chat-first super-app for getting things done in one tap."},"reason":"meta_app_question","clarify":False,"conf":(0.92,0.98)},
        {"lang":"zh","utt":"kAir 是什么","slots":[],"args":{"response_text":"kAir 是一个 chat-first 的超级应用，一句话就能调起下一步动作。"},"reason":"meta_app_question","clarify":False,"conf":(0.92,0.98)},
    ],

    # ===== mixed (code-switch + context-resolved) =====
    ("mixed","music.search_play"): [
        {"lang":"en","utt":"put on something while I'm {activity}","slots":["activity"],"args":{"activity":"@activity","play_now":True},"reason":"activity_soundtrack","clarify":False,"conf":(0.78,0.90),"context_hint":{"motion_context":"transit"}},
        {"lang":"zh","utt":"放点 {mood} 的 vibes","slots":["mood"],"args":{"mood":"@mood","play_now":True},"reason":"mood_request","clarify":False,"conf":(0.75,0.88)},
        {"lang":"en","utt":"I want some {genre}, maybe {mood}","slots":["genre","mood"],"args":{"genre":"@genre","mood":"@mood","play_now":True},"reason":"mood_request","clarify":False,"conf":(0.72,0.85)},
    ],
    ("mixed","message.compose_send"): [
        {"lang":"en","utt":"send {contact} a quick note","slots":["contact"],"args":{"recipient":"@contact","message_body":"Quick note from kAir","send_now":False},"reason":"missing_body","clarify":True,"clarify_q":"What should the note say?","conf":(0.45,0.65)},
        {"lang":"zh","utt":"发个消息说我晚点到","slots":[],"args":{"message_body":"我会晚点到","send_now":False},"reason":"missing_recipient","clarify":True,"clarify_q":"你要发给谁？","conf":(0.40,0.60)},
        {"lang":"en","utt":"tell {contact} I'll be late","slots":["contact"],"args":{"recipient":"@contact","message_body":"I'll be late","send_now":False},"reason":"direct_send","clarify":False,"conf":(0.84,0.93)},
    ],
    ("mixed","route.plan_navigate"): [
        {"lang":"en","utt":"head home","slots":[],"args":{"destination":"home","navigate_now":True},"reason":"direct_navigate","clarify":False,"conf":(0.78,0.90),"context_hint":{"long_term_tags":["lives in Toronto"]}},
        {"lang":"zh","utt":"用{mode}回去","slots":["mode"],"args":{"mode":"@mode","navigate_now":True},"reason":"missing_destination","clarify":True,"clarify_q":"目的地是哪里？","conf":(0.45,0.62)},
    ],
    ("mixed","search.web"): [
        {"lang":"en","utt":"any news about {query}","slots":["query"],"args":{"query":"@query","recency":"past_day"},"reason":"news_recency","clarify":False,"conf":(0.80,0.92)},
        {"lang":"zh","utt":"最近{query}有什么消息","slots":["query"],"args":{"query":"@query","recency":"past_week"},"reason":"news_recency","clarify":False,"conf":(0.78,0.90)},
    ],
    ("mixed","answer.direct"): [
        {"lang":"en","utt":"who built you","slots":[],"args":{"response_text":"I'm the kAir router model, built on a small open-weights base."},"reason":"meta_app_question","clarify":False,"conf":(0.85,0.95)},
        {"lang":"zh","utt":"你能干啥","slots":[],"args":{"response_text":"我可以路由到音乐、消息、导航、搜索这些动作上。"},"reason":"meta_app_question","clarify":False,"conf":(0.83,0.94)},
    ],

    # ===== hardcases (ambiguous / missing required) =====
    ("hardcases","music.search_play"): [
        {"lang":"en","utt":"play that song again","slots":[],"args":{"play_now":True},"reason":"context_insufficient","clarify":True,"clarify_q":"Which song? I don't have a recent track in this thread.","conf":(0.30,0.50)},
        {"lang":"zh","utt":"放刚才那首","slots":[],"args":{"play_now":True},"reason":"context_insufficient","clarify":True,"clarify_q":"哪一首？我这边没有最近播放记录。","conf":(0.30,0.50)},
    ],
    ("hardcases","message.compose_send"): [
        {"lang":"en","utt":"tell him I'll be late","slots":[],"args":{"message_body":"I'll be late","send_now":False},"reason":"ambiguous_recipient","clarify":True,"clarify_q":"Who is 'him'? Two contacts came up recently.","conf":(0.35,0.52)},
        {"lang":"zh","utt":"告诉他我晚点到","slots":[],"args":{"message_body":"我会晚点到","send_now":False},"reason":"ambiguous_recipient","clarify":True,"clarify_q":"是发给哪一位？","conf":(0.35,0.52)},
        {"lang":"en","utt":"send a message","slots":[],"args":{"message_body":"","send_now":False},"reason":"missing_body","clarify":True,"clarify_q":"What should the message say, and to whom?","conf":(0.25,0.45)},
    ],
    ("hardcases","route.plan_navigate"): [
        {"lang":"en","utt":"let's go","slots":[],"args":{"navigate_now":True},"reason":"missing_destination","clarify":True,"clarify_q":"Where to?","conf":(0.30,0.48)},
        {"lang":"zh","utt":"出发","slots":[],"args":{"navigate_now":True},"reason":"missing_destination","clarify":True,"clarify_q":"去哪里？","conf":(0.30,0.48)},
    ],
    ("hardcases","search.web"): [
        {"lang":"en","utt":"look it up","slots":[],"args":{"query":""},"reason":"context_insufficient","clarify":True,"clarify_q":"Look up what?","conf":(0.30,0.48)},
        {"lang":"zh","utt":"查一下","slots":[],"args":{"query":""},"reason":"context_insufficient","clarify":True,"clarify_q":"要查什么？","conf":(0.30,0.48)},
    ],
    ("hardcases","answer.direct"): [
        {"lang":"en","utt":"do the thing","slots":[],"args":{"response_text":"Could you tell me which thing? I want to make sure I do the right one."},"reason":"low_confidence_clarify","clarify":True,"clarify_q":"Which 'thing' do you mean?","conf":(0.20,0.40)},
    ],

    # ===== balance (per-tool balanced; reuse easy-style templates) =====
}
# balance reuses easy templates (the rotation is enforced at the kind-level driver).
for _tool in TOOL_IDS:
    TEMPLATES[("balance", _tool)] = TEMPLATES[("easy", _tool)] + TEMPLATES[("mixed", _tool)]


# ---------------------------------------------------------------------------
# Sample assembly
# ---------------------------------------------------------------------------
def make_context(rng: random.Random, hint: dict | None = None) -> dict:
    ctx = {
        "recent_behavior": rng.sample(
            ["opened music", "viewed map", "opened contact Alice", "dismissed route suggestion",
             "search past_week", "completed message to Mom", "opened settings"],
            k=rng.randint(0, 3),
        ),
        "active_surface": rng.choice(["chat", "voice", "home", "lockscreen"]),
        "daypart": rng.choice([*DAYPARTS, None]),
        "location_state": rng.choice([None, "Toronto", "Ottawa", "Vancouver"]),
        "motion_context": rng.choice([*MOTION_CONTEXTS, None]),
        "thread_depth": rng.randint(0, 4),
        "long_term_tags": [],
    }
    if hint:
        for k, v in hint.items():
            ctx[k] = v
    return ctx


def realize(template: dict, rng: random.Random, idx: int, kind: str) -> dict:
    lang = template["lang"]
    slot_vals = {s: pick(rng, s, lang) for s in template["slots"]}
    utt = template["utt"]
    for s, (display, _) in slot_vals.items():
        utt = utt.replace("{" + s + "}", display)
    utt = _vary_utterance(
        utt=utt,
        lang=lang,
        tool=_tool_for_template(template),
        rng=rng,
    )

    args = default_args(_tool_for_template(template))
    for k, v in template["args"].items():
        if isinstance(v, str) and v.startswith("@"):
            args[k] = slot_vals[v[1:]][1]
        else:
            args[k] = v

    needs_clarify = template["clarify"]
    clarify_q = None
    if needs_clarify:
        clarify_q = template.get("clarify_q") or "Could you give me a bit more detail?"
        if "{" in clarify_q:
            for s, (display, _) in slot_vals.items():
                clarify_q = clarify_q.replace("{" + s + "}", display)
        clarify_q = clarify_q[:140]

    confidence = round(rng.uniform(*template["conf"]), 2)

    sample_id = f"{kind}_{idx:06d}_" + hashlib.sha256(
        (utt + json.dumps(args, sort_keys=True)).encode("utf-8")
    ).hexdigest()[:8]

    return {
        "id": sample_id,
        "source": "synthetic",
        "language": LANG_FOR[lang],
        "utterance": utt,
        "context": make_context(rng, template.get("context_hint")),
        "label": {
            "tool": _tool_for_template(template),
            "args": args,
            "needs_clarification": needs_clarify,
            "clarification_question": clarify_q,
            "confidence": confidence,
            "reason_code": template["reason"],
        },
        "provenance": {
            "generator": f"build_synthetic.{kind}",
            "generator_version": "0.1.0",
            "shard": f"{kind}/shard_00",
        },
    }


def _vary_utterance(utt: str, lang: str, tool: str, rng: random.Random) -> str:
    if tool == "answer.direct":
        if utt.endswith(("?", "!", "！")):
            return utt
        return utt + rng.choice(["", ".", "!", "！" if lang == "zh" else "!"])

    prefix = rng.choice(UTTERANCE_PREFIXES[lang])
    suffix = rng.choice(UTTERANCE_SUFFIXES[lang])
    varied = f"{prefix}{utt}{suffix}".strip()
    return " ".join(varied.split()) if lang == "en" else varied


# Helper: figure out which tool a template belongs to by lookup in TEMPLATES.
_TEMPLATE_TOOL_INDEX = {id(tpl): tool for (kind, tool), tpls in TEMPLATES.items() for tpl in tpls}
def _tool_for_template(template: dict) -> str:
    return _TEMPLATE_TOOL_INDEX[id(template)]


# ---------------------------------------------------------------------------
# Drivers per kind
# ---------------------------------------------------------------------------
KIND_TOOL_WEIGHTS = {
    "easy":      {"music.search_play":25,"message.compose_send":20,"route.plan_navigate":20,"search.web":25,"answer.direct":10},
    "mixed":     {"music.search_play":22,"message.compose_send":22,"route.plan_navigate":22,"search.web":22,"answer.direct":12},
    "hardcases": {"music.search_play":15,"message.compose_send":30,"route.plan_navigate":20,"search.web":20,"answer.direct":15},
    "balance":   {t: 20 for t in TOOL_IDS},
}


def generate(kind: str, n: int, seed: int) -> Iterator[dict]:
    rng = random.Random(seed)
    weights = KIND_TOOL_WEIGHTS[kind]
    tools_pool = list(weights.keys())
    pool_weights = [weights[t] for t in tools_pool]
    seen_ids: set[str] = set()
    i = 0
    safety = 0
    while i < n and safety < n * 20:
        safety += 1
        tool = rng.choices(tools_pool, weights=pool_weights, k=1)[0]
        templates = TEMPLATES.get((kind, tool)) or TEMPLATES[("easy", tool)]
        tpl = rng.choice(templates)
        s = realize(tpl, rng, i, kind)
        if s["id"] in seen_ids:
            continue
        seen_ids.add(s["id"])
        yield s
        i += 1


def main(argv=None):
    p = argparse.ArgumentParser(description="Build a deterministic synthetic dataset.")
    p.add_argument("--kind", required=True, choices=list(KIND_TOOL_WEIGHTS.keys()))
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.out.open("w", encoding="utf-8") as f:
        for s in generate(args.kind, args.n, args.seed):
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            written += 1
    print(f"wrote {written} samples to {args.out}")


if __name__ == "__main__":
    main()
