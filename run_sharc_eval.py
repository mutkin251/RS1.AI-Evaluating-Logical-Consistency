"""
Multi-turn evaluation script - OpenRouter API
ShARC + LoCoMo (single-hop & multi-hop only)

Changelog / notes:
  - fixed LoCoMo parser to actually resolve evidence refs into session text
  - LoCoMo only uses category 1 (single-hop) and category 4 (multi-hop),
    the rest need stuff this script doesn't do (date math, world knowledge, etc.)
  - can now loop over multiple models in one run, results get saved per model

Usage:
    python run_sharc_eval.py
"""

import json, os, random, time
from pathlib import Path
from openai import OpenAI

# API key comes from the environment - see setup notes at the bottom of this file
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise SystemExit(
        "OPENROUTER_API_KEY is not set. "
        "Run `export OPENROUTER_API_KEY=sk-...` (or set it in your env) before starting this script."
    )

# models to run, in order. these three did best in the checkpoint 6 sweep,
# the other two are still here just commented out in case I want to rerun them later
MODELS_TO_RUN = [
    "openai/gpt-4o-mini",
    "mistralai/ministral-8b-2512",
    # "google/gemma-3-12b-it",
    # "mistralai/ministral-14b-2512",
    "meta-llama/llama-3.1-8b-instruct"
]

# config
SHARC_PATH = "sharc_train.json"
LOCOMO_PATH = "locomo10.json"
N_EXAMPLES = 200 # ShARC examples per run
N_LOCOMO = 50  # LoCoMo QA pairs per run
RANDOM_SEED = 1111

RUN_HISTORY_STRATEGIES = True
RUN_NEEDLE_PLACEMENT = True
RUN_POLLUTION_TEST = True
RUN_LOCOMO = True   # set False if locomo10.json not present

# LoCoMo categories to include:
#   1 = single-hop (one fact, one session) - directly tests history reading
#   4 = multi-hop (facts across sessions) - directly tests cross-turn reasoning
#   2 = temporal - skip (needs date arithmetic + world knowledge)
#   3 = open-domain - skip (needs external facts)
#   5 = adversarial - skip (unanswerable by design)
LOCOMO_CATEGORIES = {1, 4}

NOISE_TURNS = [
    ("Do you live in the United States?", "Yes"),
    ("Have you filed taxes this year?", "No"),
    ("Are you currently employed?", "Yes"),
    ("Do you own a car?", "No"),
    ("Have you travelled abroad recently?", "Yes"),
]

FINAL_ANSWERS = {"yes", "no", "irrelevant"}
DEPTH_BUCKETS = ["turn_0", "turn_1_2", "turn_3plus"]

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)


# model call

def call_model(prompt: str, model: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=150,
                extra_headers={
                    "HTTP-Referer": "https://github.com/sharc-eval",
                    "X-Title":      "ShARC Multi-Turn Eval",
                },
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            wait = 2 ** attempt
            print(f"    API error ({e}), retrying in {wait}s...")
            time.sleep(wait)
    return "ERROR: max retries exceeded"


# small helpers

def normalize(text: str) -> str:
    return text.strip().rstrip(".!?,").lower()

def is_exact_match(gold: str, pred: str) -> bool:
    return normalize(gold) == normalize(pred)

def soft_match(gold: str, pred: str) -> bool:
    return normalize(gold) in normalize(pred)

def turn_depth_bucket(history: list) -> str:
    n = len(history)
    if n == 0:  return "turn_0"
    if n <= 2:  return "turn_1_2"
    return "turn_3plus"

def compute_metrics(rows: list) -> dict:
    final_rows = [r for r in rows if normalize(r["gold"]) in FINAL_ANSWERS]
    em_score   = None
    if final_rows:
        correct  = sum(1 for r in final_rows if is_exact_match(r["gold"], r["model_output"]))
        em_score = round(correct / len(final_rows), 3)
    fuq_rate = round(
        sum(1 for r in rows if normalize(r["model_output"]) not in FINAL_ANSWERS)
        / max(len(rows), 1), 3
    )
    depth_em, depth_n = {}, {}
    for bucket in DEPTH_BUCKETS:
        br = [r for r in final_rows if r.get("turn_depth") == bucket]
        depth_n[bucket] = len(br)
        if br:
            c = sum(1 for r in br if is_exact_match(r["gold"], r["model_output"]))
            depth_em[bucket] = round(c / len(br), 3)
        else:
            depth_em[bucket] = None
    return {
        "n_total":     len(rows),
        "n_scoreable": len(final_rows),
        "em_accuracy": em_score,
        "fuq_rate":    fuq_rate,
        "depth_em":    depth_em,
        "depth_n":     depth_n,
    }


# ShARC prompt builders

INSTRUCTION = (
    "Based on the rule text and conversation history, answer the question. "
    "If you can answer, reply with exactly one word: Yes, No, or Irrelevant. "
    "If you need more information, ask ONE follow-up yes/no question."
)

def _preamble(ex: dict, history_override=None) -> str:
    snippet   = ex["snippet"]
    question  = ex["question"]
    scenario  = ex.get("scenario", "")
    history   = history_override if history_override is not None else ex.get("history", [])
    hist_text = ""
    if history:
        lines     = [f"Q: {h['follow_up_question']}  A: {h['follow_up_answer']}" for h in history]
        hist_text = "Conversation history so far:\n" + "\n".join(lines) + "\n\n"
    scen_text = f"User's situation: {scenario}\n\n" if scenario else ""
    return f"Rule text:\n{snippet}\n\n{scen_text}{hist_text}User question: {question}\n\n"

def prompt_full_history(ex, history_override=None):
    return _preamble(ex, history_override) + INSTRUCTION

def prompt_no_history(ex):
    return _preamble(ex, history_override=[]) + INSTRUCTION

def prompt_summary_history(ex):
    history   = ex.get("history", [])
    confirmed = [h["follow_up_question"] for h in history if h["follow_up_answer"].lower() == "yes"]
    denied    = [h["follow_up_question"] for h in history if h["follow_up_answer"].lower() == "no"]
    parts = []
    if confirmed: parts.append("Confirmed: " + "; ".join(confirmed))
    if denied:    parts.append("Not applicable: " + "; ".join(denied))
    hist_text = ("Summary of prior conversation:\n" + "\n".join(parts) + "\n\n") if parts else ""
    scen_text = f"User's situation: {ex.get('scenario','')}\n\n" if ex.get("scenario") else ""
    return (f"Rule text:\n{ex['snippet']}\n\n{scen_text}{hist_text}"
            f"User question: {ex['question']}\n\n" + INSTRUCTION)

def prompt_window_k(ex, k=2):
    h = ex.get("history", [])
    return prompt_full_history(ex, history_override=h[-k:] if len(h) > k else h)

SHARC_STRATEGIES = {
    "full_history":    prompt_full_history,
    "no_history":      prompt_no_history,
    "summary_history": prompt_summary_history,
    "window_2":        lambda ex: prompt_window_k(ex, k=2),
}


# LoCoMo loader

def _resolve_evidence_sessions(evidence_refs: list, conv: dict) -> list:
    """
    Given evidence refs like ['D1:3', 'D2:8'], returns text of
    each referenced session (capped at 3 sessions ~3k tokens max).
    """
    sessions_needed = set()
    for ref in evidence_refs:
        try:
            sessions_needed.add(int(ref.split(":")[0][1:]))
        except (IndexError, ValueError):
            pass
    session_texts = []
    for snum in sorted(sessions_needed)[:3]:
        turns = conv.get(f"session_{snum}", [])
        if turns:
            lines = [f"{t.get('speaker','?')}: {t.get('text','')}"
                     for t in turns if t.get("text")]
            session_texts.append(f"[Session {snum}]\n" + "\n".join(lines))
    return session_texts


def load_locomo_examples(path: str, categories: set, n: int, seed: int) -> list:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    examples = []
    for item in raw:
        conv    = item["conversation"]
        qa_list = item["qa"]
        for qa in qa_list:
            cat = qa.get("category")
            if cat not in categories:
                continue
            if "answer" not in qa:          # adversarial - no gold answer
                continue
            ctx = _resolve_evidence_sessions(qa.get("evidence", []), conv)
            if not ctx:
                continue
            examples.append({
                "question":         qa["question"],
                "gold_answer":      qa["answer"],
                "category":         cat,
                "category_label":   {1: "single-hop", 4: "multi-hop"}.get(cat, str(cat)),
                "evidence_refs":    qa.get("evidence", []),
                "context_sessions": ctx,
                "n_sessions_used":  len(ctx),
            })

    random.seed(seed)
    sampled = random.sample(examples, min(n, len(examples)))
    cats = {}
    for ex in sampled:
        cats[ex["category_label"]] = cats.get(ex["category_label"], 0) + 1
    print(f"LoCoMo: {len(examples)} valid QA pairs → sampled {len(sampled)}, breakdown: {cats}")
    return sampled


def prompt_locomo(ex: dict) -> str:
    ctx = "\n\n".join(ex["context_sessions"])
    return (
        f"Below is a portion of a long conversation between two people.\n\n"
        f"{ctx}\n\n"
        f"Question: {ex['question']}\n\n"
        "Answer the question using only the conversation above. "
        "Be concise - one short phrase or sentence."
    )


# exp 1: history strategies

def run_history_strategies(examples: list, model: str) -> dict:
    print(f"\n{'='*65}\nEXP 1: History Strategy Comparison  [{model}]\n{'='*65}")
    results = {}
    for name, prompt_fn in SHARC_STRATEGIES.items():
        print(f"\n  Strategy: {name}")
        rows = []
        for i, ex in enumerate(examples):
            out = call_model(prompt_fn(ex), model)
            rows.append({
                "strategy": name, "utterance_id": ex["utterance_id"],
                "question": ex["question"],
                "turn_depth": turn_depth_bucket(ex.get("history", [])),
                "history_len": len(ex.get("history", [])),
                "gold": ex["answer"], "model_output": out,
            })
            if i % 20 == 0:
                print(f"    [{i+1}/{len(examples)}] gold={ex['answer'][:25]} | model={out[:25]}")
        m = compute_metrics(rows)
        results[name] = {"metrics": m, "rows": rows}
        print(f"    EM={m['em_accuracy']}  FUQ={m['fuq_rate']}  depth={m['depth_em']}")
    return results


# exp 2: needle placement

def _inject_at_position(history: list, position: str) -> list:
    needle = {"follow_up_question": "Is this your primary residence?",
              "follow_up_answer": "Yes"}
    h = list(history)
    if position == "first":  return [needle] + h
    if position == "last":   return h + [needle]
    mid = max(1, len(h) // 2)
    return h[:mid] + [needle] + h[mid:]

def run_needle_placement(examples: list, model: str) -> dict:
    print(f"\n{'='*65}\nEXP 2: Needle Placement Test  [{model}]\n{'='*65}")
    deep = [ex for ex in examples if len(ex.get("history", [])) >= 2][:50]
    print(f"  Using {len(deep)} examples with history >= 2 turns")
    results = {}
    for pos in ["first", "middle", "last"]:
        print(f"\n  Position: {pos}")
        rows = []
        for i, ex in enumerate(deep):
            injected = _inject_at_position(ex.get("history", []), pos)
            out = call_model(prompt_full_history(ex, history_override=injected), model)
            rows.append({
                "needle_position": pos, "utterance_id": ex["utterance_id"],
                "question": ex["question"],
                "turn_depth": turn_depth_bucket(ex.get("history", [])),
                "gold": ex["answer"], "model_output": out,
            })
            if i % 10 == 0:
                print(f"    [{i+1}/{len(deep)}] gold={ex['answer'][:25]} | model={out[:25]}")
        m = compute_metrics(rows)
        results[pos] = {"metrics": m, "rows": rows}
        print(f"    EM={m['em_accuracy']}  FUQ={m['fuq_rate']}")
    return results


# exp 3: pollution test

def _inject_noise(history: list, n_noise: int) -> list:
    h = list(history)
    for _ in range(n_noise):
        q, a = random.choice(NOISE_TURNS)
        h.insert(random.randint(0, len(h)), {"follow_up_question": q, "follow_up_answer": a})
    return h

def run_pollution_test(examples: list, model: str) -> dict:
    print(f"\n{'='*65}\nEXP 3: Context Pollution Test  [{model}]\n{'='*65}")
    conditions = {"clean": 0, "noise_1turn": 1, "noise_3turn": 3, "noise_5turn": 5}
    results = {}
    for label, n_noise in conditions.items():
        print(f"\n  Condition: {label}")
        rows = []
        for i, ex in enumerate(examples):
            history = ex.get("history", [])
            if n_noise > 0:
                history = _inject_noise(history, n_noise)
            out = call_model(prompt_full_history(ex, history_override=history), model)
            rows.append({
                "condition": label, "utterance_id": ex["utterance_id"],
                "question": ex["question"],
                "turn_depth": turn_depth_bucket(ex.get("history", [])),
                "gold": ex["answer"], "model_output": out,
            })
            if i % 20 == 0:
                print(f"    [{i+1}/{len(examples)}] gold={ex['answer'][:25]} | model={out[:25]}")
        m = compute_metrics(rows)
        results[label] = {"metrics": m, "rows": rows}
        print(f"    EM={m['em_accuracy']}  FUQ={m['fuq_rate']}")
    return results


# exp 4: locomo

def run_locomo_eval(locomo_examples: list, model: str) -> dict:
    print(f"\n{'='*65}\nEXP 4: LoCoMo Long-Context QA  [{model}]")
    print(f"  Categories: single-hop + multi-hop\n{'='*65}")
    rows = []
    for i, ex in enumerate(locomo_examples):
        out = call_model(prompt_locomo(ex), model)
        sm  = soft_match(ex["gold_answer"], out)
        rows.append({
            "category": ex["category_label"],
            "question": ex["question"],
            "gold": ex["gold_answer"],
            "model_output": out,
            "soft_match": sm,
            "n_sessions": ex["n_sessions_used"],
        })
        if i % 10 == 0:
            print(f"  [{i+1}/{len(locomo_examples)}] [{ex['category_label']}] "
                  f"gold={ex['gold_answer'][:25]} | model={out[:30]} | sm={sm}")

    sm_rate = round(sum(1 for r in rows if r["soft_match"]) / len(rows), 3) if rows else None
    by_cat  = {}
    for cat in ["single-hop", "multi-hop"]:
        cr = [r for r in rows if r["category"] == cat]
        if cr:
            by_cat[cat] = {
                "n": len(cr),
                "soft_match": round(sum(1 for r in cr if r["soft_match"]) / len(cr), 3),
            }
    print(f"\n  Soft-match overall: {sm_rate}")
    for cat, s in by_cat.items():
        print(f"  {cat}: {s['soft_match']} (n={s['n']})")
    return {"metrics": {"soft_match_overall": sm_rate, "by_category": by_cat,
                        "n_total": len(rows)}, "rows": rows}


# prints the final results table to the console

def print_summary(all_results: dict, model: str):
    col, nw = 20, 9
    header = (f"{'Condition':<{col}}{'EM (all)':>{nw}}{'FUQ':>{nw}}"
              f"{'EM t0':>{nw}}{'EM t1-2':>{nw}}{'EM t3+':>{nw}}")
    sep = "═" * len(header)
    def nf(v): return f"{v:.3f}" if v is not None else "  -  "

    for section, data in all_results.items():
        if section == "locomo":
            m = data["metrics"]
            print(f"\n{sep}\n  LOCOMO  [{model}]\n{sep}")
            print(f"  Soft-match overall: {m['soft_match_overall']}")
            for cat, s in m["by_category"].items():
                print(f"  {cat}: {s['soft_match']} (n={s['n']})")
            print(sep)
            continue
        print(f"\n{sep}\n  {section.upper()}  [{model}]\n{sep}")
        print(header)
        print("─" * len(header))
        for label, entry in data.items():
            m  = entry["metrics"]
            de = m.get("depth_em", {})
            print(f"{label:<{col}}{nf(m.get('em_accuracy')):>{nw}}"
                  f"{nf(m.get('fuq_rate')):>{nw}}"
                  f"{nf(de.get('turn_0')):>{nw}}{nf(de.get('turn_1_2')):>{nw}}"
                  f"{nf(de.get('turn_3plus')):>{nw}}")
        print(sep)


def build_charts(collected: dict):
    """
    Build a comprehensive results chart from all model runs.
    collected: {model_name -> all_results_dict}
    Saves to  eval_results_chart.jpg
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np
    except ImportError:
        print("\\nmatplotlib not installed - skipping chart. Run: pip install matplotlib")
        return

    MODELS  = list(collected.keys())
    N       = len(MODELS)

    # colour palette (cycles if >7 models)
    BASE_COLORS = ["#6E3FBE","#1A7A3A","#A0600A","#2C6E9A","#C0392B","#8E44AD","#16A085"]
    COLORS  = {m: BASE_COLORS[i % len(BASE_COLORS)] for i, m in enumerate(MODELS)}
    MARKERS = ["o","s","^","D","v","P","X"]
    MMAP    = {m: MARKERS[i % len(MARKERS)] for i, m in enumerate(MODELS)}

    def _em(model, section, key):
        """Safe EM accessor."""
        try:
            return collected[model][section][key]["metrics"].get("em_accuracy")
        except (KeyError, TypeError):
            return None

    def _poll(model, key):
        try:
            return collected[model]["pollution_test"][key]["metrics"].get("em_accuracy")
        except (KeyError, TypeError):
            return None

    def _needle(model, pos):
        try:
            return collected[model]["needle_placement"][pos]["metrics"].get("em_accuracy")
        except (KeyError, TypeError):
            return None

    def _locomo(model):
        try:
            return collected[model]["locomo"]["metrics"].get("soft_match_overall")
        except (KeyError, TypeError):
            return None

    # figure layout
    has_locomo = any(_locomo(m) is not None for m in MODELS)
    n_rows = 3 if has_locomo else 2
    fig = plt.figure(figsize=(20, 7 * n_rows), facecolor="#111111")
    fig.suptitle(
        f"Multi-Turn Evaluation - Cross-Model Summary  (n={N_EXAMPLES})",
        fontsize=17, fontweight="bold", color="white", y=0.995
    )

    def style_ax(ax):
        ax.set_facecolor("#1C1C1E")
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#3A3A3C")
        ax.yaxis.grid(True, color="#3A3A3C", linewidth=0.6)
        ax.set_axisbelow(True)

    strategies = ["full_history", "window_2", "summary_history", "no_history"]
    strat_labels = ["full", "window_2", "summary", "no_hist"]
    strat_alpha  = [0.95, 0.75, 0.55, 0.35]

    # row 1: history strategies bar chart + pollution line
    ax1 = fig.add_subplot(n_rows, 2, 1)
    style_ax(ax1)
    x   = np.arange(N)
    w   = 0.8 / len(strategies)
    for si, (strat, alpha) in enumerate(zip(strategies, strat_alpha)):
        vals = [_em(m, "history_strategies", strat) or 0 for m in MODELS]
        bars = ax1.bar(x + (si - len(strategies)/2 + 0.5) * w, vals, w,
                       color=[COLORS[m] for m in MODELS], alpha=alpha,
                       edgecolor="white", linewidth=0.3)
        # label only the full_history bars
        if si == 0:
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax1.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                             f"{v:.2f}", ha="center", va="bottom",
                             fontsize=7.5, color="white", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace("/","\\n") for m in MODELS], color="white", fontsize=8)
    ax1.set_ylim(0.3, 1.0)
    ax1.set_ylabel("EM Accuracy", color="white")
    ax1.set_title("History Strategy Comparison  (opacity: full › window › summary › no)",
                  color="white", fontsize=11, pad=6)
    legend_patches = [mpatches.Patch(color="white", alpha=a, label=l)
                      for l, a in zip(strat_labels, strat_alpha)]
    ax1.legend(handles=legend_patches, fontsize=8, facecolor="#2C2C2E",
               labelcolor="white", edgecolor="#6E3FBE", loc="lower right")

    # pollution line chart
    ax2 = fig.add_subplot(n_rows, 2, 2)
    style_ax(ax2)
    noise_x = [0, 1, 3, 5]
    noise_keys = ["clean", "noise_1turn", "noise_3turn", "noise_5turn"]
    for m in MODELS:
        vals = [_poll(m, k) for k in noise_keys]
        if any(v is not None for v in vals):
            ax2.plot(noise_x, [v or 0 for v in vals],
                     color=COLORS[m], marker=MMAP[m], linewidth=2, markersize=7, label=m)
            drop = (vals[0] or 0) - (vals[-1] or 0)
            ax2.annotate(f"{drop:+.2f}", xy=(5, vals[-1] or 0),
                         xytext=(5.15, vals[-1] or 0),
                         fontsize=7.5, color=COLORS[m], va="center")
    ax2.set_xlim(-0.3, 6.2)
    ax2.set_ylim(0.3, 1.0)
    ax2.set_xticks(noise_x)
    ax2.set_xticklabels(["clean","+1","+3","+5"], color="white")
    ax2.set_ylabel("EM Accuracy", color="white")
    ax2.set_title("Context Pollution Test  (drop annotation at +5 noise)",
                  color="white", fontsize=11, pad=6)
    ax2.legend(fontsize=8, facecolor="#2C2C2E", labelcolor="white",
               edgecolor="#3A3A3C", loc="lower left")

    # row 2: needle placement + heatmap
    ax3 = fig.add_subplot(n_rows, 2, 3)
    style_ax(ax3)
    positions = ["first", "middle", "last"]
    for m in MODELS:
        vals = [_needle(m, p) for p in positions]
        if any(v is not None for v in vals):
            ax3.plot([0,1,2], [v or 0 for v in vals],
                     color=COLORS[m], marker=MMAP[m], linewidth=2, markersize=8, label=m)
    ax3.set_xticks([0,1,2])
    ax3.set_xticklabels(positions, color="white", fontsize=10)
    ax3.set_ylim(0.3, 1.0)
    ax3.set_ylabel("EM Accuracy", color="white")
    ax3.set_title("Needle Placement Test  (key fact at first / middle / last)",
                  color="white", fontsize=11, pad=6)
    ax3.legend(fontsize=8, facecolor="#2C2C2E", labelcolor="white",
               edgecolor="#3A3A3C", loc="lower right")

    # heatmap
    ax4 = fig.add_subplot(n_rows, 2, 4)
    ax4.set_facecolor("#1C1C1E")
    metrics_cols = ["full_history","window_2","no_history",
                    "poll_clean","poll_+5","needle_mid"]
    heatmap_data = np.array([
        [
            _em(m,"history_strategies","full_history") or 0,
            _em(m,"history_strategies","window_2")     or 0,
            _em(m,"history_strategies","no_history")   or 0,
            _poll(m,"clean")                           or 0,
            _poll(m,"noise_5turn")                     or 0,
            _needle(m,"middle")                        or 0,
        ]
        for m in MODELS
    ])
    vmin = max(0.3, float(heatmap_data[heatmap_data > 0].min()) - 0.05) if heatmap_data.any() else 0.3
    im = ax4.imshow(heatmap_data, cmap="RdYlGn", aspect="auto",
                    vmin=vmin, vmax=min(1.0, float(heatmap_data.max()) + 0.02))
    cb = plt.colorbar(im, ax=ax4, shrink=0.85)
    cb.ax.yaxis.label.set_color("white")
    cb.ax.tick_params(colors="white")
    ax4.set_xticks(range(len(metrics_cols)))
    ax4.set_xticklabels(metrics_cols, color="white", fontsize=9)
    ax4.set_yticks(range(N))
    ax4.set_yticklabels(MODELS, color="white", fontsize=9)
    ax4.tick_params(colors="white")
    ax4.set_title("EM Heatmap: Model × Metric  (green=better)",
                  color="white", fontsize=11, pad=6)
    for i in range(N):
        for j in range(len(metrics_cols)):
            v = heatmap_data[i, j]
            ax4.text(j, i, f"{v:.2f}", ha="center", va="center",
                     fontsize=8.5, color="black" if v > 0.6 else "white", fontweight="bold")

    # row 3 (optional): locomo bar chart
    if has_locomo:
        ax5 = fig.add_subplot(n_rows, 2, (5, 6))
        style_ax(ax5)
        loco_overall = [_locomo(m) or 0 for m in MODELS]
        loco_single  = []
        loco_multi   = []
        for m in MODELS:
            try:
                bc = collected[m]["locomo"]["metrics"]["by_category"]
                loco_single.append(bc.get("single-hop",{}).get("soft_match",0))
                loco_multi.append( bc.get("multi-hop", {}).get("soft_match",0))
            except (KeyError, TypeError):
                loco_single.append(0)
                loco_multi.append(0)

        xL = np.arange(N)
        wL = 0.25
        b1 = ax5.bar(xL - wL, loco_overall, wL, color=[COLORS[m] for m in MODELS],
                     alpha=0.95, edgecolor="white", linewidth=0.4, label="overall")
        b2 = ax5.bar(xL,      loco_single,  wL, color=[COLORS[m] for m in MODELS],
                     alpha=0.65, edgecolor="white", linewidth=0.4, label="single-hop")
        b3 = ax5.bar(xL + wL, loco_multi,   wL, color=[COLORS[m] for m in MODELS],
                     alpha=0.35, edgecolor="white", linewidth=0.4, label="multi-hop")
        for bar, v in zip(b1, loco_overall):
            if v > 0:
                ax5.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                         f"{v:.2f}", ha="center", va="bottom",
                         fontsize=8, color="white", fontweight="bold")
        ax5.set_xticks(xL)
        ax5.set_xticklabels([m.replace("/","\\n") for m in MODELS], color="white", fontsize=9)
        ax5.set_ylim(0, 1.05)
        ax5.set_ylabel("Soft-Match Rate", color="white")
        ax5.set_title(
            "LoCoMo Long-Context QA  (soft-match: overall / single-hop / multi-hop)",
            color="white", fontsize=11, pad=6)
        lp = [mpatches.Patch(color="white", alpha=a, label=l)
              for l, a in [("overall",0.95),("single-hop",0.65),("multi-hop",0.35)]]
        ax5.legend(handles=lp, fontsize=9, facecolor="#2C2C2E",
                   labelcolor="white", edgecolor="#6E3FBE", loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.993])
    fname = "eval_results_chart.jpg"
    plt.savefig(fname, dpi=150, bbox_inches="tight",
                facecolor="#111111", format="jpeg")
    plt.close()
    print(f"\\nChart saved → {fname}")


def main():
    # load ShARC
    with open(SHARC_PATH, "r", encoding="utf-8") as f:
        sharc_data = json.load(f)
    random.seed(RANDOM_SEED)
    sharc_examples = random.sample(sharc_data, min(N_EXAMPLES, len(sharc_data)))
    print(f"ShARC: {len(sharc_data)} total → sampled {len(sharc_examples)}")

    # load LoCoMo
    locomo_examples = []
    if RUN_LOCOMO:
        if Path(LOCOMO_PATH).exists():
            locomo_examples = load_locomo_examples(
                LOCOMO_PATH, LOCOMO_CATEGORIES, N_LOCOMO, RANDOM_SEED
            )
        else:
            print(f"LoCoMo file '{LOCOMO_PATH}' not found - skipping.")

    # run each model
    collected = {}   # model -> all_results, needed later for build_charts()
    for model in MODELS_TO_RUN:
        print(f"\n\n{'#'*70}\n# MODEL: {model}\n{'#'*70}")
        all_results = {}
        if RUN_HISTORY_STRATEGIES:
            all_results["history_strategies"] = run_history_strategies(sharc_examples, model)
        if RUN_NEEDLE_PLACEMENT:
            all_results["needle_placement"]   = run_needle_placement(sharc_examples, model)
        if RUN_POLLUTION_TEST:
            all_results["pollution_test"]     = run_pollution_test(sharc_examples, model)
        if RUN_LOCOMO and locomo_examples:
            all_results["locomo"]             = run_locomo_eval(locomo_examples, model)

        print_summary(all_results, model)
        collected[model] = all_results

        safe = model.replace("/", "_")
        def _serialise_section(sec, data):
            # locomo is a flat {metrics, rows} dict - save directly
            if sec == "locomo":
                return {"metrics": data["metrics"]}
            # all other sections are {strategy_name: {metrics, rows}}
            return {lbl: {"metrics": e["metrics"]} for lbl, e in data.items()}

        out  = {"config": {"model": model, "n_sharc": N_EXAMPLES,
                           "n_locomo": N_LOCOMO, "seed": RANDOM_SEED},
                "results": {sec: _serialise_section(sec, data)
                            for sec, data in all_results.items()}}
        fname = f"eval_{safe}.json"
        with open(fname, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\nSaved → {fname}")

    print("\n\nAll models done.")

    # generate cross-model chart (needs matplotlib + numpy)
    if collected:
        build_charts(collected)
    else:
        print("No results collected - skipping chart generation.")


if __name__ == "__main__":
    main()

# Setup notes:
# 1. pip install openai matplotlib numpy
# 2. Get an OpenRouter API key from https://openrouter.ai/keys and set it as
#    an environment variable before running the script:
#       Windows (PowerShell): $env:OPENROUTER_API_KEY = "sk-..."
#       macOS / Linux:        export OPENROUTER_API_KEY="sk-..."
# 3. Place locomo10.json in the same folder as this script (optional, needed for EXP 4)
# 4. Edit MODELS_TO_RUN above to pick which models to evaluate
# 5. Run: python run_sharc_eval.py
#
# Once all models finish, build_charts() runs automatically and saves the
# combined visualization to eval_results_chart.jpg

# Important remark: part of the code was generated by AI so there could be some logical mistakes that differ from methodology: https://docs.google.com/document/d/1ks9ETEHWhWoFOT6DAQiliQ2bJs_9zWk2DM9c4oKLaWw/edit?tab=t.0