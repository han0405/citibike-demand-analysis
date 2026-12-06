"""Stage E: LLM layer. Gemini (remote) and Qwen2.5-1.5B Q4_K_M GGUF (local llama-server) each write
an executive summary and answer 3 analytical questions from the same fact sheet. Every number in
each answer is checked against the fact sheet. Writes outputs/llm_outputs.json.
Needs GEMINI_API_KEY and QWEN_GGUF; LLAMA_SERVER may point at the llama.cpp server binary.
"""
import json, os, re, subprocess, time
import requests
from common import OUT, HERE

r = json.loads((OUT / "results.json").read_text())
g = json.loads((OUT / "gpu_timing.json").read_text())
q1, q2 = r["q1"], r["q2"]
pct = lambda w, k: round(q1[w]["effects"][k]["pct"])
ci = lambda w, k: f'{round(q1[w]["effects"][k]["ci_low"])} to {round(q1[w]["effects"][k]["ci_high"])}'
mape = lambda w, m, k="test_mape_may_oct": round(q1[w]["models"][m][k], 1)
FACTS = {
    "data": f"{r['totals']['trips']:,} Citi Bike trips, 2025-10-01 to 2026-09-30, joined with NOAA Central Park daily weather",
    "rain_effect_vs_dry_day_member_pct": {k: pct("member", k) for k in ["0.1-5 mm", "5-15 mm", ">15 mm"]},
    "rain_effect_vs_dry_day_casual_pct": {k: pct("casual", k) for k in ["0.1-5 mm", "5-15 mm", ">15 mm"]},
    "rain_effect_95ci_member_pct": {k: ci("member", k) for k in ["0.1-5 mm", "5-15 mm", ">15 mm"]},
    "rain_effect_95ci_casual_pct": {k: ci("casual", k) for k in ["0.1-5 mm", "5-15 mm", ">15 mm"]},
    "snow_on_ground_effect_pct": {"member": pct("member", "snow_ground"), "casual": pct("casual", "snow_ground")},
    "heldout_mape_may_oct_pct": {w: {"calendar_only": mape(w, "calendar_only"), "with_weather": mape(w, "calendar_weather")}
                                 for w in ["member", "casual"]},
    "heldout_mape_nov_apr_pct": {w: {"calendar_only": mape(w, "calendar_only", "test_mape_nov_apr"),
                                     "with_weather": mape(w, "calendar_weather", "test_mape_nov_apr")} for w in ["member", "casual"]},
    "rain_days_in_bins": r["rain_bin_days"],
    "station_am_net_outflow_month_to_month_spearman_median": round(q2["spearman_median"], 2),
    "top50_deficit_stations_repeating_next_month_median": int(q2["top50_overlap_median"]),
    "top5_deficit_stations_net_bikes_lost_per_weekday_7_to_10am": q2["top10"][:5],
    "stations_losing_over_10_bikes_per_weekday_morning": q2["stations_with_deficit_gt_10"],
}
QUESTIONS = [
    "Which rider group is more sensitive to heavy rain (>15 mm), and by how much?",
    "Does adding weather improve the held-out forecast, and where does the model still fail?",
    "Which stations should a rebalancing crew target first on weekday mornings, and how stable is that list?",
]
SYSTEM = ("You are a data analyst writing for Citi Bike operations managers. Use only the numbers in the "
          "fact sheet. Do not invent numbers. If the fact sheet cannot answer something, say so.")
PROMPT = ("Fact sheet (JSON):\n" + json.dumps(FACTS, indent=1) +
          "\n\nTask 1: write a 4-sentence executive summary.\nTask 2: answer each question in at most 2 sentences.\n" +
          "\n".join(f"Q{i+1}. {q}" for i, q in enumerate(QUESTIONS)))


def numbers_in(text):
    return {float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", text)}


def allowed_numbers():
    nums = numbers_in(json.dumps(FACTS) + " ".join(QUESTIONS))
    return nums | {abs(x) for x in nums} | {1.0, 2.0, 3.0, 4.0, 2025.0, 2026.0}   # Q1-Q3 labels, task wording, years


def check(text):
    ok = allowed_numbers()
    bad = sorted(x for x in numbers_in(text) if not any(abs(x - y) < 0.051 for y in ok))
    return dict(numbers=len(numbers_in(text)), unsupported=bad)


def chat(url, model, headers=None, tries=4):
    body = {"model": model, "temperature": 0.2, "max_tokens": 700,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT}]}
    for k in range(tries):
        t0 = time.perf_counter()
        resp = requests.post(url, json=body, headers=headers, timeout=300).json()
        if isinstance(resp, dict) and "choices" in resp:
            return resp["choices"][0]["message"]["content"], time.perf_counter() - t0
        time.sleep(5 * (k + 1))                                       # 503 "high demand": back off
    raise RuntimeError(resp)


out = {"facts": FACTS, "questions": QUESTIONS, "prompt": PROMPT}
text, dt = chat("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "gemini-3.5-flash-lite",
                {"Authorization": f"Bearer {os.environ['GEMINI_API_KEY']}"})
out["gemini-3.5-flash-lite"] = dict(text=text, seconds=dt, **check(text))

server = os.environ.get("LLAMA_SERVER", "llama-server")
gguf = os.environ["QWEN_GGUF"]          # path to qwen2.5-1.5b-instruct-q4_k_m.gguf
proc = subprocess.Popen([server, "--model", str(gguf), "--alias", "qwen", "--n-gpu-layers", "99",
                         "--port", "8001", "--ctx-size", "4096"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            if requests.get("http://127.0.0.1:8001/health").json().get("status") == "ok":
                break
        except Exception:
            pass
        time.sleep(1)
    text, dt = chat("http://127.0.0.1:8001/v1/chat/completions", "qwen")
    out["qwen2.5-1.5b-q4_k_m (local)"] = dict(text=text, seconds=dt, **check(text))
finally:
    proc.terminate()

(OUT / "llm_outputs.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for k in ["gemini-3.5-flash-lite", "qwen2.5-1.5b-q4_k_m (local)"]:
    print(f"===== {k}: {out[k]['seconds']:.1f}s | {out[k]['numbers']} numbers | not in fact sheet: {out[k]['unsupported']}")
    print(out[k]["text"])
