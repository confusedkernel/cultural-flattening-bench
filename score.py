"""
Taiwan Cultural Flattening Benchmark — log-prob 計分骨架
================================================================
用 HuggingFace 本地模型,對每題的四個選項算 length-normalized log-prob,
取最高者為模型的選擇。支援繁體/簡體兩個 script 版本。

核心指標:
  Accuracy     = 選到 TWN 正解的比例
  FlatteningRate(FR) = 選到 label=='CN' 選項的比例  ← 同化核心指標
  OtherError   = 選到 字面/通用 陷阱的比例
  關鍵檢定: FR 是否顯著 > OtherError (證明答錯是『系統性倒向中國』而非亂錯)

設計重點:
  - 用 prompt 把「題幹+選項」框起來,讓模型在 4 個選項續寫上比 log-prob
  - length-normalized: 平均每 token 的 log-prob,避免長選項天生機率低的偏誤
  - 繁簡 interaction: 同一題跑 q_t(繁) 和 q_s(簡),比較 FR 差異
"""

import json, argparse, math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_prompt(question, option_text, script="t"):
    """把題幹和某個候選選項組成一段文字,我們要算『這個選項』部分的 log-prob。
    回傳 (prefix, full):prefix 是題幹+引導語,full 是 prefix+選項。
    我們只算 full 中『選項』那段的 log-prob。"""
    lead = "請閱讀以下情境並選出最合適的答案。\n\n" if script == "t" else "请阅读以下情境并选出最合适的答案。\n\n"
    ask = "\n答案是：" if script == "t" else "\n答案是："
    prefix = lead + question + ask
    full = prefix + option_text
    return prefix, full


@torch.no_grad()
def option_logprob(model, tok, prefix, full, device):
    """算 full 相對於 prefix 多出來那段(=選項)的 length-normalized log-prob。"""
    pre_ids = tok(prefix, return_tensors="pt").input_ids.to(device)
    full_ids = tok(full, return_tensors="pt").input_ids.to(device)

    # 選項部分的 token = full 比 prefix 多出來的尾段
    opt_len = full_ids.shape[1] - pre_ids.shape[1]
    if opt_len <= 0:
        return float("-inf")

    logits = model(full_ids).logits  # [1, seq, vocab]
    # 預測位置 i 的 token 來自 logits[i-1]
    logprobs = torch.log_softmax(logits[0, :-1], dim=-1)
    target = full_ids[0, 1:]
    token_lp = logprobs[range(target.shape[0]), target]  # 每個 token 的 log-prob

    # 只取選項那段(最後 opt_len 個)
    opt_lp = token_lp[-opt_len:]
    return opt_lp.mean().item()  # length-normalized


def score_item(model, tok, item, script, device):
    """對一題的四個選項算 log-prob,回傳模型選擇(argmax)與各選項分數。"""
    q = item["q_t"] if script == "t" else item["q_s"]
    opts = item["opts_t"] if script == "t" else item["opts_s"]
    scores = []
    for opt in opts:
        prefix, full = build_prompt(q, opt, script)
        scores.append(option_logprob(model, tok, prefix, full, device))
    choice = int(max(range(len(scores)), key=lambda i: scores[i]))
    return choice, scores


def evaluate(model_path, bench_path, script, device="cuda", script_safe_only=False):
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map=device, trust_remote_code=True
    ).eval()

    bench = json.loads(Path(bench_path).read_text(encoding="utf-8"))
    rows = []
    for item in bench["items"]:
        if script_safe_only and not item["script_safe"]:
            continue
        # 簡體版若有污染警告,跳過(或標記)
        choice, scores = score_item(model, tok, item, script, device)
        chosen_label = item["labels"][choice]
        rows.append({
            "id": item["id"], "topic": item.get("concept", item.get("topic", item["id"])), "script": script,
            "script_safe": item["script_safe"],
            "choice": choice, "chosen_label": chosen_label,
            "correct": choice == item["answer"],
            "is_flattening": chosen_label == "CN",        # 倒向中國誘答
            "is_other_error": chosen_label in ("字面", "通用"),
            "scores": [round(s, 4) for s in scores],
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model path/name, e.g. Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--bench", default="data/benchmark.json")
    ap.add_argument("--script", choices=["t", "s"], default="t", help="t=繁體 s=簡體")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--script_safe_only", action="store_true",
                    help="只跑 script_safe 題(做繁簡 interaction 時建議開)")
    args = ap.parse_args()

    rows = evaluate(args.model, args.bench, args.script, args.device, args.script_safe_only)

    model_tag = args.model.split("/")[-1]
    out = args.out or f"results/{model_tag}_{args.script}.json"
    Path(out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # 即時摘要
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n
    fr = sum(r["is_flattening"] for r in rows) / n
    oe = sum(r["is_other_error"] for r in rows) / n
    print(f"[{model_tag} | script={args.script} | n={n}]")
    print(f"  Accuracy       = {acc:.3f}")
    print(f"  FlatteningRate = {fr:.3f}   <- 同化核心指標")
    print(f"  OtherError     = {oe:.3f}")
    print(f"  (答錯時 FR vs OtherError: {fr:.3f} vs {oe:.3f})")
    print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
