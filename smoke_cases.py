"""Deterministic synthetic inputs for the pinned Qwen4 chat template (thinking off)."""
import argparse
import json


def prompt(text):
    return ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\n" + text + "<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>")


def document(i):
    records = []
    for j in range(18):
        k = 18*i+j
        records.append(dict(code=f"JP-{1701+k}", city=["神戸","仙台","東京","名古屋","大阪"][k%5],
                            units=27+k, price=1720+83*k, due=f"2026-{1+k%12:02}-{1+k%28:02}"))
    target = records[1+3*i]
    text = f"以下の受注台帳から注文番号 {target['code']} の情報を抽出してください。"
    start = "説明やコードブロックは不要です。\n"
    text += "注文番号(code)、配送先の都市(city)、個数(units)、単価(price)、納期(due)をJSONオブジェクト1つで返してください。個数と単価は整数、他は文字列。" + start
    text += "\n".join("{code} 配送先 {city} 数量 {units}個 単価 {price}円 納期 {due}".format(**r) for r in records)
    return dict(prompt=prompt(text), expected=target,
                lookup=dict(start=start, stop="<|im_end|>\n<|im_start|>assistant"))


def qsa_boundary():
    """Cross the 2048-token QSA boundary during prefill on the pinned tokenizer."""
    rows = []
    for i in range(3):
        doc = document(i)
        bounds = doc["lookup"]
        rows.append(doc["prompt"].split(bounds["start"], 1)[1].split(bounds["stop"], 1)[0])
    return prompt("\n".join(rows) + "\n注文番号 JP-1742 の内容を日本語で説明してください。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qsa-boundary", action="store_true", help="long single input for --qsa-all")
    if parser.parse_args().qsa_boundary:
        cases = dict(single=qsa_boundary())
    else:
        cases = dict(single=prompt("CPUで大規模言語モデルを動かす際にメモリ帯域が重要になる理由を、具体例とともに日本語で800文字程度で説明してください。"),
                     docs=[document(i) for i in range(6)])
    print(json.dumps(cases, ensure_ascii=False))
