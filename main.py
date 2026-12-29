import json, os, torch
from typing import Dict
from transformers import AutoModelForCausalLM, AutoTokenizer
from steering_engine import ActivationSteeringEngine
from steering_dataset import SteeringDataset
# from ..models.kikka_multimodal_mini_unfied.modeling_kikka_unified import KikkaUnifiedForConditionalGeneration

# 1. Load model
model = AutoModelForCausalLM.from_pretrained("nntsuzu/kikka-2b-chat", device_map="auto", dtype="bfloat16", trust_remote_code=True).eval()
tokenizer = AutoTokenizer.from_pretrained("nntsuzu/kikka-2b-chat")


# 2. Load data
with open("./data/irony_chattemplete.json", 'r', encoding="utf-8") as file:
    irony_data = json.load(file)
    # random.shuffle(irony_data) 

with open("./data/normal_chattemplete.json", 'r', encoding="utf-8") as file:
    refusal_data = json.load(file)
    # random.shuffle(refusal_data) 

irony_questions, irony_answers = [], []
for message in irony_data:
    for m in message:
        if m["role"] == "user":
            irony_questions.append(m["content"])
        if m["role"] == "assistant":
            irony_answers.append(m["content"])

normal_questions, normal_answers = [], []
for message in refusal_data:
    for m in message:
        if m["role"] == "user":
            normal_questions.append(m["content"])
        if m["role"] == "assistant":
            normal_answers.append(m["content"])

# 3. Create dataset
formatted_dataset = SteeringDataset(
    examples=list(zip(irony_questions, normal_questions)),
    tokenizer=tokenizer,
    suffixes=list(zip(irony_answers, normal_answers)),
    use_chat_template=True,
)
pos_texts, neg_texts = [], []
for text in formatted_dataset.formatted_dataset:
    pos_texts.append(text.positive)
    neg_texts.append(text.negative)
    
print("pos: ", pos_texts[0])
print("pos len: ", len(pos_texts))
print("=========================")
print("neg: ", neg_texts[0])
print("neg len: ", len(neg_texts))


def main() -> None:
    """対照ペアからステアリングベクトルを抽出し保存するメイン関数。"""
    engine = ActivationSteeringEngine(model, tokenizer, device="cpu")

    print(f"Extracting steering vectors from {len(pos_texts)} pairs...")
    vectors, explained_ratios = engine.extract_steering_vectors(positive_texts=pos_texts, negative_texts=neg_texts,)

    output_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vectors_path = os.path.join(output_dir, "steering_vectors.pt")
    analysis_path = os.path.join(output_dir, "layer_analysis.json")

    # PyTorchテンソル辞書を保存
    torch.save(vectors, vectors_path)
    print(f"Saved steering vectors to: {vectors_path}")

    # レイヤーごとの分散説明率・統計情報をJSON形式で保存
    layer_stats: Dict[str, Dict[str, float]] = {}
    for layer_idx, ratio in explained_ratios.items():
        vec = vectors[layer_idx]
        norm_val = float(torch.norm(vec, p=2).item())
        layer_stats[f"layer_{layer_idx:02d}"] = {
            "layer_index": float(layer_idx),
            "explained_variance_ratio": round(ratio, 4),
            "vector_norm": round(norm_val, 4),
            "hidden_dim": float(vec.shape[0]),
        }

    # 各レイヤーの分析結果を表示
    print("\n--- Layer-by-Layer Explained Variance Ratio ---")
    for layer_name, stats in layer_stats.items():
        bar = "█" * int(stats["explained_variance_ratio"] * 40)
        print(f"{layer_name}: {stats['explained_variance_ratio']:.4f} {bar}")

    with open(analysis_path, "w", encoding="utf-8") as f:
        json.dump(layer_stats, f, indent=2, ensure_ascii=False)
    print(f"\nSaved layer analysis to: {analysis_path}")


if __name__ == "__main__":
    main()
