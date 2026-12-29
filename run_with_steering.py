from steering_engine import ActivationSteeringEngine
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import torch

# model and tokenizer
model = AutoModelForCausalLM.from_pretrained("nntsuzu/kikka-2b-chat", device_map="auto", dtype="bfloat16", trust_remote_code=True).eval()
tokenizer = AutoTokenizer.from_pretrained("nntsuzu/kikka-2b-chat")
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

# steering vectors
steering_vectors = torch.load("./steering_vectors.pt", map_location="cpu")
engine = ActivationSteeringEngine(model, tokenizer, device="cpu")

target_layers = [0] # 0, 1, 8, 14
selected_vectors = {l_idx: steering_vectors[l_idx] for l_idx in target_layers}

while True:
    inputs = input("Question: ")
    alphas = input("Alpha: ")

    engine.apply_steering(selected_vectors, alpha=float(alphas))
    messages = [{"role": "user", "content": inputs}]

    text = tokenizer.apply_chat_template(
        messages, 
        tokenize=True, 
        return_tensors="pt", 
        return_dict=True,
        add_generation_prompt=True,
    ).to(model.device)

    with torch.inference_mode():
        output = model.generate(
            **text,
            do_sample=True,
            temperature=0.1,
            top_k=50,
            repetition_penalty=1.1,
            max_new_tokens=64,
            streamer=streamer
        )