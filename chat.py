import torch
import tiktoken
from model import MiniGPT

device = "cuda"
enc    = tiktoken.get_encoding("gpt2")
model  = MiniGPT().to(device)
model.load_state_dict(torch.load("mygpt.pt"))
model.eval()
print("Model loaded! Type a prompt below:")

while True:
    prompt = input("\nYou: ")
    tokens = torch.tensor(enc.encode(prompt)).unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(150):
            logits    = model(tokens[:, -256:])
            next_tok  = torch.multinomial(
                torch.softmax(logits[:, -1, :] / 0.8, dim=-1), 1)
            tokens    = torch.cat([tokens, next_tok], dim=1)
    print("\nAI:", enc.decode(tokens[0].tolist())[len(prompt):])
