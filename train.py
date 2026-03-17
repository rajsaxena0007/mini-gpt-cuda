import torch
import torch.nn.functional as F
import tiktoken
from model import MiniGPT

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training on: {device}")

enc = tiktoken.get_encoding("gpt2")

with open("mydata.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokens = torch.tensor(enc.encode(text), dtype=torch.long)
print(f"Dataset: {len(tokens):,} tokens")

model  = MiniGPT().to(device)
optim  = torch.optim.AdamW(model.parameters(), lr=3e-4)
scaler = torch.cuda.amp.GradScaler()
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

SEQ_LEN, BATCH, STEPS = 256, 16, 50000
```

Then run training again:
```
python train.py

for step in range(STEPS):
    idx = torch.randint(len(tokens) - SEQ_LEN - 1, (BATCH,))
    x   = torch.stack([tokens[i:i+SEQ_LEN]     for i in idx]).to(device)
    y   = torch.stack([tokens[i+1:i+SEQ_LEN+1] for i in idx]).to(device)

    with torch.cuda.amp.autocast():
        loss = F.cross_entropy(model(x).view(-1, 50257), y.view(-1))

    scaler.scale(loss).backward()
    scaler.step(optim)
    scaler.update()
    optim.zero_grad()

    if step % 100 == 0:
        print(f"Step {step:4d} | Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "mygpt.pt")
print("Model saved to mygpt.pt")