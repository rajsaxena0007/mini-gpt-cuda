import torch
import torch.nn as nn

class MiniGPT(nn.Module):
    def __init__(self, vocab_size=50257, embed_dim=256,
                 num_heads=8, num_layers=6, max_seq_len=256):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb   = nn.Embedding(max_seq_len, embed_dim)
        self.blocks    = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=0.1, batch_first=True
            ), num_layers=num_layers
        )
        self.ln   = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        B, T = x.shape
        pos  = torch.arange(T, device=x.device)
        x    = self.token_emb(x) + self.pos_emb(pos)
        x    = self.blocks(x)
        return self.head(self.ln(x))