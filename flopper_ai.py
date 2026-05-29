import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken
import os

batch_size = 6
block_size = 16
max_iters = 3000
eval_interval = 500
learning_rate = 0.001
device = "mps" if torch.backends.mps.is_available() else "cpu"
n_embd = 256
n_head = 4
n_layer = 6
dropout = 0.1
model_path = 'flopper_ai.pt'

print(f"Nutze Gerät: {device.upper()}")

with open('data.txt', 'r', encoding='utf-8') as f:
    text = f.read()

enc = tiktoken.get_encoding("gpt2")
data = torch.tensor(enc.encode(text), dtype=torch.long)
vocab_size = enc.n_vocab

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    data_set = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_set) - block_size, (batch_size,))
    x = torch.stack([data_set[i:i+block_size] for i in ix])
    y = torch.stack([data_set[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(10)
        for k in range(10):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffn = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class FlopperAI(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx) 
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) 
        x = tok_emb + pos_emb 
        x = self.blocks(x) 
        x = self.ln_f(x) 
        logits = self.lm_head(x) 

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = FlopperAI()
m = model.to(device)

model_loaded = False
if os.path.exists(model_path):
    print(f"Lade existierendes Modell von {model_path}...")
    m.load_state_dict(torch.load(model_path, map_location=device))
    model_loaded = True
else:
    print("Kein existierendes Modell gefunden, starte mit neuen Gewichten.")

print(f"Modell hat {sum(p.numel() for p in m.parameters())/1e6:.2f} Millionen Parameter.")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

if not model_loaded:
    print("\nStarte Training... Bitte warten...")
    for iter in range(max_iters):
        if iter % eval_interval == 0:
            losses = estimate_loss()
            print(f"Schritt {iter}: Train Loss {losses['train']:.4f}, Val Loss {losses['val']:.4f}")

        xb, yb = get_batch('train')

        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print("Training beendet!\n" + "="*40)
    torch.save(model.state_dict(), model_path)
    print(f"Modell gespeichert unter {model_path}")
else:
    print("\nModell geladen. Überspringe Training...")

print("FLOPPERAI BEREIT FÜR DEN CHAT!")
print("Tippe etwas ein (z.B. 'Hallo, wie geht es dir?') oder 'exit' zum Beenden.\n")

model.eval()

while True:
    user_input = input("Du: ")
    if user_input.lower() == 'exit':
        break
        
    if user_input.strip() == "":
        continue

    prompt = f"User: {user_input}\nBot:"

    context_tokens = enc.encode(prompt)
    context = torch.tensor([context_tokens], dtype=torch.long, device=device)
    
    generated_tokens = model.generate(context, max_new_tokens=64)[0].tolist()
    
    ki_antwort_tokens = generated_tokens[len(context_tokens):]
    ki_antwort = enc.decode(ki_antwort_tokens)

    if "User:" in ki_antwort:
        ki_antwort = ki_antwort.split("User:")[0]
    if "###" in ki_antwort:
        ki_antwort = ki_antwort.split("###")[0]
    if "\n" in ki_antwort:
        ki_antwort = ki_antwort.split("\n")[0]
    
    print(f"FlopperAI: {ki_antwort}")
    print("-" * 30)