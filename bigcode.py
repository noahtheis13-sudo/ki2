import argparse
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

CORPUS = '''def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mul(a, b):
    return a * b

def div(a, b):
    if b == 0:
        raise ValueError("division by zero")
    return a / b

def square(x):
    return x * x

def cube(x):
    return x * x * x

def is_even(n):
    return n % 2 == 0

def is_odd(n):
    return n % 2 == 1

def maximum(a, b):
    if a > b:
        return a
    return b

def minimum(a, b):
    if a < b:
        return a
    return b

def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x

def factorial(n):
    result = 1
    for i in range(1, n + 1):
        result = result * i
    return result

def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

def sum_list(xs):
    total = 0
    for x in xs:
        total = total + x
    return total

def mean(xs):
    if len(xs) == 0:
        return 0.0
    return sum_list(xs) / len(xs)

def reverse_list(xs):
    out = []
    for i in range(len(xs) - 1, -1, -1):
        out.append(xs[i])
    return out

def contains(xs, v):
    for x in xs:
        if x == v:
            return True
    return False

def count_vowels(s):
    count = 0
    for ch in s.lower():
        if ch in "aeiou":
            count = count + 1
    return count

def relu(x):
    if x > 0:
        return x
    return 0

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def dot(a, b):
    total = 0.0
    for i in range(len(a)):
        total = total + a[i] * b[i]
    return total

def matmul(A, B):
    cols = list(zip(*B))
    return [[dot(row, c) for c in cols] for row in A]

def transpose(A):
    return [list(col) for col in zip(*A)]

def bubble_sort(xs):
    arr = list(xs)
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr

def binary_search(xs, v):
    lo, hi = 0, len(xs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] == v:
            return mid
        if xs[mid] < v:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

def merge_sort(xs):
    if len(xs) <= 1:
        return xs
    mid = len(xs) // 2
    left = merge_sort(xs[:mid])
    right = merge_sort(xs[mid:])
    out = []
    i, j = 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i = i + 1
        else:
            out.append(right[j])
            j = j + 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out

def quicksort(xs):
    if len(xs) <= 1:
        return xs
    pivot = xs[0]
    less = [x for x in xs[1:] if x <= pivot]
    more = [x for x in xs[1:] if x > pivot]
    return quicksort(less) + [pivot] + quicksort(more)

def gcd(a, b):
    while b != 0:
        a, b = b, a % b
    return a

def lcm(a, b):
    return a * b // gcd(a, b)

def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i = i + 1
    return True

def primes_upto(n):
    out = []
    for x in range(2, n + 1):
        if is_prime(x):
            out.append(x)
    return out

def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def write_file(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def load_json(path):
    import json
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path, obj):
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
'''


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, block_size, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout
        mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, d_model, n_heads, block_size, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, block_size, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, block_size, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


def build_data(text):
    vocab = sorted(set(text))
    stoi = {c: i for i, c in enumerate(vocab)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    return data, vocab, stoi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gen", type=int, default=300)
    p.add_argument("--prompt", type=str, default="def ")
    p.add_argument("--ckpt", type=str, default="bigcode.pt")
    args = p.parse_args()

    torch.manual_seed(1337)
    random.seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, vocab, stoi = build_data(CORPUS)
    itos = {i: c for c, i in stoi.items()}
    model = MiniGPT(len(vocab), args.d_model, args.layers, args.heads, args.block).to(device)
    n_params = sum(p_.numel() for p_ in model.parameters())
    print(f"MiniGPT auf {device}: {n_params:,} Parameter, Vokabular={len(vocab)}, Korpus={len(data):,} Zeichen")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    t0 = time.time()
    for step in range(args.steps):
        ix = torch.randint(0, len(data) - args.block - 1, (args.batch,))
        x = torch.stack([data[i:i + args.block] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + 1 + args.block] for i in ix]).to(device)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, args.steps // 10) == 0 or step == args.steps - 1:
            print(f"Step {step + 1:>5}/{args.steps}  Loss: {loss.item():.4f}  ({time.time() - t0:.0f}s)")

    torch.save({"model": model.state_dict(), "vocab": vocab, "args": vars(args)}, args.ckpt)
    print(f"Checkpoint gespeichert: {args.ckpt}")

    model.eval()
    ctx = torch.tensor([[stoi.get(c, 0) for c in args.prompt]], dtype=torch.long, device=device)
    out = model.generate(ctx, max_new_tokens=args.gen, temperature=0.8, top_k=20)
    print(f"--- Generierter Code (Prompt: {args.prompt!r}) ---")
    print("".join(itos[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
