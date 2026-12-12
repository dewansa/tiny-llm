# %% [markdown]
# # One batch, from words to weight updates
# Run the cells in order. The small vocabulary keeps every number visible.
# The same GPT class powers the training runs. All examples here use a CPU.
# %%
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from model import Config, GPT, loss_for

torch.set_num_threads(2)
torch.manual_seed(11)
torch.set_printoptions(precision=3, sci_mode=False)
torch.set_grad_enabled(True)


def inspect(name, z):
    print(f"{name:24} {str(tuple(z.shape)):18} {z.dtype}")
    assert torch.isfinite(z).all(), f"{name} has a bad value"


def heat(title, matrix, rows, columns, attention=False):
    """Horizontal axis is the source feature or word. Vertical axis is the reader."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    values = matrix.detach().numpy()
    limit = abs(values).max()
    image = ax.imshow(values, aspect="auto", cmap="Blues" if attention else "RdBu_r",
                      vmin=0 if attention else -limit, vmax=1 if attention else limit)
    ax.set(yticks=range(len(rows)), yticklabels=rows,
           xticks=range(len(columns)), xticklabels=columns, title=title)
    if attention:
        for r, row in enumerate(values):
            for c, number in enumerate(row):
                ax.text(c, r, f"{number:.2f}" if c <= r else "×", ha="center", va="center",
                        color="white" if number > .55 else "black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    plt.show()


# %% [markdown]
# ## 1. What counts as a token?
# Try changing the initial space or adding a made-up word. This is our learned BPE.
# The Ġ symbol marks a leading space. One byte can be only part of a Unicode character.
# %%
tokenizer = Tokenizer.from_file("runs/tokenizer.json")
sentence = "Lily found a shiny seashell."
encoded = tokenizer.encode(sentence)
print(list(zip(encoded.tokens, encoded.ids)))
assert tokenizer.decode(encoded.ids) == sentence

# %% [markdown]
# ## 2. Two stories give eight questions
# Switch to whole words for a trace we can read by eye. Read each row left to right.
# The label at position 0 is already visible at position 1. How do we prevent cheating?
# %%
vocab = ["Lily", "Tom", "saw", "a", "red", "blue", "ball", "kite"]
stories = ["Lily saw a red ball", "Tom saw a blue kite"]
ids = torch.tensor([[vocab.index(word) for word in s.split()] for s in stories])
x, y = ids[:, :-1], ids[:, 1:]
B, T = x.shape
print("Input", x, "Target", y, sep="\n")
words = [vocab[i] for i in x[0]]
inspect("Token IDs [B,T]", x)
assert torch.equal(x[:, 1:], y[:, :-1])

# %% [markdown]
# ## 3. Look up a vector, then add the seat number
# Each token gets C features. The position table is shared by both rows.
# The two occurrences of “saw” begin with identical vectors at position 1.
# %%
C, H = 8, 2
cfg = Config(vocab=len(vocab), context=T, layers=1, width=C, heads=H)
net = GPT(cfg)
block = net.blocks[0]
token = net.token(x)
seat = net.position(torch.arange(T))
z = token + seat
inspect("Token vectors", token)
inspect("Position vectors", seat)
inspect("Sum [B,T,C]", z)
heat("Story 1 before attention", z[0], words, range(C))
assert torch.equal(z[0, 1], z[1, 1])

# %% [markdown]
# ## 4. Split the work between heads
# A query asks what would help here. A key describes what a position offers.
# A value contains the information it can send. Each head gets four features.
# %%
a = block.attention
normalized = block.norm1(z)
q, k, v = a.qkv(normalized).chunk(3, dim=-1)
inspect("Queries before split", q)
D = C // H
q, k, v = [t.reshape(B, T, H, D).transpose(1, 2) for t in (q, k, v)]
inspect("Queries [B,H,T,D]", q)
scores = q @ k.transpose(-2, -1) / D**0.5
inspect("Scores [B,H,T,T]", scores)

# %% [markdown]
# ## 5. Block future words before turning scores into percentages
# Each row is one question. A column is a possible source. The diagonal is allowed.
# At initialization, allowed positions often have nearly equal weights.
# %%
future = torch.ones(T, T, dtype=torch.bool).triu(diagonal=1)
masked = scores.masked_fill(future, -torch.inf)
weights = masked.softmax(dim=-1)
heat("Head 1 • who can read whom?", weights[0, 0], words, words, attention=True)
assert torch.all(weights[:, :, future] == 0)
torch.testing.assert_close(weights.sum(-1), torch.ones(B, H, T))

# %% [markdown]
# ## 6. Combine information, then write an update
# Multiply each source vector by its weight and add. Reassemble heads.
# Check our manual version against the optimized training implementation.
# %%
mix = weights @ v
joined = mix.transpose(1, 2).reshape(B, T, C)
message = a.out(joined)
torch.testing.assert_close(message, a(normalized))
after_attention = z + message
inspect("One message per seat", message)
print("Difference between the two contextual vectors for saw",
      (after_attention[0, 1] - after_attention[1, 1]).norm().item())

# %% [markdown]
# ## 7. A private calculation at every position
# The same small neural network runs at every seat. It expands the features,
# bends the response through GELU, then compresses them back to the original width.
# %%
wide = block.mlp[0](block.norm2(after_attention))
inspect("Expanded [B,T,4C]", wide)
update = block.mlp[2](F.gelu(wide))
hidden = after_attention + update
logits = net.norm(hidden) @ net.token.weight.T
inspect("Scores [B,T,vocab]", logits)
torch.testing.assert_close(logits, net(x))
heat("Story 1 • scores for the next word", logits[0], words, vocab)

# %% [markdown]
# ## 8. Grade the prediction using the probability of the true word
# A confident mistake costs more. The model gets one mark per seat.
# %%
prob = logits.softmax(-1)
correct = prob.gather(-1, y.unsqueeze(-1)).squeeze(-1)
loss = -correct.log().mean()
print("Chance of each answer", correct.detach(), "Average loss", loss.item())
torch.testing.assert_close(loss, loss_for(logits, y))

# %% [markdown]
# ## 9. Send feedback backward
# A gradient describes how loss would change if we nudged one number.
# Backward fills gradients. Only the optimizer step edits the parameters.
# %%
optimizer = torch.optim.AdamW(net.parameters(), lr=.02, weight_decay=0)
before = net.token.weight.detach().clone()
optimizer.zero_grad(set_to_none=True)
loss.backward()
assert torch.equal(net.token.weight, before)
heat("Embedding gradients", net.token.weight.grad, vocab, range(C))
optimizer.step()
print("Largest edit", (net.token.weight.detach() - before).abs().max().item())
print("Loss after one step", loss_for(net(x), y).item())

# %% [markdown]
# ## 10. Can it memorize two examples?
# This is a debugging test. We show the same rows repeatedly. It says nothing
# about success on new stories. The teal line is the chance of “red” after “Lily saw a”.
# %%
curve, chances = [], []
for step in range(120):
    optimizer.zero_grad(set_to_none=True)
    scores = net(x)
    error = loss_for(scores, y)
    curve.append(error.item())
    chances.append(scores[0, 2].softmax(-1)[vocab.index("red")].item())
    error.backward()
    optimizer.step()

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].plot(curve)
axes[0].set(title="Mean loss", xlabel="Updates", ylabel="Nats per token")
axes[1].plot(chances, color="teal")
axes[1].set(title="Probability of red", xlabel="Updates", ylim=(0, 1))
fig.tight_layout()
plt.show()
print("First and last loss", curve[0], curve[-1])
assert curve[-1] < curve[0] * .15

# %% [markdown]
# ## 11. Test the mask with a counterfactual
# Change only the last input. All earlier predictions must stay identical.
# Then inspect a learned attention pattern. Attention alone cannot explain the output.
# %%
changed = x.clone()
changed[0, -1] = vocab.index("blue")
torch.testing.assert_close(net(x)[:, :-1], net(changed)[:, :-1])
z2 = net.token(x) + net.position(torch.arange(T))
query, key, value = map(a.split_heads, a.qkv(block.norm1(z2)).chunk(3, -1))
score2 = query @ key.transpose(-2, -1) / D**0.5
w2 = score2.masked_fill(future, -torch.inf).softmax(-1)
heat("Head 1 after practice", w2[0, 0], words, words, attention=True)
print("No future leakage in this test.")
