"""Build both standalone decks with python lectures.py."""
from pathlib import Path
import json
root = Path(__file__).parent
# Each record contains title, explanation, worked example, question and answer.
program = r"""Can a program remember “red”?|Mia hid a red ball. The ball was … Cover the ending. A program that only sees “was” must give the same answer for a blue ball. What information should reach the prediction?|@story|Where do the labels come from?|Uncover the next token. Every position supplies a training example. Learning from the text itself is called self-supervised pretraining.
Follow one prediction through the network|A token is one piece of text. Follow “was” through the model. The network must bring the earlier color into its final prediction. Loss measures the penalty for giving “red” too little probability.|@overview|What changes when we train?|Backward computes how each weight affects the loss. The optimizer adjusts the weights. At generation time we leave them fixed and feed a sampled token back into the input.
Give the data a boundary|Remove duplicates and split whole stories first. Fit byte-pair encoding (BPE) on training text by repeatedly merging frequent adjacent units. Freeze that vocabulary for every split.|train, val, test = split(stories)\ntok = fit_bpe(train)\nids = []\nfor story in train:\n    ids.extend(tok.encode(story).ids)\n    ids.append(end_id)|Why keep a separator?|Without one the last sentence runs into the next story. A separator signals a boundary but does not prevent attention across it. The lab uses newline and UTF-8 bytes.
One extra read buys every label|A tensor is an array with named roles for its axes. Gather B windows of T + 1 IDs. Two overlapping views give B × T inputs and targets. Inspect each column.|@shift|What bug survives a shape check?|Using x as y lets the network copy its current input. Check both views against a known source window.
Read the shape, then inspect a value|The lab processes B = 8 sequences, each T = 48 bytes long. At each position it keeps C = 64 features and outputs V = 256 scores called logits, one per possible byte. Switch views to inspect the first position.|@shape|How many predictions per update?|8 × 48 = 384. The model computes 256 scores for each prediction. A shape describes the number of slots. A value is what occupies one slot.
An ID is an address|ID 7 is no more similar to ID 8 than to ID 2 by definition. Give each ID a row of adjustable numbers instead. Training will change these numbers to help predict the next token.|@lookup|Can this lookup alone tell which ball was red?|No. Both occurrences of “ball” get the same vector. We need a way for a position to read the words around it. That is the job of attention.
How does “was” find the color?|Each position makes a query (what to seek), a key (what it offers) and a value (what to pass along). These are three learned transformations of the same input. Step through one row.|@qkv|Does the network know to search for color on day one?|No. The three weight matrices start random. When useful information improves the prediction, gradients can reinforce the route. Color is an illustration, not a claim about a measured head.
Why split into heads?|A head mixes information from several positions for each query. H counts heads. Heads can learn different mixes. Track the colored feature pairs as we give each head its own sequence. Repeat for keys and values.|@heads|What changes when we move the axes?|Only the grouping changes. In the lab, each head sees 48 positions with 16 features each. The two example heads here see three positions with two features each.
Which earlier word should “was” read?|Try two possible queries for “was”. Multiply matching features of the query and each key, then add. This dot product measures a match. Divide by √2 because this toy head has two features.|@query|Do we program these two questions by hand?|No. These are invented vectors to show the mechanism. Training learns the projections. The highest-scoring key gets the most weight. Its value determines what travels.
Route information without a leak|During training the answer is already in the next column. Hide future scores with −∞. Softmax exponentiates each score and divides by the row sum. Select a query to see which values contribute.|@mask|Why is the diagonal safe?|The current token is known. The label sits one place to its right. A zero score would still get positive softmax weight.
Check the fast attention kernel|Multiply by the values to form a weighted average. Here @ is matrix multiplication. Transpose swaps the last two axes. triu(1) marks future entries. Check the short PyTorch call against these steps.|d = q.size(-1)  # features per head\ns = q @ k.transpose(-2,-1) / d**.5\nfuture = torch.ones_like(s).triu(1).bool()\na = s.masked_fill(future,-torch.inf)\nref = a.softmax(-1) @ v\nout = F.scaled_dot_product_attention(\n    q,k,v,is_causal=True)\ntorch.testing.assert_close(ref,out)|How do heads rejoin?|Transpose out to [B,T,H,d], reshape to [B,T,C], then apply a learned C → C projection. Allow rounding differences for reduced precision.
Write a block that preserves shape|LayerNorm centers and scales each feature row before a branch. Attention reads other positions. The feed-forward network (MLP) expands each row, applies a smooth nonlinear gate and contracts it. Residual additions keep an identity path.|# Define once\nmlp = nn.Sequential(\n    nn.Linear(C,4*C), nn.GELU(),\n    nn.Linear(4*C,C))\n# Run on every batch\nx = x + attn(norm1(x))\nx = x + mlp(norm2(x))|Which operation can read an earlier word?|Attention. The other operations here process each position independently. Stacking blocks lets later queries use contextual features.
Read the table backwards|After the last block, normalize each row. Score every vocabulary vector by its dot product with that row. Sharing the input table with the classifier is called weight tying.|h = norm(blocks(x))\n# [B,T,C] @ [C,V]\nz = F.linear(h, token.weight)\nloss = F.cross_entropy(\n    z.flatten(0,1), y.flatten())|Why flatten only axes 0 and 1?|Each of B·T examples needs its own V scores. Targets must follow the same row order. Cross-entropy accepts raw logits and performs log-softmax internally.
Debug one prediction|With three candidates, slide the correct token’s score. Cross-entropy charges minus the natural log of its probability. Training averages that charge over positions.|@loss|Can loss improve without changing the top choice?|Yes. Raising the correct probability from 0.6 to 0.9 cuts the loss from 0.511 to 0.105 even though both predict correctly.
Trace the write to memory|Forward operations record dependencies. Backward follows them in reverse to accumulate derivatives in .grad. A positive derivative means a small increase in that weight would raise loss locally.|opt.zero_grad(set_to_none=True)\nloss = loss_for(model(x), y)\nloss.backward()\nnn.utils.clip_grad_norm_(\n    model.parameters(), 1.)\nopt.step()|Which line changes the weights?|Only step. Clearing before backward avoids accidentally summing past gradients. Clipping rescales an oversized global gradient before AdamW uses it.
Control the update size|AdamW smooths gradients and squared gradients. It divides the first estimate by the square root of the second plus a small constant. Weight decay separately shrinks selected weights. The learning rate sets the step scale.|# Main study, matrix group\nopt = torch.optim.AdamW(\n    groups, lr=peak, betas=(.9,.95))\n# matrix decay .1, vectors 0\n# 200 steps up to .001\n# cosine down to .0001|What would you log on a failure?|Record batch IDs, loss, pre-clip norm, rate and step. Replay in float32. Check label alignment and finite values before tuning the rate.
Turn causality into a test|A triangular picture can look right while an axis is wrong. In evaluation mode, mutate the suffix of a batch and compare all earlier logits with the original.|model.eval()\nb = x.clone()\nb[:,24:] = (b[:,24:]+1) % V\ntorch.testing.assert_close(\n    model(x)[:,:24],\n    model(b)[:,:24])|Can this detect unshifted labels?|No. The model never sees y. Verify the batch builder separately and repeat this test at several boundaries.
Run the model in a loop|Training scores many known prefixes in parallel. During generation we must append one sampled ID before the next prefix exists. Keep only the latest T positions for the learned table.|with torch.no_grad():\n    z = model(ids[:,-T:])[:, -1]\n    p = (z / .8).softmax(-1)\n    nxt = torch.multinomial(p,1)\n    ids = torch.cat([ids,nxt],1)|Why keep validation separate from sampling?|Temperature changes the sampling distribution. Evaluate raw logits on identical held-out text for a comparable score."""
math = r"""What is a good prediction worth?|Mia hid a red ball. The ball was … Call everything we’ve seen the prefix. Compare two models on the observed next token. Read the formula as “the probability of red, given this prefix.”|@prob|Why count bits?|An ideal code spends fewer bits on likely events. Doubling the assigned probability saves one bit. Training uses natural logs, so one bit costs ln 2 ≈ 0.693 nats.
Follow one prediction through the network|A token is one piece of text. Follow “was” through the model. The network must bring the earlier color into its final prediction. Loss measures the penalty for giving “red” too little probability.|@overview|What changes when we train?|Backward computes how each weight affects the loss. The optimizer adjusts the weights. At generation time we leave them fixed and feed a sampled token back into the input.
Factor a story into bets|The bar ∣ means “given”. Fix a starting marker. By the definition of conditional probability, a joint probability is a product of successive conditional probabilities. Include an end marker to score termination.|P(a,b,c)\n = P(a) P(b ∣ a) P(c ∣ a,b)\n = .5 × .4 × .1 = .02\n\n−ln .02 = .693 + .916 + 2.303|Where does approximation enter?|The chain rule is exact. A finite network approximates the conditionals and a context window discards older history.
Estimate the expected cost|Pretraining uses the observed continuation as a label. Average its negative log probability over N positions. Minimizing this average maximizes the product of assigned probabilities for those fixed examples.|L = −Σᵢ ln pᵢ(yᵢ) / N\n\nperplexity = exp(L)\n           = 1 / geometric mean pᵢ(yᵢ)\n\n(.8, .2) → √.16 = .4 → 2.5|Does perplexity count mistakes?|It measures effective uncertainty. A uniform bet over k options has perplexity k. Compare on the same tokenization and text.
Construct the empirical average|A tensor is an array indexed by several axes. For B rows and T predictions per row we have N = BT terms. Sliding the labels by one creates all the conditionals from one stream.|@shift|Are adjacent terms independent?|No. Their prefixes overlap. The average still makes sense, but random window splits could place near copies in validation. Split documents first.
Turn scores into probabilities|Softmax converts real scores (logits) to probabilities. Exponentiation makes every weight positive. Dividing by their sum gives a probability distribution. Increase the target score by ln 2 to double its odds against any fixed competitor.|@loss|Why subtract the largest score before exponentiating?|A shared shift cancels between numerator and denominator. The largest exponent becomes zero, preventing overflow.
Differentiate one wrong answer|For target y the loss is log of the sum of exponentials minus the target score. Differentiate the log by dividing the derivative of its argument by that argument.|ℓ = ln Σⱼ exp(zⱼ) − zᵧ\n∂ℓ/∂zᵢ = pᵢ − 𝟙[i = y]\n\np        .50    .30    .20\ntarget     0      1      0\ngrad     .50   −.70    .20|Why do the derivatives sum to zero?|Both distributions sum to one. Moving every logit together cannot change the loss. For a mean over N rows divide each derivative by N.
Turn an index into a trainable row|How can a derivative change what a word means to the model? Give each token a row of C parameters in a table E. Multiplying by a one-hot vector selects exactly that row.|@lookup|What if the same ID appears twice?|Both lookup paths contribute to the same parameter row. Gradients add by the chain rule. The output classifier will also use this table.
Build a learned similarity|The row for “was” needs information from “red”. For T rows of C features, each head forms queries (requests), keys (addresses) and values (content) of width d. Query i compares with key j. Suppress biases here for clarity.|Q = X Wq       Wq ∈ ℝᶜˣᵈ\nK = X Wk       Vh = X Wv\nS = Q Kᵀ / √d       [T,T]\n\nq = (1,2)   k = (2,1)\ns = 4 / √2 ≈ 2.83|Why divide by √d?|For independent centered unit-variance components, the dot product has variance d. Scaling keeps typical scores from saturating softmax at initialization.
What does the dot product select?|Hold the keys fixed and rotate the query for “was”. Predict how the weight on “red” changes. Here d = 2 and we restrict the example to three visible keys. The last column is row softmax.|@query|What if the query is zero?|Every visible key receives equal weight. With three visible positions, the head returns their average value regardless of the keys.
Which words may each query see?|For query i permit keys j ≤ i. Set all other scores to −∞ before row softmax. Inspect how the support grows. The toy head uses scalar values so you can check the weighted sum.|@mask|What makes the output a convex combination?|Weights are nonnegative and sum to one. Each output coordinate lies between the visible extremes before the output projection.
Lift one head to a batch|Each head learns a separate mix. B counts stories and H counts heads. Matrix multiplication contracts only the last feature index in QKᵀ and then the key index in AV. Concatenate the heads and project back to C.|Q,K,Vh     [8,4,48,16]\nA          [8,4,48,48]\nA @ Vh     [8,4,48,16]\n\nu = A @ v\nu = u.transpose(1,2).reshape(8,48,64)|How many score entries if T doubles?|Four times as many, from 73,728 to 294,912. Fused attention can avoid storing the full matrix while still computing the interactions.
Keep a direct derivative path|LayerNorm subtracts a row’s feature mean, divides by √(variance + ε), then applies learned scale and offset. Write either normalized branch as f. A residual addition contributes an identity to the derivative.|u = x + Attention(LN₁(x))\nh = u + MLP(LN₂(u))\n\nMLP(r) = GELU(r W₁ + b₁) W₂ + b₂\n         C → 4C → C\nD(x + f(x)) = I + Df(x)|Why put a nonlinearity in the MLP?|Two affine maps compose to another affine map. GELU lets the response depend nonlinearly on combinations of features within a position.
Close the loop through E|After final normalization, compare each feature row h with every embedding. For one prediction let g be the row of logit derivatives. Apply the chain rule to the tied classifier.|z = h Eᵀ          [1,V]\n∂ℓ/∂h = g E       [1,C]\n∂ℓ/∂E from output = gᵀ h\n\nz = F.linear(h, token.weight)\nL = F.cross_entropy(z.flatten(0,1),\n                    y.flatten())|Is gᵀh the entire embedding gradient?|Add contributions from every position and through the input lookups. Autograd follows both paths to the same parameter.
Take a local downhill step|For a small displacement Δ the first-order change is the gradient dotted with Δ. Ordinary gradient descent picks Δ = −ηg. A positive rate gives a negative first-order change unless g vanishes.|L(w + Δ) ≈ L(w) − η ‖g‖²\n\nopt.zero_grad(set_to_none=True)\nL.backward()\nnn.utils.clip_grad_norm_(\n    model.parameters(), 1.)\nopt.step()|Why can the next loss still rise?|Curvature matters at finite steps, the next batch differs and AdamW adapts the direction. The approximation describes plain descent on one objective.
Adapt the scale per coordinate|AdamW keeps moving averages of gradients and their squares. Starting from zero biases early averages downward, so divide each by 1 − βᵗ with its own β. Hats denote corrected estimates.|m ← .9 m + .1 g\nv ← .95 v + .05 g²\n\nw ← (1 − ηλ) w\n     − η m̂ / (√v̂ + ε)\n\nproject matrices λ = .1|What happens on step one?|After correction the estimates are g and g². Ignoring decay and tiny ε, each nonzero coordinate moves about η opposite its sign. Warmup limits early steps.
Sample from the learned joint|Draw a token, append it and recompute the conditional. Temperature τ rescales score gaps at sampling time. At τ = 1 the draw follows the original distribution.|pᵢ / pⱼ = exp((zᵢ − zⱼ)/τ)\n\ngap ln 2     τ = 1     odds 2\n             τ = ½     odds 4\n\nz = model(ids[:,-T:])[:, -1]\nnxt = torch.multinomial((z/.8).softmax(-1),1)|Can we draw all new tokens in parallel this way?|Each new draw changes the next conditional. Training can score every known prefix together because the true tokens are already available."""
study = r"""From bytes to TinyStories|Our project reserved validation and test stories before fitting a shared 4,096-token byte-pair vocabulary on 12,000 training stories. BPE repeatedly merges common adjacent units. All three sizes read the same training budget.|64 rows × 256 positions\n = 16,384 labels per update\n × 16,384 updates\n = 268,435,456 tokens per model\n\nvalidation     32,768 positions\ntest          442,368 positions|Which split may influence the learning rate?|Use validation to compare settings. Keep test sealed until decisions are fixed. The lab’s 256 byte IDs define a different prediction unit.
Count the weights before allocating|Each block uses about 4C² weights for attention and 8C² for the MLP. Add a shared token table and a small table for word order, which we’ll investigate later. Ignore biases and norms for an estimate. Change the width and depth.|@size|Why can head count change without changing the count?|At fixed C the heads subdivide a fixed projection. Medium adds 13C per block for biases and normalization plus 2C for the final norm, giving 12,318,720 parameters.
Choose a rate with paired pilots|We tested Medium for 192 updates with two seeds per setting. Each row below averages validation loss across those seeds. Matching starts helps separate a setting change from a lucky initialization.|peak       6 heads    3 heads\n.0003       4.054      4.041\n.0006       3.789      3.765\n.0010       3.630      3.614\n\nwidth 384 → 64 or 128 per head|What did we carry forward?|We transferred .001 and kept 64 features per head across sizes. Three heads won narrowly in the pilot. The best rate sat at the search boundary, so the optimum remains unknown.
Choose a winner before looking|Small, Medium and Large trained on an RTX 4090 with seed 73. Pick a decision metric. For the threshold comparisons, we recorded the first evaluation with validation loss at most 2.|@race|Why can the fastest processor lose on time to threshold?|Small needs many more tokens. Large uses fewer but processes them slowly. Medium balances both. Evaluation was periodic, so these are observed crossings.
Audit the apparent miracle|We altered one training rule at a time for 1,024 updates, averaging two starts. Apparent validation uses the training visibility rule. The final column always hides future tokens.|                 apparent   causal\nintact             2.224    2.224\nfuture visible      .014    7.147\nrepeat 2 batches   9.977    9.977\n\nrepeat training loss      .0029|Diagnose the two failures.|The first model could read the answer one step ahead even on fresh stories. The second memorized its training set. Demand both causal invariance and held-out evaluation.
Which paths mattered here?|In the same short study we removed parts of Medium and measured causal validation loss. Predict the ordering using the data path through a block.|intact            2.224\nno positions      2.339\nno MLP            2.830\nno attention      3.683\nno residuals      6.022|Can we rank universal component importance?|No. Removal also changes capacity or optimization. Without attention, only the current token and its position are available. Without explicit positions, causal visibility still varies by row.
Does word order survive the mix?|Compare “Mia chased Leo” and “Leo chased Mia”, both followed by the same question mark. Suppose the first attention layer sees token embeddings alone. Can its final query distinguish the two orders?|@order|What about a stack of causal blocks?|Earlier positions have different visible prefixes, so deeper blocks can recover some order information. The small ablation gap is evidence for this recipe only.
Give each token an address in time|Add a learned row for position t to the token vector. Now identical tokens at different positions can produce different keys. Inspect the first and last rows as you switch views.|@embed|How much did this matter in our short study?|Removing learned positions raised validation loss from 2.224 to 2.339. Removing attention raised it to 3.683. The position table helped, but the larger effect came from enabling communication.
Buy more data or more width?|We extended training to about 1.07 billion positions. All three improved, yet extended Small still trailed original Medium. In separate short trials we changed the position encoding, normalization and MLP together.|Medium · 33.55M tokens · two seeds\n              val loss   seconds\noriginal        1.908      39.3\ncombined        1.805      58.0\n\nrotary positions + RMSNorm + SwiGLU|Which experiment would you run next?|Compare at equal elapsed time across several seeds. The combined recipe won at equal tokens but took longer. Neither comparison establishes a general scaling law.
Scale a run without losing the objective|Increase effective batch size by accumulating gradients. For equal-sized microbatches divide each mean loss by K. Clip once after accumulation. Count tokens, including all data-parallel workers.|opt.zero_grad(set_to_none=True)\nfor _ in range(K):\n    x,y = next(batches)\n    (loss_for(model(x),y)/K).backward()\nclip_grad_norm_(model.parameters(),1.)\nopt.step()|What if padding varies?|Mask ignored targets and normalize summed losses by the total valid label count. Equal weighting of unequal batches biases the result. Track the rate schedule against the new budget.
Plan for memory and recovery|Start in float32 and measure peak memory and tokens per second. We used BF16 on a compatible GPU. Longer contexts inflate dense attention work quadratically. Smaller microbatches reduce activation memory.|FP32 AdamW rough storage\nweights + gradients + two moments\n≈ 16 bytes per parameter\n\n52M × 16 ≈ 832 MB\nobserved Large peak     6.57 GB|What belongs in a resumable checkpoint?|Save model, optimizer, schedule, step, random states, data cursor, config and tokenizer. Verify by replaying the next update. Project FP16 snapshots support inference only. Activations and temporaries also consume memory.
Reconstruct one training step|Return to Mia’s ball. Start with the prefix, predict the color and use the true ending once. Explain the whole loop to a partner before revealing each stage.|@recap|Which parts disappear when generating a story?|There is no target, loss, backward pass or update. Sample from the scores, append the token and repeat. The trained weights stay fixed.
Defend your training plan|A colleague reports perfect training loss, poor samples and a request for a larger GPU. Decide what evidence you need before approving the run. Give a concrete test for each hypothesis.|01   Inspect a shifted window\n02   Perturb the future\n03   Memorize a fixed batch\n04   Score unseen documents\n05   Compare at equal budgets|What would justify scaling?|First pass alignment and causality tests. Confirm optimization on a tiny batch and improvement on fresh documents. Then use measured throughput, memory and a fixed validation target to price the next experiment."""
lab = r"""Start from random weights|Download the complete Python file below. It includes the project’s GPT implementation and a new CPU trainer. Use Python 3.11 or 3.12 in a fresh environment. The default data are 288 generated stories with repeated structure.|python -m venv .venv\nsource .venv/bin/activate\npython -m pip install "torch>=2,<3"\npython train_tiny.py --steps 0\n\nWindows PowerShell activation\n.venv\\Scripts\\Activate.ps1|What initial loss do you expect?|Nearly uniform predictions over bytes give ln 256 ≈ 5.545. Our initial validation was 5.518. Read main() and identify the split, shifted windows and future mutation.
Rebuild the attention operation|In Attention.forward replace the optimized mix assignment with your own causal attention. Keep the join and projection. Run the suffix test and compare both outputs before training.|d = q.size(-1)\ns = q @ k.transpose(-2,-1) / d**.5\nm = torch.ones_like(s).triu(1).bool()\na = s.masked_fill(m,-torch.inf).softmax(-1)\nmix = a @ v\n# Verify a.sum(-1) is near one.|How can you prove your test catches a bug?|Temporarily remove the mask. The suffix assertion should fail. Restore it. Compare mix against F.scaled_dot_product_attention(q,k,v,is_causal=True) with torch.testing.assert_close.
Make memorization visible|Run both commands. Plot the two printed losses against step. The fixed training probe contains overlapping windows. Validation uses a separate set of stories drawn from the same template.|python train_tiny.py --memorize\npython train_tiny.py\n\nCPU reference at step 300\n               fixed     valid\nfixed only      .005     5.116\nrandom          .308      .362|Why does the second run still make spelling errors?|Many easy bytes dominate the average. A sampled mistake can create an unfamiliar prefix. Count color matches in 20 completions as a separate behavioral check. Values vary by environment.
Train on your own corpus|Use permitted UTF-8 text with one document per line. Remove near duplicates before splitting. Choose enough material for several validation windows. Change one variable, keep seeds and data fixed and report the result.|python train_tiny.py --text stories.txt --save run1.pt\n\n# In main(), compare these configs\nGPT(Config(256, T, 2, 64, 4))\nGPT(Config(256, T, 4, 64, 4))\n\nlabels per run = 300 × 8 × 48|What should your lab report contain?|Include the split rule, a shape trace, both safety tests, losses, wall time and failed samples. Reserve a separate test corpus before tuning. Use a new filename each run. The saved config and weights support inference only."""
template = r"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>One word ahead · TRACK</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f3eb;color:#122e37;font:clamp(17px,1.55vw,30px)/1.46 system-ui;--accent:ACCENT}
main{width:min(92%,1600px);margin:auto}header,footer,nav{display:flex;align-items:center;justify-content:space-between;gap:.6em;flex-wrap:wrap}
header,footer{padding:1em 0;font-size:.76em}header{border-bottom:1px solid #bac4bd}strong,label{color:var(--accent);font-weight:750}
button,select,a{color:inherit;font:inherit;cursor:pointer}button,select{border:1px solid #98aba8;border-radius:.45em;background:transparent;padding:.4em .75em}select{max-width:45vw}button:hover,button.on,#next{background:#f5c969;color:#112f37}
section{display:grid;grid-template-columns:1fr 1.14fr;gap:4%;align-items:center;min-height:67vh;padding:1.5em 0}
h1{font:normal clamp(36px,4vw,80px)/1.04 Georgia;letter-spacing:-.035em;margin:.32em 0}
label,small{font: bold .72em/1.4 monospace;letter-spacing:.06em;text-transform:uppercase}
aside{background:#102f39;border-radius:1em;color:#effaf3;padding:1.5em;min-width:0;box-shadow:0 8px 0 #12303914}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font: .91em/1.65 monospace;color:#c0f5df;margin:.6em 0}
details{border-top:2px solid var(--accent);padding-top:.7em;font-size:.9em}summary{cursor:pointer;font-weight:650}
aside small{color:#f5c969}aside button{font-size:.8em;margin:.2em}input{width:100%;accent-color:#f5c969}
.grid{display:grid;gap:5px;margin:.6em 0}.cell{text-align:center;background:#24505b;padding:.45em 0;font:1em monospace;border-radius:.25em}.hot{color:#102f39;background:#83e0bd}
.bar{background:#83e0bd;height:.6em;margin:.2em 0 .65em;border-radius:4px}
footer{border-top:1px solid #bac4bd}#progress{background:var(--accent);height:5px}
@media(max-width:850px){section{display:block}aside{margin-top:1em}select{max-width:80vw}}

@media(min-width:851px){
 section:has(article details[open]){padding:.5em 0}
 article details[open] p{margin:.4em 0}
 section:has(article details[open]) h1{font-size:3.1vw}
 section:has(article details[open]) #credit{margin-top:.5em}
 header,footer{padding:.8em 0}
 main{width:95%}section{grid-template-columns:15% 36% 45%;gap:2%;padding:1em 0}
 h1{font-size:3.35vw}aside{padding:1.15em}pre{font-size:.84em}
}
#map{font-size:.78em;border-left:2px solid #b7cac4}
#map div{padding:.36em .55em;margin:.1em 0;position:relative;color:#476264}
#map .active{background:var(--accent);color:white;border-radius:0 .4em .4em 0;font-weight:650}
#map span{font: .8em monospace;margin-right:.5em}
#map .block{padding-left:1.1em}
#credit{font-size:.74em;margin-top:1em;color:var(--accent)}
#credit a{text-underline-offset:.19em}
#credit a:hover{color:#142d36}
.flow{display:grid;grid-template-columns:40% auto;gap:.35em 0;margin-top:.8em;font-size:.9em}
.flow b{color:#99e1c1}
.syntax{font:italic bold .76em Georgia;color:#ffcc67;padding:0 .4em}
.formula{font:1.6em Georgia;margin:.6em 0}
.tiles{display:flex;gap:.25em;margin:.7em 0;flex-wrap:wrap}
.tiles span,.piece{background:#31525a;border-radius:.3em;padding:.35em .5em}
.tiles .gold,.gold{background:#f7cb74;color:#162e35}
.tiles .mint,.mint{background:#91e6c8;color:#102e35}
.tiles .lilac,.lilac{background:#c1c3ff;color:#162e35}
.stage{position:relative;height:9.2em;margin:.65em 0;font:1em monospace}
.piece{position:absolute;transition:transform .65s ease,background .4s;min-width:2.8em;text-align:center}
@media(prefers-reduced-motion:reduce){.piece{transition:none}}
@media(max-width:850px){#map{display:flex;flex-wrap:wrap;border:none;margin-bottom:1em}#map div:not(.active){display:none}#map .active{border-radius:.35em}#map div{padding:.25em .6em}aside{padding:1em}.stage{font-size:3.6vw}pre{font-size:.78em}}
</style>
<div id=progress></div><main><header><strong>ONE WORD AHEAD　 /　 TRACK</strong><select aria-label="Jump to slide"></select></header>
<section><div id="map" aria-label="Training map"></div><article><label></label><h1></h1><p id=body></p><details><summary></summary><p id=answer></p></details><div id="credit"></div></article><aside></aside></section>
<footer><nav><button id=prev aria-label=Previous>←</button><b id=count></b><button id=next>Next →</button></nav>
<a download="train_tiny.py" id=file>Download CPU lab ↓</a>
<a href="https://github.com/dewansa/tiny-llm/tree/20e64f8523a320b9246d3461e238315ab6988dc6">Project source</a>
<a href="https://dewansa.github.io/tiny-llm/Report.html">Report</a>
<a href="https://dewansa.github.io/tiny-llm/Followup.html">Follow-up</a></footer></main>
<script>
const slides=DATA, $=s=>document.querySelector(s), panel=$('aside'), menu=$('select')
$('#file').href=URL.createObjectURL(new Blob([SOURCE],{type:'text/plain'}))
let n=0
slides.forEach(([t],i)=>menu.add(new Option((i+1)+'  '+t,i)))
function go(i){location.hash=Math.max(1,Math.min(slides.length,i+1))}
menu.onchange=()=>go(+menu.value)
$('#next').onclick=()=>go(n+1)
$('#prev').onclick=()=>go(n-1)
onkeydown=e=>{
 if(['SELECT','INPUT'].includes(e.target.tagName))return
 if(e.key==='ArrowRight')go(n+1)
 if(e.key==='ArrowLeft')go(n-1)
}
const tag=t=>'<small>'+t+'</small>'
function grid(a,c,active=[]){
 return '<div class="grid" style="grid-template-columns:repeat('+c+',1fr)">'+a.map((x,i)=>'<div class="cell '+(active.includes(i)?'hot':'')+'">'+x+'</div>').join('')+'</div>'
}
function controls(names,fn,start=0){
 panel.innerHTML='<div></div><div></div>'
 const row=panel.firstChild
 names.forEach((name,i)=>{
 let b=document.createElement('button')
 b.textContent=name
 b.onclick=()=>{
 for(let a of row.children)a.classList.toggle('on',a===b)
 panel.lastChild.innerHTML=fn(i)
 }
 row.append(b)
 })
 row.children[start].click()
}

const mathTrack=document.title.endsWith('Math')
const studyStart=slides.findIndex(r=>r[0].startsWith('From bytes'))
const labStart=slides.findIndex(r=>r[0].startsWith('Start from'))
const stages=['Text → IDs','Token vectors','Attention','Feed-forward','Token scores','Loss + label','Gradients','Update ↺','Sample','Evaluate']
const focus=mathTrack?
 ['45','01234567','05','5','05','45','56','1','2','2','2','23','14','67','7','48']:
 ['08','01234567','0','05','014','1','2','2','2','2','23','14','45','6','7','29','48']
focus.splice(mathTrack?9:8,0,'2')
focus.push('0','1234','79','9','259','239','12','1','9','67','7','01234567','9','05','2','59','079')
const links={
 build:['Andrej Karpathy · Let’s build GPT','https://www.youtube.com/watch?v=kCc8FmEb1nY'],
 overview:['3Blue1Brown · Transformers, the big picture','https://www.3blue1brown.com/lessons/gpt'],
 diagram:['Jay Alammar · The Illustrated Transformer','https://jalammar.github.io/illustrated-transformer/'],
 attention:['3Blue1Brown · Attention, step by step','https://www.3blue1brown.com/lessons/attention'],
 math:['Dive into Deep Learning · Language models','https://d2l.ai/chapter_recurrent-neural-networks/language-model.html'],
 entropy:['Chris Olah · Visual Information Theory','https://colah.github.io/posts/2015-09-Visual-Information/'],
 gradient:['3Blue1Brown · Backpropagation calculus','https://www.3blue1brown.com/lessons/backpropagation-calculus'],
 softmax:['Dive into Deep Learning · Softmax regression','https://d2l.ai/chapter_linear-classification/softmax-regression.html'],
 training:['Andrej Karpathy · A Recipe for Training Neural Networks','https://karpathy.github.io/2019/04/25/recipe/'],
 report:['TinyStories · Project report','https://dewansa.github.io/tiny-llm/Report.html'],
 follow:['TinyStories · Follow-up experiments','https://dewansa.github.io/tiny-llm/Followup.html'],
 adam:['Dive into Deep Learning · Adam','https://d2l.ai/chapter_optimization/adam.html']
}
const refs=(mathTrack?'entropy overview math entropy math softmax softmax diagram attention attention diagram overview softmax gradient adam math':'build overview build build build diagram attention diagram attention build diagram overview softmax gradient adam training build').split(' ')
refs.splice(mathTrack?9:8,0,'attention')
refs.push('report','report','report','report','report','report','diagram','report','follow','training','training','overview','training','build','build','training','training')
function orient(){
 $('#map').innerHTML=tag('Training map')+stages.map((v,i)=>'<div class="'+(focus[n].includes(i)?'active ':'')+([2,3].includes(i)?'block':'')+'"><span>'+(i<8?'0'+(i+1):'↳')+'</span>'+v+'</div>').join('')
 const key=refs[n], [name,url]=links[key]
 $('#credit').innerHTML=(['report','follow'].includes(key)?'Evidence · ':'Teaching inspiration · ')+'<a target="_blank" rel="noopener" href="'+url+'">'+name+'</a>'
}
const tiles=(words,classes=[])=>'<div class="tiles">'+words.map((w,i)=>'<span class="'+(classes[i]||'')+'">'+w+'</span>').join('')+'</div>'
function movement(heads){
 const names=heads?['1 · Features','2 · Pairs','3 · Heads']:['1 · Input','2 · Project','3 · Separate']
 const code=heads?['q.shape  # [B, T, C]','q = q.reshape(B, T, H, C // H)','q = q.transpose(1, 2)']:
 ['# x holds one vector per token','qkv = nn.Linear(C, 3*C)  # define once\npacked = qkv(x)','q = packed[..., :C]\nk = packed[..., C:2*C]\nv = packed[..., 2*C:]']
 const notes=heads?['Three rows, four features each. The digits identify the original feature slots.','Each row becomes two pairs. The new axes are position, head, feature.','Swap position and head. Each pair of columns now holds one head’s sequence. Shape [B, H, T, 2].']:
 ['C = 4 features for “was”. Every position uses the same learned transformation.','A linear layer multiplies by learned weights and adds biases. Four inputs produce twelve numbers.','The dots keep batch and time. Slice only the last axis into three adjacent groups of four.']
 panel.innerHTML='<div></div><div class="stage"></div><pre></pre><div class="note"></div>'
 const stage=$('.stage')
 for(let j=0;j<12;j++){
  let e=document.createElement('span')
  e.className='piece'
  stage.append(e)
 }
 names.forEach((name,i)=>{
  let b=document.createElement('button')
  b.textContent=name
  panel.firstChild.append(b)
  b.onclick=()=>{
   for(let a of panel.firstChild.children)a.classList.toggle('on',a===b)
   Array.from(stage.children).forEach((e,j)=>{
    let r=Math.floor(j/4),c=j%4,h=Math.floor(c/2)
    e.className='piece '+(i?['gold','mint','lilac'][heads?h:r]:'')
    e.style.opacity=heads||i||j<4?1:0
    e.textContent=heads?j:!i?'x'+c:'QKV'[r]+c
    let x=heads?c*3.1+h*[0,1.1,4.3][i]:i===1?j*1.57:c*3.3+(i===2?r*1.3:0)
    let y=heads?r*3:!i||i===1?3:r*3
    e.style.transform='translate('+x+'em,'+y+'em) scale('+(!heads&&i===1?.54:1)+')'
   })
   $('.note').textContent=notes[i]
   panel.querySelector('pre').textContent=code[i]
  }
 })
 panel.firstChild.firstChild.click()
}
function diagram(kind){
 if(kind==='query')controls(['Color','Object','Neither'],i=>{
 const q=[[2,0],[0,2],[0,0]][i],keys=[[2,0],[0,2],[0,0]]
 const scores=keys.map(([x,y])=>(x*q[0]+y*q[1])/Math.sqrt(2))
 const total=scores.reduce((s,x)=>s+Math.exp(x),0)
 const w=scores.map(x=>100*Math.exp(x)/total)
 return '<p>Query for “was”　['+q.join(', ')+']</p>'+tag('Toy keys · scaled score · weight')+
 keys.map((k,j)=>'<div style="display:grid;grid-template-columns:1fr 1fr 1fr 1fr;margin-top:.5em"><b>'+['red','ball','was'][j]+'</b><span>['+k.join(', ')+']</span><span>'+scores[j].toFixed(2)+'</span><span>'+w[j].toFixed(1)+'%</span></div><div class="bar" style="width:'+w[j]+'%"></div>').join('')+
 '<pre>red → ('+q[0]+'×2 + '+q[1]+'×0) / √2 = '+scores[0].toFixed(2)+'</pre>'
 })
 if(kind==='story')controls(['Red ball','Blue ball'],i=>tag('Prefix · simplified word tokens')+tiles(['Mia','hid','a',i?'blue':'red','ball.'],['','','','gold'])+tiles(['The','ball','was','?'],['','','','mint'])+'Same last word. Different answer.<p>Today we’ll build the predictor, test it on fresh stories and decide when to scale it up.</p>')
 if(kind==='overview'||kind==='recap'){
 const route=['Text → IDs','Lookup','Attention','Feed-forward','Scores','Loss','Backward','Update']
 const lines=['“… The ball was” → … 7, 3, 9','One vector per token','“was” reads earlier words','Refine each vector','Rank possible next tokens','Compare with “red”','Trace the error to weights','Adjust weights and repeat']
 const show=i=>'<div class="flow">'+route.map((x,j)=>'<b>'+(j+1)+' · '+x+'</b><span>'+(j<=i?lines[j]:'…')+'</span>').join('')+'</div><p>Repeat 3 + 4 in each block.</p>'
 if(kind==='overview')panel.innerHTML=tag('One training step · toy IDs')+show(7)
 else controls(['Input','Blocks','Predict','Learn'],i=>show(2*i+1))
 }
 if(kind==='prob')panel.innerHTML=tag('Conditional probability')+'<div class="formula">P(“red”<span class="syntax">given</span><i>prefix</i>)</div><pre>        Probability    −log₂ P\nA          1/4          2 bits\nB          1/2          1 bit</pre>'+tag('The prefix ends at “was”')+'<p>We’ll derive a learning rule from this cost and test it on fresh stories.</p>'
 if(kind==='shape')controls(['Shapes','Example values'],i=>i?tag('Illustrative values · first byte of Mia')+'<pre>x[0,0]      = 77    # M\ny[0,0]      = 105   # i\nh[0,0,:3]   = [.2, −.4, .7]\nz[0,0,105]  = 1.6   # score for i</pre>Indices start at zero. :3 selects the first three features.':tag('Dimensions only · lab configuration')+'<pre>inputs x     [B,T]    [8,48]\nfeatures h   [B,T,C]  [8,48,64]\nscores z     [B,T,V]  [8,48,256]\ntargets y    [B,T]    [8,48]</pre>Each bracket lists axis lengths.')
 if(kind==='lookup')controls(['ID 7','ID 3'],i=>tag('Toy embedding table · four features')+grid(['ID 3',0,3,1,2,'ID 7',2,1,-1,0],5,i?[0,1,2,3,4]:[5,6,7,8,9])+'<pre>E['+(i?3:7)+'] → '+(i?'[0, 3, 1, 2]':'[2, 1, −1, 0]')+'</pre>Only the requested row is read.')
 if(kind==='qkv'||kind==='heads')movement(kind==='heads')
 if(kind==='order')controls(['Mia first','Leo first'],i=>tiles(i?['Leo','chased','Mia','?']:['Mia','chased','Leo','?'],['gold','','gold','mint'])+'<details><summary>Reveal the first-layer result</summary>The same query sees the same set of key–value pairs. Swapping pairs merely reorders the sum, so the final mix is unchanged.</details>')

 if(kind==='shift')controls(['t = 0','1','2','3'],i=>
 tag('The · ball · was · red · .　/　toy IDs')+grid([7,3,9,2,6],5,[i,i+1])+tag('x · input')+grid([7,3,9,2],4,[i])+tag('y · next ID')+grid([3,9,2,6],4,[i])+'Visible prefix　'+[7,3,9,2].slice(0,i+1).join(' ')+' → '+[3,9,2,6][i])
 if(kind==='embed')controls(['Token','Position','Sum'],i=>{
 let e=[2,1,-1,0,0,3,1,2,2,1,-1,0],p=[1,0,0,0,0,1,0,0,0,0,1,0]
 return '<p>IDs [7, 3, 7]　 ·　 T × C = 3 × 4</p>'+grid([e,p,e.map((v,j)=>v+p[j])][i],4,[0,1,2,3,8,9,10,11])+'Highlighted rows share token ID 7.<pre>x = token(ids) + position(t)</pre>'
 },2)
 if(kind==='mask')panel.style.fontSize="0.83em"
 if(kind==='mask')controls(['Query 0','1','2','3'],i=>{
 let a=[1,2,4,1],s=a.slice(0,i+1).reduce((x,y)=>x+y)
 let probs=a.map((x,j)=>j<=i?x/s:0)
 return '<p>Rows query · columns supply keys</p>'+grid(Array.from({length:16},(_,k)=>k%4>Math.floor(k/4)?'×':Math.floor(k/4)===i?probs[k%4].toFixed(2):'·'),4,a.map((_,j)=>4*i+j).slice(0,i+1))+tag('exp(scores) before masking')+grid(a,4)+tag('Values')+grid([2,4,8,0],4)+'Weighted sum = '+probs.reduce((s,x,j)=>s+x*[2,4,8,0][j],0).toFixed(3)
 },2)
 if(kind==='loss'){
 panel.innerHTML=tag('Target logit · red')+'<pre>pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)</pre>'+'<input aria-label="Red logit" type=range min=-5 max=5 value=0 step=.01><div></div>'
 let r=$('input')
 r.oninput=()=>{
 let z=[+r.value,1,0],s=z.reduce((a,v)=>a+Math.exp(v),0)
 panel.lastChild.innerHTML=z.map((v,i)=>['red','blue','gold'][i]+'　'+v.toFixed(2)+'　'+(100*Math.exp(v)/s).toFixed(1)+'%<div class=bar style="width:'+100*Math.exp(v)/s+'%"></div>').join('')+'Loss　'+(Math.log(s)-z[0]).toFixed(3)+' nats'
 }
 r.oninput()
 }
 if(kind==='race'||kind==='size')controls(kind==='size'?['Small','Medium','Large']:['Test loss','M tokens to 2','Seconds to 2','M tokens/s'],i=>{
 if(kind==='size'){
 let c=[192,384,640][i],l=[4,6,10][i]
 return '<p>'+l+' blocks · '+c+' features · '+c/64+' heads per block</p>'+tag('Tables · (4096 + 256) C')+'<pre>'+4352*c+'</pre>'+tag('Blocks · 12 L C²')+'<pre>'+12*l*c*c+'</pre>Estimated weights　'+(4352*c+12*l*c*c).toLocaleString()
 }
 let a=[[1.803,1.522,1.383],[89.46,37.27,29.82],[54.1,43.7,119],[1.76,.856,.252]][i]
 return '<p>'+(i===3?'Higher':'Lower')+' wins</p>'+a.map((x,j)=>['Small','Medium','Large'][j]+'　'+x+'<div class=bar style="width:'+100*x/Math.max(...a)+'%"></div>').join('')
 })
}
function render(){
 n=Math.min(slides.length,Math.max(1,Math.floor(+location.hash.slice(1))||1))-1
 menu.value=n
 orient()
 let [t,p,c,q,a]=slides[n]
 $('label').textContent=n<studyStart?'Foundations   /   0–54 min':n<labStart?'TinyStories   /   54–90 min':'CPU lab   /   '+['0–10','10–25','25–35','35–50'][n-labStart]+' min'
 $('h1').textContent=t
 $('#body').textContent=p
 $('details').open=false
 $('summary').textContent=q
 $('#answer').textContent=a
 panel.style.fontSize=""
 if(c.startsWith('@'))diagram(c.slice(1))
 else{panel.innerHTML=tag(n>=labStart?'Lab notebook':n>=studyStart?'Project notebook':'Worked example')+'<pre></pre>'; $('pre').textContent=c}
 $('#count').textContent=(n+1)+' / '+slides.length
 $('#progress').style.width=100*(n+1)/slides.length+'%'
 $('#prev').disabled=!n
 $('#next').disabled=n===slides.length-1
 scrollTo(0,0)
}
onhashchange=render
render()
</script></html>"""
for name, content, accent in [('Programming',program,'#006c61'),('Math',math,'#804229')]:
    rows = [line.replace(r'\n','\n').replace('\\\\','\\').split('|') for line in '\n'.join([content,study,lab]).splitlines()]
    assert all(len(row)==5 for row in rows)
    html = template.replace('TRACK',name).replace('ACCENT',accent).replace('DATA',json.dumps(rows)).replace('SOURCE',json.dumps((root/'train_tiny.py').read_text()))
    (root/f'Beginner-{name}.html').write_text(html)
