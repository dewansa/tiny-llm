# Commission a beginner lesson on pretraining a language model

Build a two-hour self-contained reading and interactive lesson that also works live for a 9–11 AM Pacific ML class. Our instructor presents from a CPU laptop, opens a Jupyter notebook, and shows evidence from real GPU training done beforehand. Students do not need GPUs, installations or a math background. The instructor is comfortable with the mathematics. Design a first encounter with this subject.

Students know a little about neural networks. They have never worked with tensors or Transformers. They should be able to read and use the HTML on their own, including on a phone. Put the essential teaching in the document itself. The instructor’s live route and speaker notes are optional.

## Start with a map

Once the reader has made a prediction, show how it travels through the network. Give each operation a purpose in plain language. Show what happens when the answer is known during training and what happens when the model is asked to continue writing. Let the reader zoom into each piece and return to the same stage.

## The outcome

Students should be able to take a short sentence, construct a training question and its answer, explain how the model changes through practice, and explain how it writes new text. They should be able to inspect a small batch of tokens, say what one row and position mean, and identify a way a beautiful score can mislead. Show how a GPU helps and how to choose between trained models based on measurements. Use an analogy only when it leads to a concrete operation students can see or carry out.

## Required intellectual ground

- Begin with something students can do. Elicit a prediction and make each new idea solve an actual obstacle in that prediction game. Explain what an LLM is, what the model starts with, what training means, what a learned number is and what stays fixed when it writes. Revisit one running example often enough for the audience to predict the next operation.
- Explain the dataset and next-token labels. Show why a text file contains its own answers. Move from readable words to actual token boundaries, the vocabulary and integer IDs. Explain a frequent-pair merge and distinguish building a tokenizer from training the neural network.
- Make lists, rows, dimensions, batches and tensor shapes concrete. Work one small example all the way through. Show how an ID selects learned numbers, how position enters, why a word needs context, how a causal mask prevents peeking and how attention compares, weights and combines information. Show what a block changes, what its shortcut preserves and why we repeat blocks. Explain the roles of multiple heads, normalization, and the per-position network without assuming matrix algebra.
- Turn output scores into probabilities. Grade the actual answer. Distinguish forward computation, loss, gradients, backpropagation and the optimizer update. Trace an individual parameter before and after an update. Show the new prediction. Explain learning rate, batch size, context length, model size and the cost of more practice by changing one thing at a time.
- Connect the operations to a short PyTorch walkthrough. Contrast making many supervised predictions in one training pass with writing one new token at a time. Show the effect of sampling temperature. Distinguish completion from following instructions.
- Treat the measured GPU trials as problems to solve. Cover training versus validation, leakage, memorization, held-out test data, speed versus quality and fair comparisons. Include a simple experiment in choosing hyperparameters and a physical explanation of one GPU performance finding. Move architectural variants, detailed math and extra experiments off the critical path if they overwhelm the core story.

## Teaching quality

State the puzzle before introducing a mechanism. Explain new terms in everyday language before abbreviating them. Use a single consistent example, units and visual conventions. Demonstrate where the numbers came from, what changed, and how a learner would check it. For each major step, elicit a prediction before revealing the answer. Include likely mistakes and the instructor’s repair, at least one brief student activity with a worked answer, and a final task using a new sentence. A beginner must be able to recover after getting one answer wrong. Avoid prompts that hand students the answer before asking them to reason.

Provide a timed route that adds to 120 minutes including transitions, interaction, code, experiments and a small break. Make optional material unmistakable. Build original animated explanations controlled by the learner, with legible projection and no internet dependency. Visual transitions should carry the actual reasoning, such as shifting answer labels or tracing feedback. A short animation should be replayable. Tell the presenter exactly when to pause, ask, switch to the notebook, or use a saved sample if a live operation fails.

## Review process

Use separate authors and reviewers. First read the tutorial in silence, without the instructor guide. Point to the first unexplained step, check the arithmetic and verify that the worked example matches the live notebook. Try to predict an answer before scrolling or tapping a control. Check whether the page has given it away. Then try a new sentence to find out what the learner can do independently.

Revise, then ask a new reviewer who has not seen the first critique to repeat the exercise. Check that both branches of the network map fit the projector, that the reading path works on a small screen, and that the instructor can run the lesson inside two hours. Keep untested teaching hypotheses separate from measured numerical findings.
