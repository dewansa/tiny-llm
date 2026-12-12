# One word ahead
## Instructor guide for a two-hour class

**For the first session, start with Beginner.html.** It teaches the subject through a worked example and gives feedback at each step. Use Live-route.html if presenting the reading lesson. Its timings include guided practice. Students can open that same Beginner.html on their own. Share Worksheet.html for additional practice.

The rest of this guide is an **alternative route using animated slides**. Choose one route for the two hours. For the slide route, open Lesson.html and Playground.html in two browser tabs. They contain the animations, real measurements and saved stories. The saved demos work without Wi-Fi. Print Worksheet.html for each student or let them type straight into the page and save it as PDF before closing. Use a desktop browser after downloading and unzipping the files. A GitHub preview will show source code.

The lesson asks whether a network can learn to write a story by making one small prediction at a time. By 11 AM, students should be able to point to the input and label, explain why the future is hidden, distinguish feedback from a weight update and challenge an impressive score.

### Before the room fills

1. Open the lesson at 100% browser zoom on a 16:9 display. Use **F** for full screen, **← →** for slides, **C** for contents and **R** to restart an animation. **N** opens notes on the same screen. Close notes before projecting an answer. Use Escape to exit full screen. After moving a slider, click the background to return arrow keys to navigation.
2. In the playground, try **Blind vote** with the ice cube starter. Read all three outputs once. Model text can be strange, repetitive or garbled. Choose a different starter for a young audience if necessary.
3. For live writing, use the full **Classroom.zip**. Extract the whole archive. Open a terminal in the directory containing `serve.py`. Use Python 3.11 or 3.12. Allow time to download PyTorch before class.
4. Keep the notebook open beside the slides. It includes executed cells, so the shapes and plots are visible even if you skip running them. Use **Restart Kernel and Run All** once during rehearsal.

### Laptop setup

On macOS or Linux, run the following in the extracted kit.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest tests
python serve.py
```

On Windows PowerShell, start with `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`, then follow the commands beginning with `python -m pip`. If activation is restricted, use `.\.venv\Scripts\python.exe` in place of `python`.

Open **http://127.0.0.1:8765/** exactly. The **Live writing** tab appears when the local server is running. The four other tabs use saved outputs. Only the complete kit includes the weights. If 8765 is busy, use `python serve.py --port 8766` and the matching address. Stop with Ctrl+C. The server binds only to the laptop and keeps the most recently used model in memory.

For a notebook, use a second terminal with the same environment active.

```bash
python -m pip install jupyterlab
python -m jupyter lab "Tensor lab.ipynb"
```

The `# %%` sections in `tensor_lab.py` are the same cells. Copy them into your own notebook or run the file alongside `model.py` and the `runs` directory. If the tokenizer cannot be found, check the notebook's working directory. The final two cells train a tiny model and test the mask on CPU.

## Run of show

| Pacific time | Slides | What to do |
|---|---|---|
| 9:00–9:08 | 1–3 | Have students finish “Lily opened the…” independently. Ask why several answers can be sensible. |
| 9:08–9:22 | 4–7 | Merge the spelling of “play,” split “seashell,” and move the targets. Run notebook cells 1–2. Ask students to count the eight guesses. |
| 9:22–9:46 | 8–16 | Trace the two copies of “saw.” Run cells 3–7. Let someone choose which word should be able to read “red.” Move the mask slider before revealing the answer. |
| 9:46–10:02 | 17–20 | Move probability from 10% to 1%. Ask which line edits weights. Run cells 8–11 live, including the one-batch test. |
| 10:02–10:15 | 21–24 | Stretch break for two minutes. Return to batch size, precision, attention and the GPU benchmark. |
| 10:15–10:32 | 25–31 | Hold a vote on the pilot rate. Reveal both starts in the report. Change the race from tokens to seconds. Let the class choose a stopping rule. |
| 10:32–10:44 | 32–34 | Diagnose the two mystery runs. Vote on the most damaging removal before revealing the ablation table. |
| 10:44–10:57 | 35–38 | Switch to the playground for rewind, blind vote, temperature and color recall. Use slides as a fallback. |
| 10:57–11:00 | 39 | Collect an exit ticket. Ask for one label, one bug test and one reason to train a smaller model. Slides 40–41 are reference material. |

**If running late**, skip slides 13, 15, 24 and 31. Preserve the mask test and mystery curves. For a longer lab, have pairs recreate one ablation from `ablate.py` and defend whether the comparison was fair.

## Five demonstrations

### 1. Rewind the education

Open **Training rewind**, choose Small and the box prompt. Start at zero, move to 32 and 100, then to 4,096 and the end. The slider uses recorded checkpoints, unevenly spaced in time. Ask when students first notice spacing, a grammatical clause and a consistent character. A few examples cannot date the first appearance of an ability.

### 2. Blind vote with an ice cube

In **Blind vote** select “Ben put an ice cube in the sun.” Ask for three separate votes on fluent English, physical plausibility and keeping the cast straight. Reveal the sizes. The small continuation makes the cube grow. The medium one melts it, then new names appear. One seed is a conversation starter. Try the box as a second trial.

### 3. One prompt, six temperatures

In **Temperature**, use Medium at 0, 0.8, then 2. Point to the first choice. Higher temperature spreads the probability across alternatives. At zero the highest-scoring token always wins. Fixed prompts and seeds keep comparisons legible. The bars in the playground scale to the biggest displayed probability, so use the printed percentages for comparisons.

### 4. Follow the last word

In **Attention & memory**, switch layers and heads. Highlight a strong connection, then ask if that proves a character remembered a color. Read the actual forced-choice results below it. Compare the earlier and later owner columns in Report.html. A model could be right half the time just by choosing the most recent color.

### 5. Take a suggestion from the room

In **Live writing** start with Medium, 40 new tokens, temperature 0.8, k = 50 and seed 17. Ask for a character, object and place. Keep that prompt, change only the seed, then try k = 1. For a slow laptop choose Small. If the server fails, reopen the offline playground. Live generation may differ across PyTorch versions.

```bash
python generate.py runs/medium/16384.pt "Once upon a time, a shy dragon" --seed 17
```

## Teaching boundaries

The token and ID example uses the GPU tokenizer. The notebook then switches to an eight-word classroom vocabulary so every value fits on screen. The arrows, toy scores and one-weight curve illustrate mechanics. Charts, story outputs, head weights and the measured batch comparison come from the included experiments. Encoded punctuation and incomplete bytes can appear in raw samples. Preserve them when discussing cleaning. Never promise factual answers, classroom-safe unreviewed generation or a general scaling law from three models.

## Optional lab after the exit ticket

For a five-minute variation, replace the last-quarter discussion with **slides 42–44**. Move both words in the rotary diagram. Ask which feature will help most, then reveal the two seeds. For a second five minutes use **slides 45–47** to see what happens when the models revisit the training stories. Ask when another pass becomes poor value.

The first study stays fixed at 268 million tokens. For a live comparison, start the server, choose **Live writing** and alternate between **16,384** and **65,536 · extended** for the same size. Keep the prompt and seed fixed. Open Followup.html for the detailed methods. The saved training rewind, attention and blind vote tabs still show the first study.
