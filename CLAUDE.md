# CLAUDE.md — TableTalk (ABSA)

Aspect-Based Sentiment Analysis on restaurant reviews (SemEval-2014 Task 4). This file is the
standing context for every Claude Code session on this repo: project context, the post-wipe
rebuild/orchestration workflow, and the safety rules. Read it fully at the start of each session.

## Who I am
Aditya — final-year B.Tech IT student, strong full-stack background (React, Node, FastAPI, SQL),
learning the ML parts as I build. I fast-track with Claude Code but must understand and be able to
defend every line in interviews. A resume I can't back up has cost me a shortlist — don't let that
happen. Push back on anything over-engineered or indefensible; honesty over agreement.

## What this project is
A production-quality ABSA system. The model is the vehicle; the production engineering (MLOps, API,
deployment, CI/CD, full-stack integration) is the point. Given a restaurant review, predict sentiment
for five fixed aspect categories — food, service, ambience, price, misc — each with a confidence
score, served via FastAPI + a React UI, wrapped in MLflow / Docker / GitHub Actions.

Stack: Python 3.11 (matches Dockerfile.api and CI), PyTorch (CUDA build, RTX 4060), HuggingFace Transformers (distilbert-base-uncased),
scikit-learn, MLflow, FastAPI, React, Docker + Compose, GitHub Actions, pytest.

## How we work (sprints)
- Work in small sprints, one component at a time. State the sprint goal in one line; summarize at the
  end. No large multi-file dumps.
- Per sprint, write a thorough `explanations/sprint-XX.md` instead of explaining inline: what each
  component does, why, the key ML concepts, and the 2-3 things an interviewer is most likely to probe.
  I read these and discuss them separately to solidify understanding.
- Commit after each working piece with a clear message, and PUSH to GitHub every time (a second wipe
  must not cost more than one task). Commit explanation files too.

## Key design decisions (context — defend these)
- Restaurant domain (fixed aspect categories) over laptops (aspect-term sequence labelling), to keep
  the ML tractable and spend effort on the production layer.
- 4 states per aspect — not-mentioned, positive, negative, neutral — because reviews don't mention
  every aspect, so "not-mentioned" must be a real class.
- "Conflict" polarity is MASKED per-aspect via ignore_index=-100 (the other aspects keep their labels).
  Distinct from "not-mentioned", which is a learnable class.
- Shared DistilBERT encoder + five 4-way heads implemented as one Linear(768,20) reshaped to (5,4):
  identical math to five heads, one matmul, one forward pass; each head's softmax = the UI confidence.
- Hand-written training loop (not HF Trainer), deliberately, to understand every line.
- Report macro-F1, not accuracy (accuracy hides the class imbalance from "not-mentioned" dominance).
- Sanity check: untrained 4-way loss must be ~ln(4)=1.3863 before training (caught reshape/mask bugs).

## Known result (what a correct restore reproduces)
Shipped model (see README "Results"): test macro-F1 ~0.638 on the 800-sentence SemEval-2014 gold set,
trained with `python ml/src/train.py --extra-data relabelled --pooling attention --class-weights
sqrt-inverse --eval-test --register`. Per aspect: food 0.678, service 0.666, misc 0.651, price 0.615,
ambience 0.580. Neutral F1 is still 0.000 for service/ambience/price (test supports of 3, 8, 1).
The original [CLS]-pooling baseline was ~0.55 (validation ~0.5395).

## Open decisions (not finalized)
NOTE: the repo has since moved past the first two items below. It shipped sqrt-inverse class weights
plus MAMS-ACSA supplementary data (neutral F1 0.119 -> 0.243); see README "Limitations" and
explanations/. Treat README + explanations/ as authoritative where they differ from this file.
- Neutral-class handling: (1) report honestly, (2) collapse neutral into not-mentioned (leaning,
  cleaner/honest), or (3) class weighting/oversampling (marginal — can't create signal from ~10
  examples). Decide WITH MLflow measurement in place.
- Pool SemEval 2015/2016 restaurant data for more neutral examples (legitimate, not yet done).
- Tables dropped by text extraction — revisit only if evaluation shows it costs answers.
- Resume: lead with engineering numbers, not the 0.54 F1; the F1 + per-class decomposition is a spoken
  answer, not a headline. Never list unbuilt features.

## Rebuild / orchestration workflow (post SSD wipe)
Most code survived on GitHub (we pushed after every piece). What was lost is gitignored: dataset,
trained model, mlruns history, venv, node_modules, any .env. So this is mostly restoration.
- Opus is the orchestrator: FIRST audit GitHub against the inventory (REBUILD_PACK.md §1) and produce
  a gap report; write briefs; review every diff; test; decide merges. Never hand off decisions.
- Delegate only well-scoped, verifiable tasks: Neon/agy for local terminal tasks confined to the
  project folder (data download, retrain, smoke tests); Sonnet subagents for single-file
  implementation/verification. Opus keeps Docker/system tasks and all design decisions.
- Every worker gets a brief: GOAL / SPEC / FILES-IT-MAY-TOUCH / VERIFY (test or run command) /
  CONSTRAINTS. Workers build in their own git worktree on a branch; Opus reviews + tests before merge;
  commit and push after each task.
- Order by demo priority: audit -> env (torch CUDA + requirements) -> data -> retrain -> API verify
  -> frontend verify -> docker smoke -> restore any missing files -> (optional) neutral-class fix.

## Safety rules (MUST be in place and TESTED before any agent runs)
- Daily work in a STANDARD (non-admin) Windows account; UAC = "Always notify". Never run VS Code,
  terminals, agents, or installs from an admin session except a one-off manual install I do myself.
- Claude Code: deny rules + a PreToolUse guard hook that BLOCK any command containing diskpart,
  Clear-Disk, Initialize-Disk, Format-Volume, Remove-Partition, New-Partition, Set-Partition,
  PhysicalDrive, bcdedit, "rd /s", "rmdir /s", "rm -rf", or Remove-Item -Recurse on any drive root or
  the user-profile root. TEST the block (e.g. `echo diskpart` must be refused) before any real work.
- Neon/agy: auto-execution/Turbo OFF (approve every command); restrict to the project folder/worktree;
  never disk/system/admin. Opus stops any agy hub/background process at session end and confirms none
  is left running.
- Backups: push to GitHub after every task; keep .env out of git; keep OneDrive/Google Photos backup
  on for personal files.

## The one rule
If I can't explain a line under questioning, it doesn't go in.
