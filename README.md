# UCU AI Homework 4 — Ukrainian math

## Setup
Create a public repository using https://github.com/ucu-ai-course/ucu-ai-hw-template via **Use this template**. Upload the contents of this archive directly into the repository root, keeping the template's `index.html`, `assets/`, `.github/`, and `.nojekyll` intact. Enable GitHub Pages using GitHub Actions. Review the technical report in `report.md` and verify it against your own work before submission. Submit the repository link as required by the assignment.

## Reproduction
Use Kaggle with CUDA T4 and Internet enabled. Attach the competition dataset; do not commit it. Install dependencies in a GPU environment with PyTorch already installed. For Gemma, accept the model license and authenticate if necessary.

```bash
pip install -r requirements.txt
python code/run.py --mode validate-final --data /path/to/data --out outputs
python code/run.py --mode baseline --data /path/to/data --out outputs
python code/run.py --mode retry --data /path/to/data --out outputs --baseline outputs/submission_baseline.csv
```

Use `--models mamay` for MamayLM-only validation. `--data` must contain train.csv, test.csv and sample_submission.csv. The baseline uses MamayLM with greedy decoding and a 192-token limit. Retry applies three-shot prompting to zero predictions, which may also replace correct zeros. The checkpoint fingerprint includes the input statements and IDs. Output identity with the historical CSV is not guaranteed. Voting and additional-solution experiments are not implemented in this runner.

## Results
`results/leaderboard.csv` records the personal Kaggle scores from the supplied screenshot. `results/submission_audit.json` records independently checked format statistics and SHA-256. No ground-truth test answers were available. Before publishing the CSV, verify competition rules permit sharing submissions.

## Code layout

`code/run.py` loads the model, parses numerical answers, builds prompts, generates answer
