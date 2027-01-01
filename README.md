# Resume Check

How much does accuracy change when copies of the same resume are in both the training and the test data?
<!-- answer:start -->
**Answer:** on **atlas**, 24.9% of the resumes have a copy, and the best model (Linear SVM) scores 82.8% with a random split but 81.1% when copies stay on one side (+1.6 points); on **classic**, 99.5% of the resumes have a copy, and the best model (Linear SVM) scores 99.6% with a random split but 84.3% when copies stay on one side (+15.3 points).
<!-- answer:end -->

Many tutorials use a random split. If a resume is in the dataset twice, the model may have already seen the answer. This
project measures that effect, and adds a small web page that compares resumes with a job description.

## Results

Mean accuracy over 15 runs (5 folds, 3 seeds), with the standard deviation in brackets, and mean macro F1. **Random** is the usual split.
**Grouped** has the same rows but keeps all copies on one side. **Unique** keeps one resume per group, so it has less
training data. **Difference** is random minus grouped accuracy in points, calculated before rounding.

<!-- accuracy:start -->
| Dataset | Model | Random % | Grouped % | Difference | Unique % | F1 random | F1 grouped |
| --- | --- | --- | --- | --- | --- | --- | --- |
| atlas | Most common category | 3.1 (0.0) | 3.1 (0.0) | **0.0** | 3.3 (0.0) | 0.001 | 0.001 |
| atlas | Naive Bayes | 62.5 (0.6) | 61.0 (1.0) | **+1.6** | 59.2 (0.6) | 0.566 | 0.548 |
| atlas | KNN (k=5) | 66.5 (0.8) | 64.8 (0.9) | **+1.7** | 65.3 (0.8) | 0.652 | 0.635 |
| atlas | Linear SVM | 82.8 (0.5) | 81.1 (0.7) | **+1.6** | 80.9 (0.6) | 0.820 | 0.805 |
| classic | Most common category | 10.2 (0.3) | 10.2 (1.5) | **0.0** | 8.7 (1.7) | 0.008 | 0.008 |
| classic | Naive Bayes | 91.8 (1.9) | 35.0 (7.9) | **+56.8** | 27.8 (5.0) | 0.884 | 0.226 |
| classic | KNN (k=5) | 97.7 (1.7) | 73.6 (10.0) | **+24.1** | 79.8 (5.1) | 0.972 | 0.703 |
| classic | Linear SVM | 99.6 (0.5) | 84.3 (6.6) | **+15.3** | 89.3 (4.0) | 0.997 | 0.833 |

Categories left out because they have fewer than 5 groups: none (atlas); Operations Manager, PMO, Web Designing (classic).
<!-- accuracy:end -->

The 15 runs share data, so they are not independent, and we give no p-value. [docs/EXPLAIN.md](docs/EXPLAIN.md) has the
difference for each seed, the accuracy for tests with and without a copy in training, and the check of LSH.

![Random against grouped accuracy for each model and dataset](results/accuracy.png)

How many copies there are (Jaccard limit 0.8, and two other limits to show how much the limit matters):

<!-- duplicates:start -->
| Dataset | Resumes | Groups | With a copy | Limit 0.7 | Limit 0.9 | Largest group | Mixed labels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| atlas | 13,374 | 11,560 | 24.9% | 27.9% | 21.7% | 14 | 171 of 1,520 |
| classic | 940 | 161 | 99.6% | 99.6% | 99.6% | 18 | 0 of 157 |
<!-- duplicates:end -->

"Mixed labels" counts the groups with copies where the copies have different categories. There, a copy in the training data
does not always help. The [second chart](results/copies.png) shows the group sizes.

Atlas test resumes written to files, read back and classified again with the linear SVM:
<!-- files:start -->
PDF 0 of 200 failed, 100.0% of words recovered, 100.0% same predictions; DOCX 0 of 200 failed, 100.0% of words recovered, 100.0% same predictions.
<!-- files:end -->

## Run it

With Python 3.11 or newer, create a virtual environment with `python -m venv .venv`. Activate it with
`.venv\Scripts\Activate.ps1` (PowerShell), `source .venv/bin/activate` (bash) or `source .venv/Scripts/activate` (Git Bash).

```
python -m pip install -r requirements.txt
python -m resume_check.run_all
python -m streamlit run app.py
```

The second command downloads about 57 MB. Add `--quick` to use only the small dataset. Tests: `python -m pytest`.

## How it works

1. `text.py` masks emails, phone numbers and links, and cleans the text.
2. `duplicates.py` finds copies: MinHash LSH on groups of 5 words, an exact Jaccard check, and union-find for the groups.
3. `splits.py` makes the splits. `experiment.py` fits TF-IDF on the training fold only and tests four models.
4. `screen.py` and `app.py` are the web page. Files stay in memory and are never saved.

[docs/EXPLAIN.md](docs/EXPLAIN.md) explains every idea. [docs/DECISIONS.md](docs/DECISIONS.md) gives the reason for each
choice.

## Limits

- Classic has very few different resumes, so its grouped and unique scores change a lot from run to run.
- Many atlas texts come from resume example websites. Similar resumes from one template can stay below the limit.
- Atlas has no punctuation or stop words. On real resumes the web page can make more mistakes.
- The test files have a simple layout. Columns and tables are harder, and scanned PDFs have no text.
- There is no data about who was hired. The similarity score is not a measure of a good candidate.
- Names are not masked, and unusual emails or phone numbers can be missed.

## Data and licences

- **atlas**: [ahmedheakl/resume-atlas](https://huggingface.co/datasets/ahmedheakl/resume-atlas), MIT licence, from the paper
  [ResumeAtlas](https://arxiv.org/abs/2406.18125). Reported by the authors, different split, not directly comparable: 81.3%
  for TF-IDF with Naive Bayes, 79.2% for TF-IDF with SVM and 91.2% for BERT.
- **classic**: [brackozi/Resume](https://huggingface.co/datasets/brackozi/Resume), MIT licence.
- The code has the [MIT licence](LICENSE). It does not cover the datasets.

