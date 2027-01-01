# Resume Check

How much does accuracy change when copies of the same resume are in both the training and the test data?
<!-- answer:start -->
**Answer:** on **atlas**, 24.9% of the resumes have a copy, and the best model (Linear SVM) scores 82.8% with a random split but 81.1% when copies stay on one side (+1.6 points); on **classic**, 99.5% of the resumes have a copy, and the best model (Linear SVM) scores 99.6% with a random split but 84.3% when copies stay on one side (+15.3 points).
<!-- answer:end -->

Many tutorials test on a random split. If a resume is in the dataset twice, one copy can be in the training data and the
other in the test data. Then the model has already seen the answer. This project measures that effect on two public
datasets, and adds a small web page that compares resumes with a job description.

## Results

Accuracy with 5 folds and 3 seeds (15 runs, sd = standard deviation). **Random** is the usual split. **Grouped** keeps
all copies on one side and has the same rows. **Unique** keeps one resume per group, so it has less training data.

<!-- accuracy:start -->
| Dataset | Model | Random | Grouped | Random minus grouped | Unique | Macro F1 random | Macro F1 grouped |
| --- | --- | --- | --- | --- | --- | --- | --- |
| atlas | Most common category | 3.1% (sd 0.0) | 3.1% (sd 0.0) | **0.0** | 3.3% (sd 0.0) | 0.001 | 0.001 |
| atlas | Naive Bayes | 62.5% (sd 0.6) | 61.0% (sd 1.0) | **+1.6** | 59.2% (sd 0.6) | 0.566 | 0.548 |
| atlas | KNN (k=5) | 66.5% (sd 0.8) | 64.8% (sd 0.9) | **+1.7** | 65.3% (sd 0.8) | 0.652 | 0.635 |
| atlas | Linear SVM | 82.8% (sd 0.5) | 81.1% (sd 0.7) | **+1.6** | 80.9% (sd 0.6) | 0.820 | 0.805 |
| classic | Most common category | 10.2% (sd 0.3) | 10.2% (sd 1.5) | **0.0** | 8.7% (sd 1.7) | 0.008 | 0.008 |
| classic | Naive Bayes | 91.8% (sd 1.9) | 35.0% (sd 7.9) | **+56.8** | 27.8% (sd 5.0) | 0.884 | 0.226 |
| classic | KNN (k=5) | 97.7% (sd 1.7) | 73.6% (sd 10.0) | **+24.1** | 79.8% (sd 5.1) | 0.972 | 0.703 |
| classic | Linear SVM | 99.6% (sd 0.5) | 84.3% (sd 6.6) | **+15.3** | 89.3% (sd 4.0) | 0.997 | 0.833 |

Categories left out because they have fewer than 5 groups: none (atlas); Operations Manager, PMO, Web Designing (classic).
<!-- accuracy:end -->

The difference is calculated before rounding. The 15 runs share data, so they are not independent, and we give no
p-value. [docs/EXPLAIN.md](docs/EXPLAIN.md) shows the difference for each seed.

![Random against grouped accuracy for each model and dataset](results/accuracy.png)

Accuracy in the random split only, for tests with and without a copy in the training data. "Of" gives the number of tests
over all runs. Classic has so few tests without a copy that its last column is not reliable:

<!-- copies:start -->
| Dataset | Model | Tests with a copy in training | Tests without |
| --- | --- | --- | --- |
| atlas | Naive Bayes | 69.5% of 8,340 | 60.7% of 31,782 |
| atlas | KNN (k=5) | 76.2% of 8,340 | 64.0% of 31,782 |
| atlas | Linear SVM | 89.1% of 8,340 | 81.1% of 31,782 |
| classic | Naive Bayes | 93.1% of 2,429 | 26.1% of 46 |
| classic | KNN (k=5) | 98.2% of 2,429 | 73.9% of 46 |
| classic | Linear SVM | 100.0% of 2,429 | 78.3% of 46 |

Share of tests in the random split that have a copy in the training data: 20.8% on atlas, 98.1% on classic.
<!-- copies:end -->

How many copies there are (Jaccard limit 0.8, and two other limits to show how much the limit matters):

<!-- duplicates:start -->
| Dataset | Resumes | Groups | With a copy | With limit 0.7 | With limit 0.9 | Largest group | Groups with mixed labels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| atlas | 13,374 | 11,560 | 24.9% | 27.9% | 21.7% | 14 | 171 of 1520 groups with copies |
| classic | 940 | 161 | 99.6% | 99.6% | 99.6% | 18 | 0 of 157 groups with copies |

LSH check on atlas: 500 random texts were compared with all 12,061 different texts by brute force. Near-copies found: 88 pairs at limit 0.7 (0 missed by LSH), 50 pairs at limit 0.8 (0 missed by LSH), 24 pairs at limit 0.9 (0 missed by LSH).
<!-- duplicates:end -->

"Mixed labels" means that copies of the same resume have different categories. At least one of those labels is wrong or
unclear, so a copy in the training data does not always help. The [second chart](results/copies.png) shows the group sizes.

PDF and DOCX check: atlas test resumes were written to files, read back and classified again with the linear SVM.

<!-- files:start -->
| Format | Files | Failed | Words recovered | Same prediction | Milliseconds to read and classify |
| --- | --- | --- | --- | --- | --- |
| PDF | 200 | 0 | 100.0% | 100.0% | 33 |
| DOCX | 200 | 0 | 100.0% | 100.0% | 43 |
<!-- files:end -->

## Run it

You need Python 3.11 or newer. Create and activate a virtual environment first: `python -m venv .venv`, then
`.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in bash (`source .venv/Scripts/activate` in Git
Bash on Windows). Then these commands work in every shell:

```
python -m pip install -r requirements.txt
python -m resume_check.run_all
python -m streamlit run app.py
```

The second command downloads about 57 MB, repeats everything and writes `results/`. Add `--quick` for a short test with the
small dataset and one seed. Run the tests with `python -m pytest`.

## How it works

1. `text.py` masks emails, phone numbers and links, and cleans the text.
2. `duplicates.py` finds copies: groups of 5 neighbouring words, MinHash LSH to find candidates, the exact Jaccard value
   to check them, and union-find to build groups.
3. `splits.py` makes the three splits. `experiment.py` fits TF-IDF on the training fold only and tests four models.
4. `screen.py` and `app.py` are the web page: TF-IDF similarity to a job description, matching and missing words, and the
   three most likely categories. Files stay in memory and are never saved.

`docs/EXPLAIN.md` explains every idea. [docs/DECISIONS.md](docs/DECISIONS.md) gives the reason for each
choice.

## Limits

- Classic has very few different resumes, so its grouped and unique scores change a lot from run to run.
- Many atlas texts come from resume example websites. Two resumes from one template can be similar but stay below the limit.
- The atlas text was published without punctuation and stop words. A real resume looks different, so the web page can make
  more mistakes than the table suggests.
- The test files have one column of plain text, and atlas texts contain only simple words. So reading them back is easy. Columns, tables and scanned pages are harder. Scanned PDFs contain no
  text, and the page says so.
- There is no data about who was hired. The similarity score is not a measure of a good candidate.
- Names are not masked, and some unusual emails or phone numbers can be missed. No resume text is in this repository.

## Data and licences

- **atlas**: [ahmedheakl/resume-atlas](https://huggingface.co/datasets/ahmedheakl/resume-atlas), MIT licence, from the paper
  [ResumeAtlas](https://arxiv.org/abs/2406.18125). The authors report 81.3% for TF-IDF with Naive Bayes, 79.2% for TF-IDF
  with SVM and 91.2% for BERT. These are reported by the authors, with a different split, and not directly comparable.
- **classic**: [brackozi/Resume](https://huggingface.co/datasets/brackozi/Resume), MIT licence.
- The code has the [MIT licence](LICENSE). It does not cover the datasets.

## How it was built

Danish Khan built this project in January 2027 with help from Claude Code.
