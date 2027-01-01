# Resume Check

How much does accuracy change when copies of the same resume are in both the training and the test data?
<!-- answer:start -->
<!-- answer:end -->

Many tutorials test on a random split. If a resume is in the dataset twice, one copy can be in the training data and the
other in the test data. Then the model has already seen the answer. This project measures that effect on two public
datasets, and adds a small web page that compares resumes with a job description.

## Results

Accuracy with 5 folds and 3 seeds (15 runs, sd = standard deviation). **Random** is the usual split. **Grouped** keeps
all copies on one side and has the same rows. **Unique** keeps one resume per group, so it has less training data.

<!-- accuracy:start -->
<!-- accuracy:end -->

The difference is calculated before rounding. The 15 runs share data, so they are not independent, and we give no
p-value. [docs/EXPLAIN.md](docs/EXPLAIN.md) shows the difference for each seed.

![Random against grouped accuracy for each model and dataset](results/accuracy.png)

Accuracy in the random split only, for tests with and without a copy in the training data. "Of" gives the number of tests
over all runs. Classic has so few tests without a copy that its last column is not reliable:

<!-- copies:start -->
<!-- copies:end -->

How many copies there are (Jaccard limit 0.8, and two other limits to show how much the limit matters):

<!-- duplicates:start -->
<!-- duplicates:end -->

"Mixed labels" means that copies of the same resume have different categories. At least one of those labels is wrong or
unclear, so a copy in the training data does not always help. The [second chart](results/copies.png) shows the group sizes.

PDF and DOCX check: atlas test resumes were written to files, read back and classified again with the linear SVM.

<!-- files:start -->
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
