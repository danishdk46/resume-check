# Decisions

Each entry gives the choice, the other option and the reason. Decisions 1 to 15 were made and committed before any
model was scored on the real data.

## Data

**1. The files match the dataset pages.** Atlas has 13,389 rows and 43 categories, classic has 962 rows and 25
categories, and no text is empty. After cleaning, 15 atlas rows and 22 classic rows have fewer than 30 words and are
dropped. The counts are in `results/data.json`.

**2. The dataset version is fixed in the code.** The other option is to download the newest version each time. A fixed
commit hash means that the numbers cannot change because someone edits the dataset.

**3. Extra masking for atlas.** The atlas authors already removed all punctuation, so `ana@mail.com` is stored as
`anamailcom` and a normal email pattern cannot see it. We also mask words of at least 9 letters that end in `com`, and
words that contain `linkedincom` or `githubcom`. Words such as `telecom` stay.

**4. A phone number has at least 9 digits.** The other option was 7 or 8, but then `2015 - 2019` is masked too. Short
phone numbers are therefore missed. Lists of dates such as `062016 102018` are masked by mistake. That loses little,
because dates say almost nothing about a job category.

**5. Names are not masked.** The spec asks only for emails, phone numbers and links. Masked text can still contain the
name of a person, so it stays in `data/`, which is not committed.

## Duplicates

**6. LSH searches with the limit 0.5, not 0.8.** LSH is a filter that can miss pairs close to its limit. A lower limit
gives more candidates and fewer misses, and the exact Jaccard check removes the extra ones. One search then serves the
limits 0.7, 0.8 and 0.9.

**7. The LSH check compares 500 resumes with the whole dataset.** The spec says 500 resumes with each other. Two random
resumes are almost never copies, so that check had almost no pairs to miss and proved nothing. The pair counts for
all three limits are in `results/duplicates.json`.

**8. Groups come from chains.** If A is a copy of B and B is a copy of C, all three are one group, even if A and C are
below the limit. The other option, only complete groups, could put B and C on different sides of a split.

## Experiment

**9. The word pattern of TF-IDF is changed.** The default pattern of `TfidfVectorizer` turns `c++` and `c#` into `c`
and then drops it. We use "two or more characters without a space". All other settings are as the spec says.

**10. `LinearSVC` gets `random_state=0`.** Its solver uses random numbers. Without a fixed seed, two runs can differ.

**11. Categories are left out by number of groups.** A category with fewer than 5 groups cannot be in all 5 folds of
the grouped split. Classic loses 3 categories and atlas none. They are left out of all three splits.

**12. The unique split keeps the first row of each group.** The other option is a random row. First is simpler. If the
copies have different categories, this keeps the first label.

**13. The standard deviation is the sample standard deviation over the 15 runs.** It shows how much the runs differ. It
is not a confidence interval, because the runs share training data.

**14. The file test uses the linear SVM on atlas.** The model was chosen before the scores were known. The training data
is folds 1 to 4 of the grouped split with seed 0, and the 200 files come from fold 0.

**15. numpy, scipy and joblib are in `requirements.txt`.** They are not new libraries: scikit-learn installs them. They
are pinned because their version can change the numbers.

## Tool and project

**16. The job match learns word weights from 2,000 atlas resumes, the job and the uploads.** The other option is to use
only the job and the uploads. With so few texts, all missing words get the same weight. English stop words are removed.

**17. The page model is saved in `data/`.** The other option is to train it at every start, which takes more than a
minute. It is not committed, because its word list and reference texts come from real resumes.

**18. `--quick` writes to `data/quick_results/`.** The other option is `results/`, but then a quick test would replace the
real results.

**19. The answer and all result tables in the README are written by `report.py`.** A test compares them with `results/`.

**20. Milliseconds per file change in every run.** All accuracy numbers stay the same, but speed depends on what else the
laptop is doing.

**21. `SPEC.md` is not committed.** It is the private plan for this project and not part of the folder structure.

**22. The web page is only open to this computer.** Streamlit normally listens on the whole network. Resumes are
private, so `.streamlit/config.toml` allows only `localhost` and turns off usage statistics.

## Added after the first full run

**23. The difference is also reported for each seed.** This was added after the scores were known, because a small
difference could be noise. It is only one more way to show the same runs. No setting, model or split was changed.

**24. `errors_to_read.csv` is never replaced.** The other option is a new file in every run, but that would delete the
reasons written by hand. Delete the file yourself if you want a new one.

## Added after a review

**25. Cleaning was corrected after the scores were known.** The first link pattern treated `ASP.NET` as a web address and
deleted `ASP.NET/C#/SQL` completely. Now only names that end in `.com`, `.org` or `.edu` count as a link when they have no
`http` or `www`. This is a bug fix and not tuning. The results before the fix are in the git history.

**26. Tests with and without a copy are counted over all runs.** The first version took the mean of the 15 runs. On classic
some runs have almost no test resume without a copy, so those runs counted far too much. The table now shows the counts.

**27. The first commit contains several build steps.** The plan was one commit per step. Library downloads were slow, so the
code of the first steps was finished before it could run, and it was committed together.

**28. Two result tables are in `docs/EXPLAIN.md` and not in the README.** With all tables the README was three pages long,
and the limit is two. The accuracy for tests with and without a copy, and the file test, are in EXPLAIN Part 3.
