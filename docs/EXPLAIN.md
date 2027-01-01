# How this project works

This file is for Danish. Part 1 explains each idea with a small example. Part 2 walks through the code. Part 3 has
questions that a professor could ask.

The examples in Part 1 are invented. Real results are in `results/` and in the README.

## Part 1: the ideas

### Words as numbers: TF-IDF

A model needs numbers, not text. So every resume becomes a list of numbers, one for each word in the vocabulary.

- **TF** (term frequency): a word that appears often in this resume gets a higher number. We use `1 + ln(count)`, so
  the tenth "java" adds less than the second one.
- **IDF** (inverse document frequency): a word that is in few resumes gets a higher number. "Hibernate" says more about
  a person than "work".
- The final weight is TF times IDF. Then the whole list is scaled to length 1, so long resumes do not win.

Example with three resumes: `java sql java`, `java python` and `sales`.

| Word | In how many resumes | IDF = ln((1 + 3) / (1 + count)) + 1 |
| --- | --- | --- |
| java | 2 | 1.288 |
| sql | 1 | 1.693 |

In the first resume, java appears twice: TF is `1 + ln(2) = 1.693`, and the weight is `1.693 * 1.288 = 2.180`. For sql
the weight is `1 * 1.693 = 1.693`. After scaling to length 1, the numbers are 0.790 for java and 0.613 for sql.

**Cosine similarity** of two scaled lists: multiply the numbers of each word and add everything up. The result is 0 when
no word is shared and 1 when the lists are the same. The web page uses this to compare a resume with a job.

### KNN (k nearest neighbours)

KNN does not learn rules. It stores all training resumes. For a new resume it finds the 5 closest ones, and they vote.

Example: the 5 closest resumes are Java, Java, Python, Java, Testing. Java has 3 votes, so the answer is Java.

If a copy of the new resume is in the training data, that copy is the closest neighbour. If there are several copies,
they win the vote. So copies help KNN directly.

### Naive Bayes

Naive Bayes counts which words each category uses. Then it asks: in which category is this text most likely?

Example: "payroll" makes up 2% of the words of HR resumes and 0.01% of the words of Java resumes. A text with "payroll"
makes HR 200 times more likely than Java. Each word multiplies the chance like this. It is called naive because it treats
words as independent, which is not true: "machine" and "learning" often come together.

Our version, `MultinomialNB`, uses TF-IDF weights instead of plain counts. It also learns how common each category is.
With little data, this pulls its answers towards the big categories.

### Linear SVM (support vector machine)

Think of every resume as a point in space. A linear SVM draws a straight border between two kinds of points and tries to
keep the gap around the border wide. The border is a list of word weights.

Example for "Java or not": java +2.0, spring +1.5, payroll -1.8. A text with "java spring" gets a positive sum: Java.

With many categories, `LinearSVC` learns one border per category ("this category or not") and takes the highest score.

### Cross-validation

One single test can be lucky. So we cut the data into 5 parts (folds). We train on 4 parts and test on the fifth, and
repeat until every part was the test once. We do this with 3 different shuffles (seeds 0, 1, 2). That gives 15 runs.
We report the mean, and the standard deviation (sd), which shows how much the runs differ.

The 15 runs are not independent, because they use the same resumes again and again. So we do not calculate a p-value.

### Accuracy and macro F1

Accuracy is the share of correct answers. It can hide problems.

Example: 9 HR resumes and 1 Java resume. A model that always says HR has 90% accuracy. But it never finds Java.

F1 combines two questions for one category: "when the model says Java, is it right?" (precision) and "does it find all
Java resumes?" (recall). Here F1 is 0.947 for HR and 0 for Java. **Macro F1** is the plain average: 0.474. Every category
counts the same, so small categories are not hidden.

### Data leakage

Leakage means that the model gets information in training that it will not have in real life. It is like seeing the exam
questions, with answers, the day before.

There are two kinds in this project:

1. **Copies.** The same resume is in training and in the test. This is what we measure.
2. **Features.** TF-IDF must learn its vocabulary and IDF from training resumes only. If it sees test resumes, that is
   leakage too. We fit it again for every fold, and a test checks this.

### Jaccard similarity

We need a number for "how equal are two texts?". First we cut each text into groups of 5 neighbouring words (shingles).
Then Jaccard is: shared shingles divided by all different shingles of both texts.

Example with sets of letters: {a, b, c} and {b, c, d} share 2 items and have 4 different items together. Jaccard is
2 / 4 = 0.5.

One changed word in the middle destroys 5 shingles, because 5 shingles contain that word. A text with 49 different words
has 45 shingles. After the change, 40 are shared and 50 exist together: 40 / 50 = 0.8. So one changed word in a text with
48 words or fewer can already bring it below our limit of 0.8. In a text with 100 words the value is still 0.90.

### MinHash

Comparing every pair of about 13,000 texts means almost 90 million comparisons of large sets. MinHash makes a small
fingerprint for each text.

Give every shingle a random number. Keep only the smallest number in the text. The useful fact: **the chance that two
texts have the same smallest number is equal to their Jaccard similarity.** Repeat this with 128 different random
numberings. If 102 of 128 smallest numbers are equal, Jaccard is about 102 / 128 = 0.80.

### LSH (locality-sensitive hashing)

MinHash makes one comparison cheap, but there are still too many pairs. LSH avoids most of them, like a hash index in a
database: look only in the same bucket.

Cut the fingerprint into 25 bands of 5 numbers. Two texts are candidates if at least one whole band is equal. For a
similarity s, the chance is `1 - (1 - s^5)^25`:

| Real similarity | Chance to become a candidate |
| --- | --- |
| 0.3 | 5.9% |
| 0.5 | 54.8% |
| 0.7 | 99.0% |
| 0.8 | 99.995% |

So real copies are almost always found, and different texts are mostly skipped. LSH only suggests pairs. We then calculate
the exact Jaccard value of every suggested pair, so there are no false copies. Missed copies are possible but rare.

### Union-find

Suppose A is a copy of B, and B is a copy of C. All three must be one group. Union-find does this fast.

Every resume has a parent. At the start each one is its own parent. "Join A and B" means: find the top parent of both and
connect them. Two resumes are in the same group if they have the same top parent. On the way up we shorten the path, so
the next search is faster. In SQL terms, this finds the connected components of a graph.

## Part 2: the code, in the order it runs

Everything starts in `run_all.py`.

1. **`data.py`** downloads each file from Hugging Face with a fixed commit hash, so everybody gets the same version.
   `load` counts rows, categories and empty texts, and calculates the SHA-256 of the file. `prepare` masks and cleans every
   text and drops those with fewer than 30 words.
2. **`text.py`** has two functions. `mask` replaces emails, links, squashed addresses and phone numbers with a space.
   `clean` calls `mask`, makes everything lower case, and keeps only letters, digits, `+` and `#`.
3. **`duplicates.py`** finds the copies. `find_all_copies` first joins equal texts with a dictionary. For the different
   texts, `find_candidates` makes a MinHash for each one and asks the LSH index for earlier texts in the same buckets.
   `score_pairs` calculates the exact Jaccard value. `assign_groups` uses union-find and returns one `group_id` per row.
   `check_lsh` compares LSH with brute force on a sample.
4. **`splits.py`** first has `rows_to_use`, which leaves out categories with fewer than 5 groups. `make_folds` returns 5
   pairs of training rows and test rows for the random, grouped or unique split.
5. **`models.py`** holds the TF-IDF settings and the four models. They were fixed before the first score.
6. **`experiment.py`** is the heart of the project. `run_fold` takes the training rows, fits TF-IDF on them, trains each
   model and predicts the test rows. `run_dataset` does this for every split, seed and fold. `summarise` calculates
   means, standard deviations and the difference between random and grouped.
7. **`file_test.py`** writes 200 test resumes as PDF and DOCX, reads them back with `files.py`, and compares words and
   predictions.
8. **`experiment.py`** again: `collect_errors` picks 30 wrong predictions for you to read. The file goes to `data/`. An
   existing file is never replaced, so your notes are safe.
9. **`screen.py`** trains and saves the model for the web page, a logistic regression on one resume per group. Logistic
   regression is also a linear model like the SVM, but it gives a score between 0 and 1 for each category.
10. **`report.py`** draws the charts and writes the numbers into the README and into Part 3 of this file.

**`app.py`** is separate. It takes the uploaded files and the job text, and calls `screen_files`. That function reads each
file, collects friendly messages for files it cannot read, and calls `compare` for the similarity and the words.

## Part 3: numbers and questions

These numbers are written by `report.py`. More are in the README tables.

<!-- numbers:start -->
**Answer:** on **atlas**, 24.9% of the resumes have a copy, and the best model (Linear SVM) scores 82.8% with a random split but 81.1% when copies stay on one side (+1.6 points); on **classic**, 99.5% of the resumes have a copy, and the best model (Linear SVM) scores 99.6% with a random split but 84.3% when copies stay on one side (+15.3 points).

| Random minus grouped, in points | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| atlas, Most common category | 0.0 | 0.0 | 0.0 |
| atlas, Naive Bayes | +1.6 | +1.5 | +1.7 |
| atlas, KNN (k=5) | +1.7 | +1.5 | +1.9 |
| atlas, Linear SVM | +1.7 | +1.7 | +1.5 |
| classic, Most common category | 0.0 | 0.0 | 0.0 |
| classic, Naive Bayes | +57.0 | +56.9 | +56.5 |
| classic, KNN (k=5) | +25.8 | +20.6 | +26.1 |
| classic, Linear SVM | +13.8 | +17.0 | +15.1 |

Share of tests in the random split that have a copy in the training data: 20.8% on atlas, 98.1% on classic.

| Dataset | Model | Tests with a copy in training | Tests without |
| --- | --- | --- | --- |
| atlas | Naive Bayes | 69.5% of 8,340 | 60.7% of 31,782 |
| atlas | KNN (k=5) | 76.2% of 8,340 | 64.0% of 31,782 |
| atlas | Linear SVM | 89.1% of 8,340 | 81.1% of 31,782 |
| classic | Naive Bayes | 93.1% of 2,429 | 26.1% of 46 |
| classic | KNN (k=5) | 98.2% of 2,429 | 73.9% of 46 |
| classic | Linear SVM | 100.0% of 2,429 | 78.3% of 46 |

LSH check on atlas: 500 random texts were compared with all 12,061 different texts by brute force. Near-copies found: 88 pairs at limit 0.7 (0 missed by LSH), 50 pairs at limit 0.8 (0 missed by LSH), 24 pairs at limit 0.9 (0 missed by LSH).

| Format | Files | Failed | Words recovered | Same prediction | Milliseconds to read and classify |
| --- | --- | --- | --- | --- | --- |
| PDF | 200 | 0 | 100.0% | 100.0% | 33 |
| DOCX | 200 | 0 | 100.0% | 100.0% | 43 |
<!-- numbers:end -->

**1. What is your main finding?**
It depends on how many copies there are. On classic almost every resume has a copy, and a random split makes all
three real models look far better than they are. On atlas far fewer resumes have a copy, and the difference is small.

**2. Is the small difference on atlas only noise?**
It has the same direction for all three seeds and for all three real models (see the table above). But the runs share data, so I do not claim
statistical significance. I can say that it is consistent and small.

**3. Why is the effect on atlas so small?**
Three reasons. Most test resumes have no copy in the training data. Many of those would be classified correctly
without the copy. And some copies have a different label, so they lead to a wrong answer.

**4. Why do you compare random with grouped, and not with unique?**
Random and grouped use the same rows and about the same training size. Only the position of the copies changes. Unique
also has fewer training rows, so two things change at once.

**5. Why does Naive Bayes lose so much on classic?**
Without copies there are only a few different training texts per category. Naive Bayes smooths its word counts and adds how
common each category is, so with little data it prefers big categories. The low macro F1 supports this explanation, but
I did not test it separately.

**6. Why is KNN on classic better with the unique split than with the grouped split?**
There are probably two reasons. First, voting: in the grouped split, one wrong neighbour can have five copies in the
training data, and they take all five votes. Second, counting: in the grouped split a resume with many copies is tested
many times, so one hard resume costs many points. In the unique split it counts once. Voting cannot be the only reason,
because the SVM shows the same pattern and has no votes. The scores also vary a lot from run to run.

**7. Why is accuracy lower for test resumes without a copy? Is that the effect of leakage?**
Only partly, and on classic there are too few such tests to say anything. Resumes with copies can also be easier, for example because they come from a typical template. That is why
the main result is random against grouped, and this is only a second check.

**8. Why Jaccard on groups of 5 words, and not on single words?**
Two Java resumes share many single words. They share few groups of 5 words in the same order, unless text was copied.

**9. Why the limit 0.8?**
It was fixed before the experiment. I also counted with 0.7 and 0.9. On classic nothing changes, because after cleaning all its copies are
exact. On atlas the share of resumes with a copy changes a little (see the README table). I ran the models only with 0.8.

**10. Why LSH, if the dataset is small enough for brute force?**
Brute force over all pairs would be possible here, but slow: almost 90 million comparisons. The cost grows with the square
of the number of resumes. LSH looks only at pairs in the same bucket, so it also works for much bigger data.

**11. How do you know that LSH does not miss copies?**
I compared 500 random texts with all different texts of the dataset by brute force. This is a sample, so it does not prove that there is
no missed pair anywhere. In theory, a pair at 0.8 is found with a chance of 99.995%.

**12. What is the connection to databases?**
Finding copies is a similarity join, also called entity resolution or deduplication. LSH works like an index: it gives
candidates fast, and then an exact check filters them. The groups are the connected components of a graph.

**13. Union-find can join resumes that are not similar to each other. Is that a problem?**
Yes, chains can happen: A is close to B, and B is close to C, but A and C are less close. For a fair test this is the safe
side, because a group that is too big never causes leakage.

**14. Could there still be leakage in the grouped split?**
Yes. Resumes written from the same template can be below 0.8 and still share many sentences. One changed word in a resume
with fewer than 49 words can also be enough to go below the limit. So the real effect may be larger than what I measured.

**15. How do you make sure that TF-IDF does not see the test data?**
`run_fold` creates a new vectorizer and calls `fit_transform` only on training rows. A test puts a word only into the test
fold and checks that it is not in the vocabulary.

**16. Why no p-value or confidence interval?**
The 15 runs use the same resumes again and again. A normal t-test needs independent runs, so its p-value would be too
small. I show the mean, the standard deviation and the difference for each seed.

**17. Why no BERT or another language model?**
The question is about the test method, not about the best model. Simple models run on a laptop, and I can explain them. I
cannot say how large the effect is for BERT, because I did not measure it.

**18. Can you compare your numbers with the ResumeAtlas paper?**
No. The authors used a different split and different cleaning. I show their numbers only for context.

**19. Is the web page a good way to choose people for a job?**
No. It compares words. It does not know if a person is good at the job, and there is no data about who was hired. The
training data can also contain unfair patterns. The page says that it is a demo.

**20. What is weak about your work?**
- It has only two datasets, and classic has very few different resumes.
- Many atlas texts come from resume example websites, so they may not look like real resumes.
- Some labels are wrong: the same resume can have two categories. I counted them but did not correct them.
- All models are simple, and I did not tune them.
- Similar templates below the limit are not found, so some leakage can remain.
- The PDF and DOCX check uses a very simple layout, so it says little about real files.
