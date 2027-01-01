from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

# The default pattern would turn "c++" and "c#" into "c" and then drop it.
WORD = r"\S\S+"

MODEL_LABELS = {
    "most_common": "Most common category",
    "naive_bayes": "Naive Bayes",
    "knn": "KNN (k=5)",
    "linear_svm": "Linear SVM",
}


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=50000, token_pattern=WORD)


def make_models() -> dict:
    return {
        "most_common": DummyClassifier(strategy="most_frequent"),
        "naive_bayes": MultinomialNB(),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "linear_svm": LinearSVC(random_state=0),
    }
