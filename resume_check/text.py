import re

EMAIL = re.compile(r"\S+@\S+")
# No ".net" or ".io" here, because ASP.NET and Socket.io are not links.
LINK = re.compile(r"(?:https?://|www\.)\S+|\b(?:[\w-]+\.)+(?:com|org|edu)\b(?:/\S*)?", re.IGNORECASE)
# The atlas dataset has no punctuation: ana@mail.com is stored as anamailcom.
SQUASHED_ADDRESS = re.compile(
    r"\b(?:\w{6,}com|(?:https?|www)\w*com\w*|\w*(?:linkedin|github)com\w*)\b", re.IGNORECASE
)
# At least 9 digits, so that "2015 - 2019" stays.
PHONE = re.compile(r"[+(]*\d(?:[\s().-]{0,3}\d){8,}")
NOT_A_WORD = re.compile(r"[^\w+#]|_")

MIN_WORDS = 30


def mask(text: str) -> str:
    for pattern in (EMAIL, LINK, SQUASHED_ADDRESS, PHONE):
        text = pattern.sub(" ", text)
    return text


def clean(text: str) -> str:
    return " ".join(NOT_A_WORD.sub(" ", mask(text).lower()).split())
