import pytest

from resume_check.text import clean, mask


def test_clean_masks_email_phone_and_link():
    text = "Mail ana.lee@example.org or call +49 (170) 555-0199 see https://example.org/ana and www.ana.example"
    assert clean(text) == "mail or call see and"


@pytest.mark.parametrize("phone", ["0300 1234567", "+1-202-555-0143", "9876543210", "(030) 555 01 99 88"])
def test_mask_removes_common_phone_formats(phone):
    assert mask(f"Call {phone} today").split() == ["Call", "today"]


def test_clean_masks_links_without_a_scheme():
    assert clean("Profile linkedin.com/in/ana-lee and github.com/ana") == "profile and"


def test_clean_keeps_technology_names_with_a_dot():
    assert clean("ASP.NET/C#/SQL, VB.NET and Socket.io") == "asp net c# sql vb net and socket io"


def test_clean_keeps_year_ranges():
    assert clean("Developer 2015 - 2019") == "developer 2015 2019"


def test_clean_keeps_cplusplus_and_csharp():
    assert clean("C++, C# / Java") == "c++ c# java"


def test_clean_joins_spaces_and_lowers_case():
    assert clean("  Data\n\n ENGINEER\t(Senior)_x ") == "data engineer senior x"


def test_mask_keeps_case_and_punctuation():
    assert mask("Ana Lee, Data Engineer.") == "Ana Lee, Data Engineer."


@pytest.mark.parametrize("address", ["analeegmailcom", "wwwanaleecom", "httpslinkedincominanalee", "githubcomanalee"])
def test_clean_masks_addresses_that_lost_their_punctuation(address):
    assert clean(f"write {address} now") == "write now"


@pytest.mark.parametrize("word", ["telecom", "intercom", "broadcom", "https", "httpservlet"])
def test_clean_keeps_normal_words_that_look_like_addresses(word):
    assert clean(word) == word
