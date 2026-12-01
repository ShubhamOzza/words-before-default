import pytest

from wbd.data.pii import mask


@pytest.mark.parametrize("text, must_not_contain, tag", [
    ("email me at john.doe@gmail.com please", "john.doe@gmail.com", "[EMAIL]"),
    ("call (312) 555-0199 after 5", "555-0199", "[PHONE]"),
    ("my cell is 312.555.0199", "555.0199", "[PHONE]"),
    ("SSN 123-45-6789 on file", "123-45-6789", "[SSN]"),
    ("card 4111 1111 1111 1111 was charged", "4111 1111", "[CARD]"),
    ("my loan number is 88231945 and", "88231945", "[ACCOUNT]"),
    ("Account #: 004512339 closed", "004512339", "[ACCOUNT]"),
    ("I live at 1234 North Oak Street now", "1234 North Oak Street", "[ADDRESS]"),
    ("Hello, my name is Maria Lopez and I", "Maria Lopez", "[NAME]"),
    ("I spoke with Mr. Johnson yesterday", "Johnson", "[NAME]"),
    ("see www.example.com/pay for details", "example.com", "[URL]"),
    ("zip 60614-2231", "60614-2231", "[ZIP]"),
    ("Suite 309, Orlando, FL 32835. Thanks", "32835", "[ZIP]"),
    ("My name is Peter A. Glavin and I", "Glavin", "[NAME]"),
    ("Dear Julia, thank you for", "Julia", "[NAME]"),
    ("Thanks, Amanda & Liam O'Neill", "O'Neill", "[NAME]"),
])
def test_masks_pii(text, must_not_contain, tag):
    out = mask(text)
    assert must_not_contain not in out
    assert tag in out


@pytest.mark.parametrize("text, keep", [
    ("I lost my job and owe $1,250.00 by 03/15/2023", "$1,250.00"),
    ("I lost my job and owe $1,250.00 by 03/15/2023", "03/15/2023"),
    ("I get paid every 2 weeks and have 3 kids", "every 2 weeks"),
    ("I am unemployed since March", "I am unemployed"),
    ("the interest rate was 199% APR on a $500 loan", "199% APR"),
    ("I paid 450 last month", "450"),
    ("to buy a 2008 Harley Davidson Road King", "Road King"),
    ("Fixing our 2005 Street Glide", "Street Glide"),
    ("Dear Investors, I need this loan", "Dear Investors"),
    ("Hi there, I am applying", "Hi there"),
])
def test_keeps_hardship_signal(text, keep):
    assert keep in mask(text)


def test_cfpb_redactions_normalised():
    out = mask("On XX/XX/XXXX I called XXXX XXXX and paid {$200.00}")
    assert "XXXX" not in out
    assert "[REDACTED]" in out


def test_counts_and_empty():
    out, counts = mask("mail a@b.com or c@d.org", return_counts=True)
    assert counts["EMAIL"] == 2
    assert mask(None) == "" and mask("") == ""
