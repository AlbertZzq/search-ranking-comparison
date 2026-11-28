"""The same small, explicit English stop list is used by both rankers."""
import re

STOP_WORDS = set("""
a an and are as at be been being by can could did do does for from had has have
he her hers him his how i if in into is it its may me more most my no not of on
or our ours she should so some such than that the their theirs them then there
these they this those through to under up was we were what when where which who
why will with would you your yours
""".split())

def preprocess(text: str) -> list[str]:
    """Lowercase, split on non-alphanumeric punctuation, and remove stop words."""
    return [word for word in re.findall(r"[a-z0-9]+", text.lower())
            if word not in STOP_WORDS]
