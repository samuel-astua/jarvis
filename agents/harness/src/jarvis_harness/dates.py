"""Finds dates in what the user says, in English, Spanish and Portuguese."""

import re
from calendar import monthrange
from collections.abc import Iterator
from datetime import date, timedelta

from jarvis_harness.words import fold

_MONTHS = (
    "january enero janeiro",
    "february febrero fevereiro",
    "march marzo marco",
    "april abril",
    "may mayo maio",
    "june junio junho",
    "july julio julho",
    "august agosto",
    "september septiembre setembro",
    "october octubre outubro",
    "november noviembre novembro",
    "december diciembre dezembro",
)
_MONTH = {word: number for number, words in enumerate(_MONTHS, 1) for word in words.split()}
_DAYS = (
    "monday lunes segunda",
    "tuesday martes terca",
    "wednesday miercoles quarta",
    "thursday jueves quinta",
    "friday viernes sexta",
    "saturday sabado",
    "sunday domingo",
)
_DAY = {word: number for number, words in enumerate(_DAYS) for word in words.split()}

_NAMES = "|".join(_MONTH)
_YEAR = r"(?:,?\s+(?:de\s+|del\s+)?(?P<year>\d{4}))?"
_PATTERNS = [
    re.compile(p)
    for p in (
        r"\b(?P<year>\d{4})-(?P<number>\d\d)-(?P<day>\d\d)\b",
        rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th|o)?\s+(?:de\s+|of\s+)?(?P<month>{_NAMES})\b{_YEAR}",
        rf"\b(?P<month>{_NAMES})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b{_YEAR}",
        # A month alone needs a word before it: "may" and "march" have other meanings.
        rf"\b(?:in|until|till|by|en|hasta|em|ate)\s+(?P<month>{_NAMES})\b{_YEAR}",
        rf"\b(?:until|till|hasta|ate)\s+(?:el\s+|a\s+|o\s+)?(?P<weekday>{'|'.join(_DAY)})\b",
    )
]
_UNTIL = re.compile(r"\b(until|till|hasta|ate)\s+(?:the\s+|el\s+|a\s+|o\s+|ao\s+)?(?:dia\s+)?$")


def find_end(text: str, today: date) -> date | None:
    """Return the date after "until", for example "until 10 February"."""
    folded = fold(text)
    for match, day in _dates(folded, today):
        starts_with_until = re.match(r"until|till|hasta|ate", match.group())
        if starts_with_until or _UNTIL.search(folded[: match.start()]):
            return day
    return None


def find_last_date(text: str, today: date) -> date | None:
    """Return the last date in a text that is not over yet."""
    return max((day for _, day in _dates(fold(text), today)), default=None)


def _dates(folded: str, today: date) -> Iterator[tuple[re.Match[str], date]]:
    for pattern in _PATTERNS:
        for match in pattern.finditer(folded):
            day = _date(match.groupdict(), today)
            if day and day >= today:
                yield match, day


def _date(parts: dict[str, str | None], today: date) -> date | None:
    if weekday := parts.get("weekday"):
        return today + timedelta(days=(_DAY[weekday] - today.weekday()) % 7)
    month = _MONTH[name] if (name := parts.get("month")) else int(parts.get("number") or 0)
    written = parts.get("year")
    year = int(written) if written else today.year
    try:
        found = _day_of(year, month, parts.get("day"))
        # Without a year, people mean the next one that comes.
        return found if written or found >= today else _day_of(year + 1, month, parts.get("day"))
    except ValueError:
        return None  # For example 31 February.


def _day_of(year: int, month: int, day: str | None) -> date:
    return date(year, month, int(day) if day else monthrange(year, month)[1])
