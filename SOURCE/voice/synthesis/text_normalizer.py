from __future__ import annotations

import re

from voice.english_numbers import num2words
from voice.pronunciation_tables import _ACRONYM_INITIALISMS, _ACRONYM_WORDS, _BRAND_PRONUNCIATIONS
from voice.speech_language import BASE, FRENCH, MANDARIN, PORTUGUESE, SPANISH, speech_spans

from core.logging_config import get_logger

logger = get_logger(__name__)

_CODE_BLOCK_RE = re.compile(r"(```|~~~).*?(?:\1|$)", flags=re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_HEADER_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
_BLOCKQUOTE_RE = re.compile(r"(?m)^\s*>\s?")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.+?)\s*$")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)[^)]*\)", flags=re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s<>)\]]+", flags=re.IGNORECASE)
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
_NON_ENGLISH_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[。！？।])\s*|(?<=[.!?])\s+")

# ---------------------------------------------------------------------------
# Currency: $25 → "twenty-five dollars", $15.99 → "fifteen dollars and ninety-nine cents"
# Must run BEFORE the generic standalone number regex.
# ---------------------------------------------------------------------------
_CURRENCY_RE = re.compile(r"([$€£¥₹])\s?(\d{1,}(?:,\d{3})*)(?:\.(\d+))?")
# symbol: singular, plural, minor unit singular and plural (None: no minor unit).
_CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "¥": ("yen", "yen", None, None),
    "₹": ("rupee", "rupees", "paisa", "paise"),
}
# $1.2 million, €5k, $3B: the amount is the whole number and the unit comes last.
_CURRENCY_SCALE_RE = re.compile(
    r"([$€£¥₹])\s?(\d[\d,]*(?:\.\d+)?)\s?(thousand|million|billion|trillion|[kKmMbB](?![\w]))",
)
_SCALE_WORDS = {"k": "thousand", "m": "million", "b": "billion"}

# ---------------------------------------------------------------------------
# Phone numbers: 555-123-4567 → digit-by-digit with commas for pauses
# Matches common US formats: 555-123-4567, (555) 123-4567, 555.123.4567
# ---------------------------------------------------------------------------
_PHONE_RE = re.compile(
    r"(?<!\d)"  # not preceded by digit
    r"(?:\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4})"  # 10 digits with separators
    r"(?!\d)"  # not followed by digit
)
# Local numbers without an area code: 555-0142. A plain space needs a word that says it is a phone number.
_LOCAL_PHONE_RE = re.compile(
    r"(?<![\w$£€¥₹.,/\-])(\d{3})(?:-|(?<=\bnumber is \d{3}) |(?<=\bcall \d{3}) )(\d{4})(?![\w/%\-]|[.,]\d)",
    re.IGNORECASE,
)
# Codes people write down one digit at a time: "confirmation number 48219", "zip code 53202", "HBR-4817".
_CODE_NUMBER_RE = re.compile(
    r"\b((?:(?:confirmation|reference|order|booking|reservation|account|member|case|ticket|tracking|policy|claim|"
    r"flight|phone|callback)\s+(?:number|code)|(?:zip|postal|gate|door|access)\s+code|extension|room|suite)"
    r"(?:\s+is|:)?\s+(?:[A-Z]{1,4}-?)?)(\d{3,})(?![\w/%:\-]|[.,]\d)",
    re.IGNORECASE,
)
_LETTER_CODE_RE = re.compile(r"\b([A-Z]{2,5})-(?!(?:19|20)\d\d\b)(\d{3,})(?![\w/%:\-]|[.,]\d)")
_DIGIT_NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

# ---------------------------------------------------------------------------
# Percentages: 15% → "fifteen percent"
# ---------------------------------------------------------------------------
_PERCENT_RE = re.compile(r"\b(\d+(?:\.\d+)?)%")
# Degrees: 68°F → "68 degrees Fahrenheit" (the number is spoken by the passes below).
_DEGREE_RE = re.compile(r"\s*°(?:\s*([FC])(?:ahrenheit|elsius)?(?![A-Za-z]))?")
_DEGREE_UNITS = {"F": " Fahrenheit", "C": " Celsius"}
_DEGREE_WORDS = {"en": " degrees", "es": " grados"}
_DEGREE_SINGULAR = {"en": " degree", "es": " grado"}
_DEGREE_ONE_RE = re.compile(r"(?<![\d.,])[-−+]?1$")

# ---------------------------------------------------------------------------
# Times: 2:30 PM → "two thirty PM", 10:05 → "ten oh five"
# ---------------------------------------------------------------------------
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?:\s*(AM|PM|am|pm|a\.m\.|p\.m\.))?\b")

# 5pm, 11 a.m. (the spaced form of a plain number also reads through here).
_HOUR_RE = re.compile(r"\b(\d{1,2})\s?(am|pm|AM|PM|a\.m\.|p\.m\.)(?![\w])")

_ORDINAL_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
# Isolated markdown symbols that survive emphasis/header/bullet cleanup.
# Matches *, #, or _ that are NOT adjacent to a word character on either side
# (e.g. "type * here" or "-- # --"), leaving compound tokens like
# "C*" or "file_name" untouched.
_ISOLATED_SYMBOL_RE = re.compile(r"(?<!\w)[*#_](?!\w)")
# Calendar years need their own spoken forms before generic number conversion:
# 1901-1999 use "nineteen oh one"/"nineteen ninety-nine"; 2000-2009 stay "two thousand ...".
# A counted amount (1999 kilometers, 2000 dollars) is a number, not a year.
_YEAR_RE = re.compile(
    r"\b(19|20)\d{2}\b(?!\s+(?:kilometers?|miles?|meters?|feet|pounds?|kilograms?|grams?|dollars?|euros?|"
    r"people|calories|steps|words|items|times|points|users|songs|tracks))"
)
_PARENTHETICAL_RE = re.compile(r"\s*\(([^()]{3,80})\)\s*")
_STRONG_CONJUNCTION_RE = re.compile(r"(?<![,;:])\s+(but|so|because)\s+", flags=re.IGNORECASE)
_AND_CLAUSE_RE = re.compile(
    r"(?<![,;:])\s+and\s+(?=(?:I|you|we|they|he|she|it|there|that|this)\b)",
    flags=re.IGNORECASE,
)
_TRAILING_HEDGE_RE = re.compile(
    r"^(?P<prefix>.*?)(?P<comma>,?\s*)(?P<phrase>you know|I think)[.!?]?$", flags=re.IGNORECASE
)
# Number-to-words conversion for standalone integers (e.g. 1000 -> "one thousand").
# Only matches bare digit sequences bounded by non-word characters so tokens like
# "mp3", "16kHz", or already-converted ordinals ("2nd") are left untouched.
_STANDALONE_NUMBER_RE = re.compile(r"\b(\d+)\b")
# Plain decimal tokens are isolated before phone/year/integer substitutions.
# Complete-token boundaries exclude currency, percentages, identifiers, dotted
# phone/IP/version strings and path fragments; those retain their existing path.
_DECIMAL_RE = re.compile(
    r"(?<![\w.$£€¥₹₩₽₿¢,@#+\-−/\\:])(?P<sign>[+\-−]?)(?P<whole>[0-9]*)\.(?P<fraction>[0-9]+)"
    r"(?![\w%$£€¥₹₩₽₿¢@#/\\:+\-−]|\.[\w]|,[0-9])"
)

# Thousands written with commas: 1,234 and 1,234.5 are one number, not three.
_GROUPED_NUMBER_RE = re.compile(
    r"(?<![\w.,$£€¥₹])(?P<sign>[-−+]?)(?P<int>[1-9]\d{0,2}(?:,\d{3})+)(?:\.(?P<fraction>\d+))?(?P<percent>%)?"
    r"(?![\w]|,\d|\.\d)"
)
# A minus sign in front of a number, not a hyphen inside a word, range or date.
_MINUS_RE = re.compile(r"(?:(?<=^)|(?<=[\s(]))[-−](?=\d)")
_NUMBER_SIGN_RE = re.compile(r"(?<![\w&])#(?=\d+(?![\d.]))")

# Units after a number. Case matters: mg and MG, m and M are different things.
_UNITS = {
    "km": ("kilometer", "kilometers"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"),
    "lb": ("pound", "pounds"),
    "lbs": ("pound", "pounds"),
    "oz": ("ounce", "ounces"),
    "ft": ("foot", "feet"),
    "yd": ("yard", "yards"),
    "mi": ("mile", "miles"),
    "mph": ("mile per hour", "miles per hour"),
    "kph": ("kilometer per hour", "kilometers per hour"),
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "ml": ("milliliter", "milliliters"),
    "mL": ("milliliter", "milliliters"),
    "KB": ("kilobyte", "kilobytes"),
    "kB": ("kilobyte", "kilobytes"),
    "MB": ("megabyte", "megabytes"),
    "GB": ("gigabyte", "gigabytes"),
    "TB": ("terabyte", "terabytes"),
    "Hz": ("hertz", "hertz"),
    "kHz": ("kilohertz", "kilohertz"),
    "MHz": ("megahertz", "megahertz"),
    "GHz": ("gigahertz", "gigahertz"),
    "kW": ("kilowatt", "kilowatts"),
    "kWh": ("kilowatt hour", "kilowatt hours"),
    "hr": ("hour", "hours"),
    "hrs": ("hour", "hours"),
    "min": ("minute", "minutes"),
    "mins": ("minute", "minutes"),
    "sec": ("second", "seconds"),
    "secs": ("second", "seconds"),
    "ms": ("millisecond", "milliseconds"),
    "USD": ("US dollar", "US dollars"),
    "EUR": ("euro", "euros"),
    "GBP": ("pound", "pounds"),
}
# One-letter units only with a space: 5 m is meters, while 5m may be five million.
_SPACED_UNITS = {
    "m": ("meter", "meters"),
    "g": ("gram", "grams"),
    "L": ("liter", "liters"),
    "W": ("watt", "watts"),
    "V": ("volt", "volts"),
}
_AMOUNT = r"(?<![\w.,$£€¥₹])(?P<number>\d[\d,]*(?:\.\d+)?)"
_UNIT_RE = re.compile(
    _AMOUNT
    + r"(?:\s?(?P<unit>"
    + "|".join(re.escape(unit) for unit in sorted(_UNITS, key=len, reverse=True))
    + r")|\s(?P<spaced>"
    + "|".join(_SPACED_UNITS)
    + r"))(?![\w/])"
)
# Lower-case letters joined to digits (mp3, h264): the pronunciation route has
# no reading for the mixed token, so it would be dropped from the sentence.
_LETTERS_DIGITS_RE = re.compile(r"(?<![\w.])([a-z]{1,3})(\d+)(?![\w.])")
_FRACTIONS = {
    "1/2": "one half",
    "1/3": "one third",
    "2/3": "two thirds",
    "1/4": "one quarter",
    "3/4": "three quarters",
    "24/7": "twenty four seven",
    "½": "one half",
    "⅓": "one third",
    "⅔": "two thirds",
    "¼": "one quarter",
    "¾": "three quarters",
}
_FRACTION_RE = re.compile(r"(?<![\w/.])(1/2|1/3|2/3|1/4|3/4|24/7)(?![\w/])|[½⅓⅔¼¾]")
# 5-10 minutes reads as a range. Only before a counted word: "won 3-2" stays a score.
_RANGE_RE = re.compile(
    r"(?<![\w.,/\-])(\d+(?:\.\d+)?)\s?[-–]\s?(\d+(?:\.\d+)?)"
    r"(?=\s?(?:%|°|percent|seconds?|minutes?|hours?|days?|weeks?|months?|years?|degrees?|people|miles?|km|"
    r"kilometers?|dollars?|times?|items?)\b|\s?%|\s?°)"
)

# Sums read aloud: 2 + 2 = 4. Only between numbers; "=" has no reading at all.
_ARITHMETIC_RE = re.compile(r"(?<=\d)\s*([+×÷=*])\s*(?=[-−]?\d)|(?<=\d)\s+([x\-−/])\s+(?=\d)")
_ARITHMETIC_WORDS = {
    "+": " plus ",
    "×": " times ",
    "*": " times ",
    "x": " times ",
    "÷": " divided by ",
    "/": " divided by ",
    "=": " equals ",
    "-": " minus ",
    "−": " minus ",
}
# Versions and addresses: 1.0.5 is not three numbers run together.
_DOTTED_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+){2,3}(?![\w]|\.\d)")

_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_MONTH_ABBREVIATIONS = {
    **{month[:3]: month for month in _MONTHS if month != "May"},
    "Sept": "September",
}
_MONTH_PATTERN = "|".join(_MONTHS)
_MONTH_OR_SHORT = "|".join((*_MONTHS, *sorted(_MONTH_ABBREVIATIONS, key=len, reverse=True)))
_ISO_DATE_RE = re.compile(r"(?<![\w\-/])(\d{4})-(\d{2})-(\d{2})(?![\w\-/])")
_SLASH_DATE_RE = re.compile(r"(?<![\w\-/.])(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?![\w\-/])")
_MONTH_DAY_RE = re.compile(
    r"\b(" + _MONTH_OR_SHORT + r")\b\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?!:|\.\d|\s?%)(?:,?\s+(\d{4})\b)?"
)
_DAY_MONTH_RE = re.compile(
    r"\b(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MONTH_PATTERN + r")\b(?:,?\s+(\d{4})\b)?"
)
_MONTH_YEAR_RE = re.compile(
    r"\b(" + "|".join(sorted(_MONTH_ABBREVIATIONS, key=len, reverse=True)) + r")\b\.?\s+(\d{4})\b"
)

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
# How much of a reply is spoken (services/llm/answer_stream.py uses the same
# budget for live speech). A reply inside it is spoken whole, in one go; a longer
# one stops at the budget and the rest stays on screen. About 45 seconds.
_MAX_SPOKEN_CHARS = 800
_SUMMARY_CHARS = _MAX_SPOKEN_CHARS
_MAX_SPOKEN_SENTENCES = 10
_SUMMARY_SUFFIX = "I'll send the full details in chat."

# Initialisms: spell each letter or digit-like suffix as a spoken token.

# Word-style acronyms: common lexicalized pronunciations, not letter-by-letter.
_ACRONYM_PRONUNCIATIONS = {**_ACRONYM_INITIALISMS, **_ACRONYM_WORDS}


def has_pending_decimal_point(text: str) -> bool:
    """Keep an ambiguous streaming decimal point until its next character.

    Existing numeric/currency prefixes remain conservative. Leading-dot forms
    use the exact accepted decimal grammar, including all supported signs and
    token boundaries, rather than maintaining a second partial grammar.
    """
    if not text.endswith("."):
        return False
    if text[-2:-1].isdigit():
        return True
    candidate = text + "0"
    return any(match.end() == len(candidate) for match in _DECIMAL_RE.finditer(candidate))


def _literal_dict_re(keys: object, *, flags: int = 0) -> re.Pattern[str]:
    ordered = sorted((str(key) for key in keys), key=len, reverse=True)
    return re.compile(r"(?<!\w)(" + "|".join(re.escape(key) for key in ordered) + r")(?!\w)", flags=flags)


_ACRONYM_RE = _literal_dict_re(_ACRONYM_PRONUNCIATIONS)
_BRAND_RE = _literal_dict_re(_BRAND_PRONUNCIATIONS, flags=re.IGNORECASE)


def _apply_literal_dictionary(
    text: str,
    replacements: dict[str, str],
    pattern: re.Pattern[str],
    *,
    ignore_case: bool = False,
) -> str:
    lookup = {key.lower(): value for key, value in replacements.items()} if ignore_case else replacements

    def replace(match: re.Match[str]) -> str:
        matched = match.group(0)
        key = matched.lower() if ignore_case else matched
        return lookup.get(key, matched)

    return pattern.sub(replace, text)


def _get_runtime_config(config: object | None) -> object | None:
    if config is not None:
        return config
    try:
        from config.settings import settings as runtime_settings

        return runtime_settings
    except Exception:
        return None


def _clean_pronunciation_overrides(config: object | None) -> dict[str, str]:
    raw = getattr(config, "tts_pronunciation_overrides", {}) if config is not None else {}
    if not isinstance(raw, dict):
        return {}

    cleaned: dict[str, str] = {}
    for key, value in raw.items():
        source = str(key).strip()
        replacement = str(value).strip()
        if source and replacement:
            cleaned[source] = replacement
    return cleaned


def _apply_pronunciation_overrides(text: str, config: object | None) -> str:
    overrides = _clean_pronunciation_overrides(config)
    if not overrides:
        return text
    pattern = _literal_dict_re(overrides, flags=re.IGNORECASE)
    return _apply_literal_dictionary(text, overrides, pattern, ignore_case=True)


def _replace_parenthetical(match: re.Match[str]) -> str:
    body = match.group(1).strip()
    if body.lower() == "link sent in chat":
        return match.group(0)
    return " — %s — " % body


def _replace_trailing_hedge(match: re.Match[str]) -> str:
    prefix = match.group("prefix").rstrip()
    phrase = match.group("phrase")
    if not prefix:
        return "%s…" % phrase
    if prefix.endswith((",", ";", ":", "—")):
        return "%s %s…" % (prefix, phrase)
    return "%s, %s…" % (prefix, phrase)


def _apply_prosody_hints(text: str, *, english: bool = True) -> str:
    result = _PARENTHETICAL_RE.sub(_replace_parenthetical, text)
    if not english:
        return result
    result = _STRONG_CONJUNCTION_RE.sub(r", \1 ", result)
    result = _AND_CLAUSE_RE.sub(", and ", result)
    return _TRAILING_HEDGE_RE.sub(_replace_trailing_hedge, result)


def _clean_num2words_output(words: object) -> str:
    # Keep the hyphen in compound tens (thirty-four), as ordinals and years
    # already do. Without it the pronunciation route reads "thirty" and "four"
    # as two stressed words, so 1,234.5 was heard as "one thousand two hundred
    # thirty... four point five" (laptop report, build 10).
    return str(words).replace(",", "").replace(" and ", " ")


def _clean_num2words_ordinal_output(words: object) -> str:
    return str(words).replace(",", "").replace(" and ", " ")


def _number_to_words(n: int) -> str:
    """Convert a non-negative integer to English words using num2words."""
    if n < 0:
        return str(n)
    try:
        words = num2words(n, lang="en")
    except (NotImplementedError, OverflowError, TypeError, ValueError):
        return str(n)
    return _clean_num2words_output(words)


def _two_digit_year_words(n: int) -> str:
    if n == 0:
        return "hundred"
    if n < 10:
        return "oh %s" % _ONES[n]
    if n < 20:
        return _ONES[n]
    tens = _TENS[n // 10]
    ones = _ONES[n % 10] if n % 10 else ""
    return tens + ("-" + ones if ones else "")


def _replace_year(match: re.Match[str]) -> str:
    try:
        return _year_words(int(match.group(0)))
    except (ValueError, IndexError):
        return match.group(0)


def _year_words(year: int) -> str:
    century = year // 100
    last_two = year % 100

    if century == 19:
        if last_two == 0:
            return "nineteen hundred"
        return "nineteen %s" % _two_digit_year_words(last_two)

    if year == 2000:
        return "two thousand"
    if 2001 <= year <= 2009:
        return "two thousand %s" % _ONES[last_two]
    return "twenty %s" % _two_digit_year_words(last_two)


def _replace_number(match: re.Match[str]) -> str:
    try:
        return _number_to_words(int(match.group(0)))
    except (ValueError, IndexError):
        return match.group(0)


def _replace_decimal(match: re.Match[str]) -> str:
    """Speak an exact decimal without float/context rounding or dropped zeros."""
    raw = match.group(0)
    # Keep unsupported tokens whole; never let a later pattern rewrite only
    # their fraction, mistake it for a phone number, or erase precision.
    if len(raw) > 128:
        return raw
    try:
        whole = _clean_num2words_output(num2words(match.group("whole") or "0", lang="en"))
    except (NotImplementedError, OverflowError, TypeError, ValueError):
        return raw
    sign = match.group("sign")
    prefix = "minus " if sign in {"-", "−"} else "plus " if sign == "+" else ""
    fraction = " ".join(_DIGIT_NAMES[int(digit)] for digit in match.group("fraction"))
    return prefix + whole + " point " + fraction


def _ordinal_words(number: int) -> str:
    return _clean_num2words_ordinal_output(num2words(number, to="ordinal", lang="en"))


def _date_words(year: int | None, month: int, day: int) -> str | None:
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return None
    spoken = "%s %s" % (_MONTHS[month - 1], _ordinal_words(day))
    if year is None:
        return spoken
    if 1900 <= year <= 2099:
        return "%s, %s" % (spoken, _year_words(year))
    return "%s, %s" % (spoken, _number_to_words(year))


def _normalize_dates(text: str) -> str:
    def iso(match: re.Match[str]) -> str:
        return _date_words(int(match.group(1)), int(match.group(2)), int(match.group(3))) or match.group(0)

    def slash(match: re.Match[str]) -> str:
        year = int(match.group(3))
        return _date_words(year + 2000 if year < 100 else year, int(match.group(1)), int(match.group(2))) or (
            match.group(0)
        )

    def month_day(match: re.Match[str]) -> str:
        month = _MONTH_ABBREVIATIONS.get(match.group(1), match.group(1))
        year = int(match.group(3)) if match.group(3) else None
        return _date_words(year, _MONTHS.index(month) + 1, int(match.group(2))) or match.group(0)

    def day_month(match: re.Match[str]) -> str:
        day = int(match.group(1))
        if not 1 <= day <= 31:
            return match.group(0)
        spoken = "the %s of %s" % (_ordinal_words(day), match.group(2))
        if match.group(3):
            spoken += ", " + _year_words(int(match.group(3)))
        return spoken

    def month_year(match: re.Match[str]) -> str:
        return "%s %s" % (_MONTH_ABBREVIATIONS[match.group(1)], match.group(2))

    text = _ISO_DATE_RE.sub(iso, text)
    text = _SLASH_DATE_RE.sub(slash, text)
    text = _MONTH_DAY_RE.sub(month_day, text)
    text = _DAY_MONTH_RE.sub(day_month, text)
    return _MONTH_YEAR_RE.sub(month_year, text)


def _amount_words(number: str) -> str:
    """An amount as written (commas, one decimal point), spoken as one number."""
    whole, _, fraction = number.replace(",", "").partition(".")
    words = _number_to_words(int(whole or "0"))
    if fraction:
        words += " point " + " ".join(_DIGIT_NAMES[int(digit)] for digit in fraction)
    return words


def _replace_grouped_number(match: re.Match[str]) -> str:
    fraction = match.group("fraction")
    words = _amount_words(match.group("int") + ("." + fraction if fraction else ""))
    sign = match.group("sign")
    prefix = "minus " if sign in {"-", "−"} else "plus " if sign == "+" else ""
    return prefix + words + (" percent" if match.group("percent") else "")


def _replace_unit(match: re.Match[str]) -> str:
    number = match.group("number")
    names = _UNITS[match.group("unit")] if match.group("unit") else _SPACED_UNITS[match.group("spaced")]
    return "%s %s" % (_amount_words(number), names[0] if number == "1" else names[1])


def _replace_scaled_currency(match: re.Match[str]) -> str:
    symbol, amount, scale = match.groups()
    scale = _SCALE_WORDS.get(scale.lower(), scale)
    return "%s %s %s" % (_amount_words(amount), scale, _CURRENCIES[symbol][1])


def _replace_letters_digits(match: re.Match[str]) -> str:
    letters = " ".join(match.group(1).upper())
    return "%s %s" % (letters, _number_to_words(int(match.group(2))))


def _replace_dotted_number(match: re.Match[str]) -> str:
    if _PHONE_RE.fullmatch(match.group(0)):
        return match.group(0)
    return " point ".join(match.group(0).split("."))


def _normalize_measures(text: str) -> str:
    """Forms that must become words before the plain number passes split them apart."""
    text = _normalize_dates(text)
    text = _DOTTED_NUMBER_RE.sub(_replace_dotted_number, text)
    text = _ARITHMETIC_RE.sub(lambda match: _ARITHMETIC_WORDS[match.group(1) or match.group(2)], text)
    text = _MINUS_RE.sub("minus ", text)
    text = _NUMBER_SIGN_RE.sub("number ", text)
    text = _CURRENCY_SCALE_RE.sub(_replace_scaled_currency, text)
    text = _RANGE_RE.sub(r"\1 to \2", text)
    text = _UNIT_RE.sub(_replace_unit, text)
    text = _GROUPED_NUMBER_RE.sub(_replace_grouped_number, text)
    text = _FRACTION_RE.sub(lambda match: _FRACTIONS[match.group(0)], text)
    text = _LETTERS_DIGITS_RE.sub(_replace_letters_digits, text)
    return _HOUR_RE.sub(lambda match: "%s %s" % (match.group(1), match.group(2).upper().replace(".", "")), text)


def _normalize_english_numbers(text: str) -> str:
    def other_numbers(segment: str) -> str:
        # Keep the established priority for all non-decimal numeric contracts.
        segment = _ORDINAL_RE.sub(_replace_ordinal, segment)
        segment = _CURRENCY_RE.sub(_replace_currency, segment)
        segment = _PHONE_RE.sub(_replace_phone, segment)
        segment = _LOCAL_PHONE_RE.sub(lambda m: "%s, %s" % (_spoken_digits(m[1]), _spoken_digits(m[2])), segment)
        segment = _CODE_NUMBER_RE.sub(lambda m: m[1] + _spoken_digits(m[2]), segment)
        segment = _LETTER_CODE_RE.sub(lambda m: "%s, %s" % (m[1], _spoken_digits(m[2])), segment)
        segment = _PERCENT_RE.sub(_replace_percent, segment)
        segment = _TIME_RE.sub(_replace_time, segment)
        segment = _YEAR_RE.sub(_replace_year, segment)
        return _STANDALONE_NUMBER_RE.sub(_replace_number, segment)

    text = _normalize_measures(_expand_degrees(text, "en"))
    parts = []
    cursor = 0
    for decimal in _DECIMAL_RE.finditer(text):
        parts.append(other_numbers(text[cursor : decimal.start()]))
        parts.append(_replace_decimal(decimal))
        cursor = decimal.end()
    parts.append(other_numbers(text[cursor:]))
    return "".join(parts)


def _normalize_english_route_numbers(text: str) -> str:
    """English number rules, leaving any Spanish or Chinese words to their own rules.

    Each span is written for the language that will read it. A Spanish span
    keeps quote marks around it so the engine can still recognise a one-word
    phrase after the sentence's own punctuation is gone.
    """
    spans = speech_spans(text)
    if all(span.language == BASE for span in spans):
        return _normalize_english_numbers(text)
    sentences: list[str] = []
    for sentence in _split_sentences(text, english=False):
        spans = speech_spans(sentence)
        if all(span.language == BASE for span in spans):
            sentences.append(_normalize_english_numbers(sentence))
            continue
        parts: list[str] = []
        for span in spans:
            if span.language == BASE:
                parts.append(_normalize_english_numbers(span.text))
            elif span.language == MANDARIN:
                parts.append(_normalize_mandarin_symbols(span.text))
            else:
                if span.language == SPANISH:
                    spoken = _normalize_spanish_numbers(_expand_degrees(span.text, "es"))
                elif span.language in (FRENCH, PORTUGUESE):
                    spoken = _normalize_romance_numbers(span.text, span.language)
                else:
                    spoken = span.text
                parts.append(spoken if len(spans) == 1 else "“%s”" % spoken)
        joined = " ".join(parts)
        if sentence.rstrip()[-1:] in {".", "!", "?"} and joined.rstrip()[-1:] not in {".", "!", "?"}:
            joined += sentence.rstrip()[-1]
        sentences.append(joined)
    return " ".join(sentences)


def _expand_degrees(text: str, language: str) -> str:
    """Spell the degree sign (and an attached F/C unit) for a locale with a word for it."""

    def replace(match: re.Match[str]) -> str:
        # Exactly one (1°, -1°, not 1.5° or 21°) takes the singular: "one degree", "un grado".
        one = _DEGREE_ONE_RE.search(match.string, 0, match.start())
        word = (_DEGREE_SINGULAR if one else _DEGREE_WORDS)[language]
        return word + _DEGREE_UNITS.get(match.group(1), "")

    return _DEGREE_RE.sub(replace, text)


def _locale_base(language: object | None) -> str:
    value = getattr(language, "value", language)
    return value.strip().lower().replace("_", "-").split("-", 1)[0] if isinstance(value, str) else ""


# ---------------------------------------------------------------------------
# Spanish numbers: the Spanish pronunciation route accepts letters only, so
# digits are spelled here (dependency-free, 0 to 999 999 999).
# ---------------------------------------------------------------------------
_ES_UNITS = (
    "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
    "dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro "
    "veinticinco veintiséis veintisiete veintiocho veintinueve"
).split()
_ES_TENS = ("", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa")
_ES_HUNDREDS = (
    "",
    "ciento",
    "doscientos",
    "trescientos",
    "cuatrocientos",
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
)
_ES_ORDINALS = ("", "primer", "segund", "tercer", "cuart", "quint", "sext", "séptim", "octav", "noven", "décim")
_ES_PHONE_RE = re.compile(r"(?<![\w.,])\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}(?!\d)")
_ES_TIME_RE = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")
_ES_ORDINAL_RE = re.compile(r"\b(10|[1-9])\s?([ºª])(?=(\s+[a-záéíóúñ])?)")
_ES_CURRENCY_RE = re.compile(
    r"(?:\$\s?(?P<usd>\d(?:[\d.,]*\d)?)|€\s?(?P<eur>\d(?:[\d.,]*\d)?)|(?P<eur2>\d(?:[\d.,]*\d)?)\s?€)"
)
# Grouped thousands (1.000 / 1,000 / 21 000) or a decimal (68,5 / 68.5), with an optional percent sign.
_ES_NUMBER_RE = re.compile(
    r"(?<![\w.,])(?P<sign>[-−+](?=\d))?(?P<int>[1-9]\d{0,2}(?:(?P<sep>[., \u00a0\u202f])\d{3})(?:(?P=sep)\d{3})*|\d+)"
    r"(?:[.,](?P<frac>\d+))?(?![\w])(?P<pct>\s?%)?"
)

# A number range (10-20, 10 – 20) reads "diez a veinte"; ISO dates and
# phone-like chains (two or more dashes) are left alone.
_ES_RANGE_RE = re.compile(r"(?<![\w.,\-–])(\d+)\s?[-–]\s?(\d+)(?![\-–]?\d|[.,]\d)")
# English ordinal suffixes leaking into a Spanish reply ("el 21st de octubre")
# read as the plain number, which is how Spanish says dates.
_ES_ENGLISH_ORDINAL_RE = re.compile(r"(?<=\d)(?:st|nd|rd|th)\b", re.IGNORECASE)
_ES_NEXT_WORD_RE = re.compile(r"\s+([a-záéíóúüñ]+)", re.IGNORECASE)
# Grammatical gender of the noun a count precedes, which picks "una"/"un" and
# "-cientas"/"-cientos". A short list of nouns common in assistant replies,
# then the -a/-o ending rule. Unknown words keep the plain "uno" form.
_ES_FEMININE_NOUNS = frozenset(
    "persona personas hora horas mesa mesas canción canciones vez veces semana semanas casa casas "
    "milla millas noche noches calle calles mano manos foto fotos moto motos radio imagen imágenes "
    "parte partes mujer mujeres clase clases llave llaves libra libras pulgada pulgadas tonelada toneladas "
    "red redes flor flores luz luces tarde tardes gente leche nube nubes fuente fuentes".split()
)
_ES_MASCULINE_NOUNS = frozenset(
    "día días grado grados minuto minutos segundo segundos año años kilómetro kilómetros euro euros "
    "dólar dólares mapa mapas problema problemas tema temas programa programas idioma idiomas sistema "
    "sistemas planeta planetas mes meses pie pies mensaje mensajes lugar lugares hombre hombres coche "
    "coches viaje viajes país países nivel niveles hotel hoteles color colores gramo gramos kilogramo "
    "kilogramos kilo kilos metro metros litro litros punto puntos peso pesos paso pasos tranvía".split()
)
# Determiners, pronouns and verb endings that look like -as/-os nouns but are not.
_ES_NOT_NOUNS = frozenset(
    "las los unas unos estas estos esas esos aquellas aquellos otras otros todas todos algunas algunos "
    "muchas muchos pocas pocos nosotras nosotros vosotras vosotros ellas ellos más menos casi solo ambos ambas".split()
)


def _spanish_noun_gender(word: str, count: int) -> str | None:
    """Return "f", "m" or None for the word after a count of ``count``."""
    word = word.lower()
    if word in _ES_FEMININE_NOUNS:
        return "f"
    if word in _ES_MASCULINE_NOUNS:
        return "m"
    if len(word) < 3 or word in _ES_NOT_NOUNS or word.endswith(("mos", "ías", "abas", "aban", "ían")):
        return None
    # One takes a singular noun, anything else a plural one; requiring the
    # matching number keeps verbs ("en 2021 hubo", "llega") out of the rule.
    if count == 1:
        if word.endswith(("ción", "sión", "dad", "tad", "tud")):
            return "f"
        return "f" if word.endswith("a") else "m" if word.endswith("o") else None
    if word.endswith(("ciones", "siones", "dades", "tades", "tudes")):
        return "f"
    return "f" if word.endswith("as") else "m" if word.endswith("os") else None


def _spanish_agree(words: str, gender: str) -> str:
    """Make a spelled count agree with the noun after it: una/un, -cientas."""
    # Only the part below a million agrees; "millón" is itself a masculine noun.
    head, sep, tail = words.rpartition(" millones ") if " millones " in words else words.rpartition(" millón ")
    if gender == "f":
        tail = tail.replace("ientos", "ientas")
        if tail.endswith("uno"):
            tail = tail[:-1] + "a"
    else:
        tail = _spanish_apocope(tail)
    return head + sep + tail


def _spanish_below_thousand(n: int) -> str:
    if n < 30:
        return _ES_UNITS[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return _ES_TENS[tens] + (" y " + _ES_UNITS[unit] if unit else "")
    if n == 100:
        return "cien"
    hundreds, rest = divmod(n, 100)
    return _ES_HUNDREDS[hundreds] + (" " + _spanish_below_thousand(rest) if rest else "")


def _spanish_apocope(words: str) -> str:
    """'uno' shortens to 'un' before mil/millón(es): veintiún mil, ciento un mil."""
    if words.endswith("veintiuno"):
        return words[: -len("veintiuno")] + "veintiún"
    return words[:-1] if words.endswith("uno") else words


def _spanish_number(n: int) -> str:
    if n < 1000:
        return _spanish_below_thousand(n)
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        head = "mil" if thousands == 1 else _spanish_apocope(_spanish_below_thousand(thousands)) + " mil"
        return head + (" " + _spanish_below_thousand(rest) if rest else "")
    millions, rest = divmod(n, 1_000_000)
    head = "un millón" if millions == 1 else _spanish_apocope(_spanish_number(millions)) + " millones"
    return head + (" " + _spanish_number(rest) if rest else "")


def _spanish_digits(digits: str) -> str:
    value = int(digits)
    if value < 1_000_000_000:
        return _spanish_number(value)
    return " ".join(_ES_UNITS[int(digit)] for digit in digits)


def _replace_spanish_number(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group("int"))
    words = _spanish_digits(digits)
    if match.group("frac") is None and not match.group("pct") and len(digits) <= 9:
        following = _ES_NEXT_WORD_RE.match(match.string, match.end())
        gender = following and _spanish_noun_gender(following.group(1), int(digits))
        if gender:
            words = _spanish_agree(words, gender)
            if words.endswith(("millón", "millones")):
                words += " de"  # un millón de personas, but un millón quinientas mil personas
    if match.group("sign"):
        words = ("más " if match.group("sign") == "+" else "menos ") + words
    fraction = match.group("frac")
    if fraction is not None:
        if len(fraction) <= 3 and not fraction.startswith("0"):
            words += " coma " + _spanish_number(int(fraction))
        else:
            words += " coma " + " ".join(_ES_UNITS[int(digit)] for digit in fraction)
    if match.group("pct"):
        words += " por ciento"
    return words


def _replace_spanish_time(match: re.Match[str]) -> str:
    hour, minute = int(match.group(1)), int(match.group(2))
    hour_words = {1: "una", 21: "veintiuna"}.get(hour) or _spanish_number(hour)
    return hour_words + (" y " + _spanish_number(minute) if minute else " en punto")


def _replace_spanish_ordinal(match: re.Match[str]) -> str:
    n, feminine = int(match.group(1)), match.group(2) == "ª"
    if not feminine and n in (1, 3) and match.group(3):
        return _ES_ORDINALS[n]  # primer lugar, tercer día
    return _ES_ORDINALS[n] + ("a" if feminine else "o")


def _replace_spanish_currency(match: re.Match[str]) -> str:
    if match.group("usd"):
        return match.group("usd") + (" dólar" if match.group("usd") == "1" else " dólares")
    amount = match.group("eur") or match.group("eur2")
    return amount + (" euro" if amount == "1" else " euros")


# ---------------------------------------------------------------------------
# Mandarin: the route's own number preparer (cn2an) already reads digits;
# only the symbols around them need words.
# ---------------------------------------------------------------------------
_ZH_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s?%")
_ZH_DEGREE_RE = re.compile(r"\s*°\s*([FC])?(?![A-Za-z])")
_ZH_TIME_RE = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")


def _replace_mandarin_time(match: re.Match[str]) -> str:
    hour, minute = int(match.group(1)), int(match.group(2))
    if not minute:
        return "%d点" % hour
    return "%d点%s%d分" % (hour, "零" if minute < 10 else "", minute)


def _normalize_mandarin_symbols(text: str) -> str:
    text = _ZH_TIME_RE.sub(_replace_mandarin_time, text)
    text = _ZH_PERCENT_RE.sub(r"百分之\1", text)
    return _ZH_DEGREE_RE.sub(lambda match: {"F": "华氏度", "C": "摄氏度"}.get(match.group(1), "度"), text)


def _normalize_spanish_numbers(text: str) -> str:
    text = _ES_TIME_RE.sub(_replace_spanish_time, text)
    text = _ES_PHONE_RE.sub(lambda match: " ".join(_ES_UNITS[int(d)] for d in re.sub(r"\D", "", match.group(0))), text)
    text = _ES_RANGE_RE.sub(r"\1 a \2", text)
    text = _ES_ENGLISH_ORDINAL_RE.sub("", text)
    text = _ES_CURRENCY_RE.sub(_replace_spanish_currency, text)
    text = _ES_ORDINAL_RE.sub(_replace_spanish_ordinal, text)
    text = re.sub(r"\b([13])er\b", lambda match: _ES_ORDINALS[int(match.group(1))], text)
    text = re.sub(r"(?<=\d)\s?[ºª]", "", text)
    return _ES_NUMBER_RE.sub(_replace_spanish_number, text)


# ---------------------------------------------------------------------------
# French and Portuguese numbers: like Spanish, those routes accept letters only.
# They only ever read a phrase inside a reply, so plain counts are enough.
# ---------------------------------------------------------------------------
_FR_UNITS = (
    "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept dix-huit "
    "dix-neuf"
).split()
_FR_TENS = ("", "", "vingt", "trente", "quarante", "cinquante", "soixante")
_PT_UNITS = (
    "zero um dois três quatro cinco seis sete oito nove dez onze doze treze catorze quinze dezesseis dezessete dezoito "
    "dezenove"
).split()
_PT_TENS = ("", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa")
_PT_HUNDREDS = (
    "",
    "cento",
    "duzentos",
    "trezentos",
    "quatrocentos",
    "quinhentos",
    "seiscentos",
    "setecentos",
    "oitocentos",
    "novecentos",
)
_ROMANCE_NUMBER_RE = re.compile(r"(?<![\w.,])(\d{1,9})(?:[.,](\d{1,3}))?(?![\w])(\s?%)?")


def _french_below_hundred(n: int) -> str:
    if n < 20:
        return _FR_UNITS[n]
    if n < 70:
        tens, unit = divmod(n, 10)
        if not unit:
            return _FR_TENS[tens]
        return _FR_TENS[tens] + (" et un" if unit == 1 else " " + _FR_UNITS[unit])
    if n < 80:
        return "soixante " + ("et onze" if n == 71 else _FR_UNITS[n - 60])
    return "quatre vingt" + (" " + _FR_UNITS[n - 80] if n > 80 else "s")


def _french_number(n: int) -> str:
    if n < 100:
        return _french_below_hundred(n)
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        head = "cent" if hundreds == 1 else _FR_UNITS[hundreds] + " cent"
        return head + (" " + _french_below_hundred(rest) if rest else "s" if hundreds > 1 else "")
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        head = "mille" if thousands == 1 else _french_number(thousands).rstrip("s") + " mille"
        return head + (" " + _french_number(rest) if rest else "")
    millions, rest = divmod(n, 1_000_000)
    head = _french_number(millions) + (" million" if millions == 1 else " millions")
    return head + (" " + _french_number(rest) if rest else "")


def _portuguese_below_thousand(n: int) -> str:
    if n < 20:
        return _PT_UNITS[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return _PT_TENS[tens] + (" e " + _PT_UNITS[unit] if unit else "")
    if n == 100:
        return "cem"
    hundreds, rest = divmod(n, 100)
    return _PT_HUNDREDS[hundreds] + (" e " + _portuguese_below_thousand(rest) if rest else "")


def _portuguese_number(n: int) -> str:
    if n < 1000:
        return _portuguese_below_thousand(n)
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        head = "mil" if thousands == 1 else _portuguese_below_thousand(thousands) + " mil"
        joiner = " e " if rest and (rest < 100 or rest % 100 == 0) else " "
        return head + (joiner + _portuguese_below_thousand(rest) if rest else "")
    millions, rest = divmod(n, 1_000_000)
    head = _portuguese_below_thousand(millions) + (" milhão" if millions == 1 else " milhões")
    return head + (" " + _portuguese_number(rest) if rest else "")


def _normalize_romance_numbers(text: str, language: str) -> str:
    french = language == FRENCH
    spell = _french_number if french else _portuguese_number

    def replace(match: re.Match[str]) -> str:
        words = spell(int(match.group(1)))
        if match.group(2):
            words += (" virgule " if french else " vírgula ") + spell(int(match.group(2)))
        if match.group(3):
            words += " pour cent" if french else " por cento"
        return words

    text = re.sub(r"€\s?(\d[\d.,]*)", lambda match: match.group(1) + " euros", text)
    text = re.sub(r"\$\s?(\d[\d.,]*)", lambda match: match.group(1) + (" dollars" if french else " dólares"), text)
    return _ROMANCE_NUMBER_RE.sub(replace, text)


def _replace_currency(match: re.Match[str]) -> str:
    """Convert $25 → 'twenty-five dollars', $15.99 → 'fifteen dollars and ninety-nine cents'."""
    try:
        major, majors, minor, minors = _CURRENCIES[match.group(1)]
        dollars_str = match.group(2).replace(",", "")
        cents_str = match.group(3)
        dollars = int(dollars_str)
        if cents_str and (minor is None or len(cents_str) > 2) and any(digit != "0" for digit in cents_str):
            # Preserve fractional currency beyond cents instead of consuming a
            # two-digit prefix and leaving unrelated digits behind.
            fraction = " ".join(_DIGIT_NAMES[int(digit)] for digit in cents_str)
            return "%s point %s %s" % (_number_to_words(dollars), fraction, majors)
        cents = int(cents_str.ljust(2, "0")) if cents_str else 0

        if dollars == 0 and cents > 0:
            cent_word = minor if cents == 1 else minors
            return "%s %s" % (_number_to_words(cents), cent_word)

        dollar_word = major if dollars == 1 else majors
        result = "%s %s" % (_number_to_words(dollars), dollar_word)

        if cents > 0:
            cent_word = minor if cents == 1 else minors
            result += " and %s %s" % (_number_to_words(cents), cent_word)

        return result
    except (ValueError, IndexError):
        return match.group(0)


def _spoken_digits(digits: str) -> str:
    return " ".join(_DIGIT_NAMES[int(d)] for d in digits)


def _replace_phone(match: re.Match[str]) -> str:
    """Convert phone numbers to digit-by-digit pronunciation with pauses."""
    digits = re.sub(r"[^\d]", "", match.group(0))
    if len(digits) != 10:
        return match.group(0)
    # Group as 3-3-4 with commas for natural pausing
    parts = []
    for group in (digits[:3], digits[3:6], digits[6:]):
        parts.append(" ".join(_DIGIT_NAMES[int(d)] for d in group))
    return ", ".join(parts)


def _replace_percent(match: re.Match[str]) -> str:
    """Convert 15% → 'fifteen percent', 7.5% → 'seven point five percent'."""
    try:
        num_str = match.group(1)
        if "." in num_str:
            whole, frac = num_str.split(".", 1)
            whole_words = _number_to_words(int(whole)) if whole else "zero"
            frac_words = " ".join(_DIGIT_NAMES[int(d)] for d in frac)
            return "%s point %s percent" % (whole_words, frac_words)
        return "%s percent" % _number_to_words(int(num_str))
    except (ValueError, IndexError):
        return match.group(0)


def _replace_time(match: re.Match[str]) -> str:
    """Convert 2:30 PM → 'two thirty PM', 10:05 → 'ten oh five'."""
    try:
        hour = int(match.group(1))
        minute = int(match.group(2))
        ampm = match.group(3) or ""

        hour_word = _number_to_words(hour)
        if minute == 0:
            minute_word = "o'clock"
        elif minute < 10:
            minute_word = "oh %s" % _number_to_words(minute)
        else:
            minute_word = _number_to_words(minute)

        result = "%s %s" % (hour_word, minute_word)
        if ampm:
            result += " %s" % ampm.upper().replace(".", "")
        return result
    except (ValueError, IndexError):
        return match.group(0)


def _replace_markdown_emphasis(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)
    return text


def _replace_markdown_link(match: re.Match[str]) -> str:
    label = _WHITESPACE_RE.sub(" ", match.group(1)).strip()
    if label:
        return "%s (link sent in chat)" % label
    return "(link sent in chat)"


def _replace_markdown_link_neutral(match: re.Match[str]) -> str:
    # Keep the user's label and hide the URL without inventing an English
    # delivery claim. Bare URLs below become a punctuation-only pause.
    return _WHITESPACE_RE.sub(" ", match.group(1)).strip() or "…"


def _is_english_locale(language: object | None) -> bool:
    """Missing locale preserves the historical English formatter contract."""
    if language is None:
        return True
    value = getattr(language, "value", language)
    return isinstance(value, str) and value.strip().lower().replace("_", "-").split("-", 1)[0] == "en"


def _replace_url(match: re.Match[str]) -> str:
    """Replace URLs with a natural spoken reference instead of reading them aloud."""
    return "(link sent in chat)"


def _replace_ordinal(match: re.Match[str]) -> str:
    try:
        words = num2words(int(match.group(1)), to="ordinal", lang="en")
    except (NotImplementedError, OverflowError, TypeError, ValueError, IndexError):
        return match.group(0)
    return _clean_num2words_ordinal_output(words)


def _replace_bullets(text: str) -> str:
    lines = text.splitlines()
    converted: list[str] = []
    bullet_items: list[str] = []

    def flush_bullets() -> None:
        if not bullet_items:
            return
        converted.append("... ".join(bullet_items) + "...")
        bullet_items.clear()

    for line in lines:
        match = _BULLET_LINE_RE.match(line)
        if match:
            item = _replace_markdown_emphasis(match.group(1)).strip()
            item = item.rstrip(" .;:")
            if item:
                bullet_items.append(item)
            continue
        flush_bullets()
        converted.append(line)

    flush_bullets()
    return "\n".join(converted)


def _split_sentences(text: str, *, english: bool = True) -> list[str]:
    boundary = _SENTENCE_BOUNDARY_RE if english else _NON_ENGLISH_SENTENCE_BOUNDARY_RE
    return [part.strip() for part in boundary.split(text) if part.strip()]


def _truncate_at_word(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text.strip()
    truncated = text[:limit].rsplit(" ", 1)[0].strip()
    return truncated or text[:limit].strip()


def _summarize_oversized(text: str, *, english: bool = True) -> str:
    if not text:
        return text

    sentences = _split_sentences(text, english=english)
    too_many_sentences = len(sentences) > _MAX_SPOKEN_SENTENCES
    too_long = len(text) > _MAX_SPOKEN_CHARS
    if not too_many_sentences and not too_long:
        return text

    if sentences:
        summary = " ".join(sentences[:_MAX_SPOKEN_SENTENCES])
    else:
        summary = text

    summary = _truncate_at_word(summary, _SUMMARY_CHARS).rstrip(" ,;:")
    if not english:
        return summary.rstrip(".!?。！？।…") + "…" if summary else ""
    if summary and summary[-1] not in ".!?":
        summary += "."
    if summary:
        return "%s %s" % (summary, _SUMMARY_SUFFIX)
    return _SUMMARY_SUFFIX


class SpeechFormatter:
    """Final-boundary formatter for text that will be spoken aloud."""

    def __init__(self, *, summarize: bool = True, config: object | None = None) -> None:
        # Viola's user-facing TTS sets summarize=True so the assistant doesn't
        # drone on at length; long replies get capped at 10 sentences and end
        # with "I'll send the full details in chat." Other speakers piped
        # through this formatter — e.g. the receptionist role-play in
        # tools/phone_receptionist_pipeline.py — must opt out, otherwise
        # human-style multi-sentence prompts get truncated mid-thought and
        # the canned suffix is read aloud verbatim to the caller.
        self._summarize = summarize
        self._config = config

    def format(self, text: str, *, language: object | None = None) -> str:
        """Format text for its active locale without guessing another language.

        English retains the existing spoken-number and respelling rules. Other
        locales keep exact numbers, currency units, names and scripts for their
        own pronunciation adapter. Common markup/URL cleanup and length limits
        still apply; they do not qualify a downstream language or voice.
        """
        try:
            original_text = str(text)
            result = original_text
            english = _is_english_locale(language)
            cfg = _get_runtime_config(self._config)

            result = _CODE_BLOCK_RE.sub(" ", result)
            result = _INLINE_CODE_RE.sub(r"\1", result)
            link_replacement = _replace_markdown_link if english else _replace_markdown_link_neutral
            result = _MARKDOWN_LINK_RE.sub(link_replacement, result)
            result = _HEADER_RE.sub("", result)
            result = _BLOCKQUOTE_RE.sub("", result)
            result = _replace_markdown_emphasis(result)
            result = _replace_bullets(result)
            result = _URL_RE.sub(_replace_url if english else "…", result)
            if english:
                result = _normalize_english_route_numbers(result)
            elif _locale_base(language) == "es":
                result = _normalize_spanish_numbers(_expand_degrees(result, "es"))
            elif _locale_base(language) == "zh":
                result = _normalize_mandarin_symbols(result)
            # Explicit user overrides keep their existing scope. The built-in
            # dictionaries are English respellings, not multilingual rules.
            result = _apply_pronunciation_overrides(result, cfg)
            if english and getattr(cfg, "tts_brand_dict_enabled", True):
                result = _apply_literal_dictionary(result, _BRAND_PRONUNCIATIONS, _BRAND_RE, ignore_case=True)
            if english and getattr(cfg, "tts_acronym_dict_enabled", True):
                result = _apply_literal_dictionary(result, _ACRONYM_PRONUNCIATIONS, _ACRONYM_RE)
            result = _ISOLATED_SYMBOL_RE.sub(" ", result)
            result = _WHITESPACE_RE.sub(" ", result).strip()
            if self._summarize:
                result = _summarize_oversized(result, english=english)
            if getattr(cfg, "tts_prosody_hints_enabled", True):
                result = _apply_prosody_hints(result, english=english)
            result = _WHITESPACE_RE.sub(" ", result).strip()

            logger.debug("TTS speech formatter: %s -> %s", len(original_text), len(result))
            return result
        except Exception as exc:
            logger.debug("TTS speech formatter failed: %s", exc)
            return str(text)


_DEFAULT_FORMATTER = SpeechFormatter(summarize=True)
_VERBATIM_FORMATTER = SpeechFormatter(summarize=False)


def normalize_for_speech(text: str, *, summarize: bool = True, language: object | None = None) -> str:
    """Normalize speech text using its per-call locale (English by default).

    Explicit non-English or unknown locales never receive automatic English
    number words, brand/acronym respellings or English chat-delivery messages.
    This is text preservation, not multilingual pronunciation qualification.

    ``summarize=False`` keeps every sentence and never appends Viola's
    "I'll send the full details in chat." suffix. Use it for non-Viola
    speakers like the receptionist role-play whose dialogue should not
    be capped at ten sentences.
    """
    formatter = _DEFAULT_FORMATTER if summarize else _VERBATIM_FORMATTER
    return formatter.format(text, language=language)
