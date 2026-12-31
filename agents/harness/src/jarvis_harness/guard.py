"""Finds secrets, so that they never get into the memory. This is code, not the model.

It cannot find every secret: "the word is sunflower" looks like any other sentence.
"""

import re

from jarvis_harness.words import fold

_WORDS = re.compile(
    r"\b(pin|puk|passwords?|passcode|passphrase|contrasenas?|clave|palavra-passe|senhas?|cvv|cvc|"
    r"(tarjeta|cartao) (de )?(credito|debito)|(credit|debit|bank) card|card number|"
    r"(api|private|secret|access|recovery) (key|token)|(seed|recovery) phrase|"
    r"(door|alarm|security|login|access|recovery) code|"
    r"codigo (de |da |do |de la |del )?(alarma|alarme|porta|puerta|portal|seguridad|seguranca|"
    r"acceso|acesso))\b"
    r"|\biban\s*(:|es\b|is\b|[a-z]{2}\d\d)"  # In Spanish, "iban" is also a verb.
    r"|\d(?:[ -]?\d){11,}"  # Cards and accounts.
    r"|\b(wi-?fi|login)\b.*(\b(is|es|e)|:)\s+(?=\S*[a-z])(?=\S*\d)[a-z]\S*"
)
_KEYS = re.compile(
    r"-----BEGIN|\bgithub_pat_|\bgh[opsu]_\w{10}|\bglpat-|\bxox[abprs]-|\bsk-[\w-]{10}|"
    r"\bAKIA[A-Z0-9]{12}|\bAIza[\w-]{20}|\beyJ[\w-]{10,}\."
)
# Long, with both cases and digits: nobody writes a word like this.
_RANDOM = re.compile(r"(?<![\w/.-])(?=\S*[a-z])(?=\S*[A-Z])(?=\S*\d)[\w+=-]{20,}(?![\w/.])")


def has_secret(text: str) -> bool:
    """Whether a text has, or talks about, a password, a key, or a card or account number."""
    return any((_WORDS.search(fold(text)), _KEYS.search(text), _RANDOM.search(text)))
