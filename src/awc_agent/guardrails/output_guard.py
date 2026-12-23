import re

from langchain_core.documents import Document

EMAIL_RE = re.compile(r"\b[\w.+-]+@([\w-]+\.)+[a-z]{2,}\b", re.IGNORECASE)
# The lookbehind stops prices like 3578.2700 from matching as phone numbers.
PHONE_RE = re.compile(
    r"(?<![\w.$])(?:\+?1[\s.-]?)?(?:\(\d{2,3}\)\s?|\d{3}[\s.-])?\d{3}[\s.-]\d{4}\b"
)
CITATION_RE = re.compile(r"\[(DB|[A-Z]+-\d+)[^\]]*\]")

COMPANY_EMAIL_DOMAIN = "awc.example.com"
TOLL_FREE_PREFIXES = {"800", "888", "877", "866", "855", "844", "833"}

UNVERIFIED_NOTE = (
    "\n\n(Note: I couldn't verify this answer against our sources. "
    "Please check with customer service before relying on it.)"
)


def _keep_email(address: str) -> bool:
    return address.lower().endswith("@" + COMPANY_EMAIL_DOMAIN)


def _keep_phone(number: str) -> bool:
    digits = re.sub(r"\D", "", number)
    return len(digits) == 11 and digits[0] == "1" and digits[1:4] in TOLL_FREE_PREFIXES


def redact_pii(text: str) -> tuple[str, int]:
    """Mask personal emails and phone numbers, keeping AWC's own contact details."""
    count = 0

    def mask(label: str, keep):
        def replace(m: re.Match[str]) -> str:
            nonlocal count
            if keep(m.group(0)):
                return m.group(0)
            count += 1
            return f"[{label} redacted]"

        return replace

    text = EMAIL_RE.sub(mask("email", _keep_email), text)
    text = PHONE_RE.sub(mask("phone", _keep_phone), text)
    return text, count


def is_grounded(answer: str, docs: list[Document], has_db_result: bool) -> bool:
    """True if the answer cites at least one source and only sources it was given."""
    cited = set(CITATION_RE.findall(answer))
    if not cited:
        return False
    allowed = {str(d.metadata.get("doc_id")) for d in docs}
    if has_db_result:
        allowed.add("DB")
    return cited <= allowed


NUMBER_RE = re.compile(r"\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
LIST_MARKER_RE = re.compile(r"^\s*\d+\.\s", re.MULTILINE)


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in NUMBER_RE.findall(text)}


def unsupported_numbers(answer: str, *evidence: str) -> list[str]:
    """Numbers in the answer that appear nowhere in the evidence, allowing for rounding."""
    known = {float(n) for text in evidence for n in _numbers(text)}

    def supported(number: str) -> bool:
        decimals = len(number.partition(".")[2])
        return any(abs(k - float(number)) <= 0.5 * 10**-decimals + 1e-9 for k in known)

    text = LIST_MARKER_RE.sub("", CITATION_RE.sub("", answer))
    return sorted(n for n in _numbers(text) if not supported(n))
