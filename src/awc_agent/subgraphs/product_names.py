"""Find the real product names behind a query that matched nothing."""

import re

PAGE_SIZE = 100  # sqlguard-mcp returns at most 100 rows

NAME_LITERAL_RE = re.compile(r"\bName\s*(?:=|LIKE)\s*N?'((?:[^']|'')+)'", re.IGNORECASE)
MIN_OVERLAP = 0.6
MAX_SUGGESTIONS = 10


async def load_product_names(run_sql) -> list[str]:
    """Read every product name, one page at a time."""
    names: list[str] = []
    while True:
        after = names[-1].replace("'", "''") if names else ""
        output = await run_sql(
            f"SELECT TOP {PAGE_SIZE} Name FROM SalesLT.Product "
            f"WHERE Name > '{after}' ORDER BY Name",
            "startup",
        )
        header, *page = output.splitlines() or [""]
        if header != "Name" or page == ["(no rows)"]:
            return names
        names += page
        if len(page) < PAGE_SIZE:
            return names


def is_empty(output: str) -> bool:
    """True if a query found nothing: no rows, or only the NULL or 0 of an empty aggregate."""
    rows = output.splitlines()[1:]
    cells = {cell.strip() for row in rows for cell in row.split("|")}
    return cells <= {"(no rows)", "None", "0"}


def _words(text: str) -> set[str]:
    return {
        w[:-1] if len(w) > 3 and w.endswith("s") else w
        for w in re.findall(r"[a-z0-9]+", text.lower())
    } - {"a", "for", "the", "with"}


def similar_names(name: str, products: list[str]) -> list[str]:
    """Products that share the most words with a name, in any order."""
    wanted = _words(name)
    if not wanted:
        return []
    scores = {p: len(wanted & _words(p)) / len(wanted) for p in products}
    best = max(scores.values(), default=0)
    if best < MIN_OVERLAP:
        return []
    matches = [p for p, score in scores.items() if score == best]
    return sorted(matches, key=lambda p: (len(_words(p)), p))[:MAX_SUGGESTIONS]


def name_hint(sql: str, products: list[str], categories: set[str]) -> str:
    """Advice for retrying a query that found nothing, or "" if names weren't the problem."""
    hints = []
    for literal in NAME_LITERAL_RE.findall(sql):
        name = literal.replace("''", "'").strip("%")
        if name in categories or name in products:
            continue
        if matches := similar_names(name, products):
            listed = ", ".join(f"'{m}'" for m in matches)
            hints.append(f"No product is named '{name}'. The closest names are: {listed}.")
    if hints:
        hints.append("Names include colour and size, so match with LIKE 'name%' or use IN.")
    return "\n".join(hints)
