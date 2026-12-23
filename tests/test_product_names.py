import asyncio

import pytest

from awc_agent.subgraphs.product_names import (
    PAGE_SIZE,
    is_empty,
    load_product_names,
    name_hint,
    similar_names,
)

PRODUCTS = [
    "Chain",
    "Classic Vest, M",
    "Classic Vest, S",
    "HL Road Tire",
    "Men's Sports Shorts, M",
    "Mountain Pump",
    "Road-150 Red, 62",
    "Water Bottle - 30 oz.",
]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Classic Vest", ["Classic Vest, M", "Classic Vest, S"]),
        ("Road-150 Red", ["Road-150 Red, 62"]),
        ("Red Road-150", ["Road-150 Red, 62"]),
        ("water bottles", ["Water Bottle - 30 oz."]),
        ("Mens Sport Short", ["Men's Sports Shorts, M"]),
        ("Kayak", []),
        ("Mountain Tent Deluxe", []),
    ],
)
def test_similar_names(name, expected):
    assert similar_names(name, PRODUCTS) == expected


def test_hint_skips_categories_and_names_that_exist():
    sql = "SELECT 1 FROM Product p WHERE pc.Name = 'Vests' AND p.Name = 'Chain'"

    assert name_hint(sql, PRODUCTS, {"Vests"}) == ""
    assert "'Classic Vest, M'" in name_hint("WHERE p.Name LIKE '%Vest Classic%'", PRODUCTS, set())


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("ListPrice\n(no rows)", True),
        ("Total\nNone", True),
        ("n\n0", True),
        ("Name | n\nChain | 0", False),
        ("ListPrice\n25.0000", False),
    ],
)
def test_is_empty(output, expected):
    assert is_empty(output) is expected


def test_product_names_are_read_in_pages():
    names = sorted(f"Bike {i:03d}'s" for i in range(PAGE_SIZE + 20))
    queries = []

    async def run_sql(sql, trace_id):
        queries.append(sql)
        start = 0 if len(queries) == 1 else PAGE_SIZE
        return "\n".join(["Name", *names[start : start + PAGE_SIZE]])

    assert asyncio.run(load_product_names(run_sql)) == names
    assert "Name > 'Bike 099''s'" in queries[1]
