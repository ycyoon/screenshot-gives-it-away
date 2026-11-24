"""Parse OPeRA simplified HTML into screen candidates (search result cards).
"""
import re

from bs4 import BeautifulSoup

_RATING = re.compile(r"([\d.]+) out of 5")
_COUNT = re.compile(r"\(([\d.,]+K?)\)")


def _num_count(s):
    if not s:
        return None
    s = s.replace(",", "")
    try:
        return float(s[:-1]) * 1000 if s.endswith("K") else float(s)
    except ValueError:
        return None


def parse_search_cards(html):
    """Return de-duplicated product cards in DOM order from the `search_results` region.

    Only information present in the pre-action HTML is used. The card key is the
    semantic slug (second component of the element name), which is also what the
    observed click's semantic_id refers to.
    """
    soup = BeautifulSoup(html, "lxml")
    region = soup.find(attrs={"name": "search_results"})
    if region is None:
        return []
    cards, seen = [], {}
    for dom_idx, card in enumerate(region.find_all(class_="search-result")):
        name = card.get("name") or ""
        if not name.startswith("search_results."):
            continue
        slug = name.split(".", 1)[1]
        title_el = card.find(class_="product-name")
        title = title_el.get_text(" ", strip=True) if title_el else ""
        rating_el = card.find(class_="product-rating")
        rating = _RATING.search(rating_el.get_text()) if rating_el else None
        count_el = card.find(class_="product-rating-count")
        count = _COUNT.search(count_el.get_text()) if count_el else None
        price_el = card.find(class_="product-price")
        price = price_el.get_text(" ", strip=True) if price_el else ""
        deliv_el = card.find(class_="product-delivery")
        hrefs = " ".join(a.get("href", "") for a in card.find_all("a"))
        if slug in seen:
            cards[seen[slug]]["n_occurrences"] += 1
            continue
        seen[slug] = len(cards)
        cards.append(
            {
                "slug": slug,
                "dom_rank": len(cards),
                "dom_card_index": dom_idx,
                "title": title,
                "rating": float(rating.group(1)) if rating else None,
                "rating_count": _num_count(count.group(1)) if count else None,
                "price": price,
                "delivery": deliv_el.get_text(" ", strip=True) if deliv_el else "",
                "sponsored_link": "/sspa/click" in hrefs,
                "n_occurrences": 1,
            }
        )
    return cards


def target_slug(semantic_id):
    parts = (semantic_id or "").split(".")
    return parts[1] if len(parts) >= 2 and parts[0] == "search_results" else None
