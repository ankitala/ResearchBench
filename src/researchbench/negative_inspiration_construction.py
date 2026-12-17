"""Construct negative inspirations from adjacent, same-field and other-field papers."""

import random
import re
import unicodedata
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from itertools import chain, islice

Paper = tuple[str, str]
Row = Mapping[str, str | int]


def collect_neighbors(
    client, doi: str | None, title: str, *, limit: int
) -> list[Paper]:
    """Fetch title/abstract pairs with a caller-provided Semantic Scholar client.

    Inspect up to limit entries from each of citations, references and semantic
    recommendations. An API error is passed to the caller.
    """
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    if not doi:
        hits = client.search_paper(title, limit=5, fields=["title"])
        doi = next(
            (
                p.paperId
                for p in islice(hits, 5)
                if p.title and normalize_title(p.title) == normalize_title(title)
            ),
            None,
        )
        if not doi:
            raise ValueError("No matching target paper. Supply its identifier.")
    paper = client.get_paper(
        doi,
        fields=[
            "title",
            "citations.title",
            "citations.abstract",
            "references.title",
            "references.abstract",
        ],
    )
    if not paper.title or normalize_title(paper.title) != normalize_title(title):
        raise ValueError("Target title and identifier do not match")
    recommendations = client.get_recommended_papers(
        paper.paperId, fields=["title", "abstract"], limit=limit
    )

    return [
        (entry.title.strip(), entry.abstract.strip())
        for group in (paper.citations, paper.references, recommendations)
        for entry in islice(group or (), limit)
        if entry.title and (entry.abstract or "").strip()
    ]


def search_disciplines(
    client, disciplines: Iterable[str], *, limit: int = 150
) -> Iterable[Row]:
    """Fetch a bounded set of papers for each Semantic Scholar field of study."""
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    for field in disciplines:
        papers = client.search_paper(
            field,
            fields_of_study=[field],
            fields=["title", "abstract", "citationCount"],
            limit=min(limit, 100),
        )
        for paper in islice(papers, limit):
            if paper.title and paper.abstract:
                yield {
                    "class": field,
                    "title": paper.title,
                    "abstract": paper.abstract,
                    "cite": paper.citationCount or 0,
                }


def discipline_pools(
    rows: Iterable[Row],
    discipline: str,
    *,
    top_n: int,
    random_n: int,
    per_other_field: int,
    rng: random.Random,
) -> tuple[list[Paper], list[Paper]]:
    """Build same-field and other-field pools from title, abstract, class and cite.

    Mix highly cited papers with a random sample from the remaining same-field
    papers. For each other field, take its most cited papers in descending order.
    """
    if min(top_n, random_n, per_other_field) < 0:
        raise ValueError("Pool sizes must be nonnegative")
    groups = defaultdict(list)
    for row in rows:
        field = str(row["class"] or "").strip().casefold()
        title = str(row["title"] or "").strip()
        abstract = str(row["abstract"] or "").strip()
        if field and title and abstract:
            try:
                citations = int(row.get("cite") or 0)
            except ValueError:
                citations = 0
            groups[field].append((citations, (title, abstract)))

    for group in groups.values():
        group.sort(key=lambda item: item[0], reverse=True)

    seen: set[str] = set()
    same_group = groups.pop(discipline.strip().casefold(), [])
    same = clean_duplicates((paper for _, paper in same_group), seen)
    remaining = same[top_n:]
    selected = same[:top_n] + rng.sample(remaining, min(random_n, len(remaining)))
    rng.shuffle(selected)
    others = []
    for group in groups.values():
        others.extend(
            clean_duplicates((paper for _, paper in group), seen, limit=per_other_field)
        )
    return selected, others


def normalize_title(title: str) -> str:
    """Remove punctuation and whitespace for case-insensitive comparisons."""
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", title)).casefold()


def clean_duplicates(
    papers: Iterable[Paper], excluded: set[str], *, limit: int | None = None
) -> list[Paper]:
    """Keep the first occurrence of each title and add its key to excluded."""
    cleaned = []
    for title, abstract in papers:
        if limit is not None and len(cleaned) >= limit:
            break
        if not title or not (abstract or "").strip():
            continue
        key = normalize_title(title)
        if key and key not in excluded:
            excluded.add(key)
            cleaned.append((title, abstract))
    return cleaned


def distribute_slots_evenly(
    total_slots: int,
    adjacent: Iterable[Paper],
    same_field: Iterable[Paper],
    other_fields: Iterable[Paper],
) -> tuple[list[Paper], list[Paper], list[Paper]]:
    """Allocate one slot per nonempty pool per round, in argument order."""
    if total_slots < 0:
        raise ValueError("total_slots must be nonnegative")
    pools = (deque(adjacent), deque(same_field), deque(other_fields))
    selected: tuple[list[Paper], list[Paper], list[Paper]] = ([], [], [])
    while total_slots and any(pools):
        for pool, output in zip(pools, selected, strict=True):
            if pool and total_slots:
                output.append(pool.popleft())
                total_slots -= 1
    return selected


def construct_candidates(
    gold: Iterable[Paper],
    adjacent: Iterable[Paper],
    same_field: Iterable[Paper],
    other_fields: Iterable[Paper],
    *,
    total: int,
    rng: random.Random,
) -> tuple[dict[str, list[Paper]], list[Paper]]:
    """Return labeled groups and a shuffled list of exactly total candidates.

    Each paper is a (title, abstract) pair. Earlier groups have priority when
    a title appears in several pools. The total includes the gold inspirations.
    """
    seen: set[str] = set()
    positives = clean_duplicates(gold, seen)
    if total < len(positives):
        raise ValueError("The candidate count is smaller than the gold set")
    near, same, other = distribute_slots_evenly(
        total - len(positives),
        clean_duplicates(adjacent, seen),
        clean_duplicates(same_field, seen),
        clean_duplicates(other_fields, seen),
    )
    groups = {
        "gold": positives,
        "adjacent": near,
        "same_field": same,
        "other_fields": other,
    }
    candidates = list(chain.from_iterable(groups.values()))
    if len(candidates) < total:
        raise ValueError(
            f"Only {len(candidates)} distinct candidates available for {total} slots"
        )
    rng.shuffle(candidates)
    return groups, candidates


def build_negative_inspirations(
    sample: Mapping,
    *,
    title: str,
    discipline: str,
    doi: str | None = None,
    other_disciplines: Iterable[str] = (),
    client=None,
    neighbor_provider: Callable[[str | None, str], Iterable[Paper]] | None = None,
    corpus: Iterable[Row] | None = None,
    field_provider: Callable[[tuple[str, ...]], Iterable[Row]] | None = None,
    total: int = 75,
    seed: int | None = None,
) -> tuple[dict[str, list[Paper]], list[Paper]]:
    """Build three negative pools and a shuffled candidate list including positives.

    The target is the paper being decomposed. Provide additional fields for
    online retrieval or pass a labeled corpus directly. A neighbor provider
    receives (identifier, title). A field provider receives all requested
    fields and yields rows with title, abstract, class and optional cite.
    """
    if sample.get("sufficiency_tag") != "yes" or not sample.get("inspirations"):
        raise ValueError("An accepted sample with inspirations is required")
    target = normalize_title(title)
    if not target or not discipline.strip():
        raise ValueError("Target title and discipline are required")
    gold = [(p["title"], p["abstract"]) for p in sample["inspirations"]]
    if len(clean_duplicates(gold, {target})) != len(gold) or total < len(gold):
        raise ValueError("Invalid gold papers or insufficient candidate slots")
    if isinstance(other_disciplines, str):
        other_disciplines = (other_disciplines,)
    fields = {discipline.strip().casefold(): discipline.strip()}
    for field in other_disciplines:
        if field.strip():
            fields.setdefault(field.strip().casefold(), field.strip())
    if corpus is not None and field_provider is not None:
        raise ValueError("Choose a corpus or a field provider")
    fetch_fields = corpus is None and field_provider is None
    if fetch_fields and len(fields) < 2:
        raise ValueError("Include at least one other discipline for online retrieval")
    if client is None and (neighbor_provider is None or fetch_fields):
        from semanticscholar import SemanticScholar

        client = SemanticScholar()
    adjacent = (
        neighbor_provider(doi, title)
        if neighbor_provider is not None
        else collect_neighbors(client, doi, title, limit=100)
    )
    if corpus is None:
        corpus = (
            field_provider(tuple(fields.values()))
            if field_provider is not None
            else search_disciplines(client, fields.values())
        )
    rng = random.Random(seed)
    excluded = {target, *(normalize_title(t) for t, _ in gold)}
    near = clean_duplicates(adjacent, excluded)
    rows = (r for r in corpus if normalize_title(str(r["title"] or "")) not in excluded)
    same, other = discipline_pools(
        rows,
        discipline,
        top_n=40,
        random_n=110,
        per_other_field=10,
        rng=rng,
    )
    return construct_candidates(gold, near, same, other, total=total, rng=rng)
