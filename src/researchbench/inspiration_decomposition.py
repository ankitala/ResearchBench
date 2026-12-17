"""Turn a paper with its references and a supplied survey into a checked sample."""

import json
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from itertools import islice
from typing import TypeVar

if __package__:
    from .inspiration_checkers import check_necessity, check_sufficiency
else:
    from inspiration_checkers import check_necessity, check_sufficiency

Parsed = TypeVar("Parsed")
Paper = tuple[str, str]
Lookup = Callable[[str], Paper | None]
MAX_ATTEMPTS = 5

DECOMPOSITION_PROMPT = """The contents of the paper are shown below:
{paper}

Use this supplied background survey to distinguish existing methods from
the new ideas needed to reach the hypothesis:
{background_survey}

Identify the specific research question, the main inspiration and the detailed
hypothesis of this paper. Treat the question and the supplied survey as the
background. Preserve the distinction between an idea needed to solve the
problem and the solution proposed in this paper.

For example, when explaining backpropagation, a research question could ask how
to improve a multilayer network using data. The chain rule supplies an idea
for computing derivatives. The hypothesis describes how to use that idea to
train the network.

Explain which concepts the paper needs beyond the background and how they
contribute to the hypothesis. Identify up to three essential cited papers at
this stage. Include the reference number and the specific contribution of
each source. Use only sources from this paper's bibliography.

Return these fields, one line each:
**Research Question:** <specific question>
**Main Inspiration:** <key ideas, contributions and reference numbers>
**Main Hypothesis:** <detailed hypothesis>"""

ENUMERATE_INSPIRATIONS_PROMPT = """Paper:
{paper}

Proposed decomposition:
{decomposition}

Background survey:
{background_survey}
Only select ideas needed beyond this survey.

Check the proposed decomposition against the paper. Each inspiration should
contribute a distinct concept. Identify the smallest set of inspirations that
can lead from the research question and the supplied survey to the hypothesis.

Use the following format. Replace N with the count and number the inspirations
consecutively from 1, with one inspiration per line.
This paper needs N main inspirations.
**Inspiration 1:** <inspiration>"""

CITED_PAPER_PROMPT = """Paper and references:
{paper}

Background survey: {background_survey}
Research question: {research_question}
Main hypothesis: {hypothesis}
Find the most relevant cited paper for inspiration {index}: {inspiration}
Choose a different paper if a previous title is excluded. Copy the exact title
from the reference list. Never select any of these titles: {excluded}

**Title:** <title of the cited paper>"""

SUPPLEMENT_PROMPT = """Paper and references:
{paper}

Background survey: {background_survey}
Research question: {research_question}
Main hypothesis: {hypothesis}
Current sources: {sources}

Compare the hypothesis with the survey and current sources. Identify one core
concept still missing and find a cited paper that supplies it. Copy its exact
title from the reference list. Never select any of these titles: {excluded}

**Inspiration:** <missing concept>
**Title:** <title of the cited paper>"""


def _extract_field(text: str, label: str) -> str:
    pattern = rf"^[ \t]*\*{{0,2}}{label}\*{{0,2}}:\*{{0,2}}[ \t]*([^\r\n]*)"
    match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    if match:
        result = match.group(1).strip()
        if not result:
            rest = text[match.end() :].strip()
            if not rest or re.match(
                r"\*{0,2}(Research Question|Main Hypothesis|Main Inspiration|Title)\*{0,2}:",
                rest,
                re.I,
            ):
                return ""
            result = rest.splitlines()[0]
        return re.sub(r"^\*+|\*+$", "", result).strip()
    return ""


def extract_research_question(text: str) -> str:
    return _extract_field(text, "Research Question")


def extract_main_hypothesis(text: str) -> str:
    return _extract_field(text, "Main Hypothesis")


def extract_inspirations(text: str) -> list[int | str] | None:
    """Return the proposed count followed by the numbered inspiration texts."""
    count = re.search(r"This paper needs (\d+) main inspirations?\.", text, re.I)
    items = re.findall(r"\*\*Inspiration (\d+):\s*\*\*[ \t]*([^\r\n]+)", text, re.I)
    if not count or not items or int(count.group(1)) != len(items):
        return None
    for index, (number, value) in enumerate(items, start=1):
        if int(number) != index or not value.strip():
            return None
    return [len(items), *(value.strip() for _, value in items)]


def extract_inspiration_title(text: str) -> str | None:
    """Read the title from the final Title field of a citation response."""
    match = re.search(
        r"^[ \t]*\*{0,2}Title\*{0,2}:\*{0,2}[ \t]*([^\r\n]+)\s*\Z", text, re.I | re.M
    )
    if match:
        return match.group(1).strip().strip("*").strip() or None
    return None


def _key(title: str) -> str:
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", title)).casefold()


def lookup_semantic_scholar(title: str, *, client=None) -> Paper | None:
    """Return a matching title and abstract, without accepting a fuzzy first hit."""
    if client is None:
        from semanticscholar import SemanticScholar

        client = SemanticScholar()
    papers = client.search_paper(title, limit=5, fields=["title", "abstract"])
    for paper in islice(papers, 5):
        if (
            paper.title
            and _key(paper.title) == _key(title)
            and (paper.abstract or "").strip()
        ):
            return paper.title.strip(), paper.abstract.strip()
    return None


def get_paper_abstract(title: str, client) -> str | None:
    paper = lookup_semantic_scholar(title, client=client)
    return paper[1] if paper else None


def _resolve_title(title: str, hits: Iterable[str], resolve: Lookup) -> Paper | None:
    for hit in hits:
        if hit and _key(hit) == _key(title):
            return resolve(hit)
    return None


def lookup_scholarly(
    title: str, *, client=None, resolve: Lookup = lookup_semantic_scholar
) -> Paper | None:
    """Use scholarly for title discovery and a separate full-abstract provider."""
    if client is None:
        from scholarly import scholarly as client

    hits = islice(client.search_pubs(title), 5)
    return _resolve_title(title, (hit["bib"].get("title") for hit in hits), resolve)


def lookup_scholar_py(
    title: str, *, module=None, resolve: Lookup = lookup_semantic_scholar
) -> Paper | None:
    """Use scholar.py for titles. Its excerpts are search snippets."""
    if module is None:
        import scholar as module

    query = module.SearchScholarQuery()
    query.set_phrase(title)
    query.set_num_page_results(5)
    querier = module.ScholarQuerier()
    if not querier.send_query(query):
        raise RuntimeError("scholar.py query failed")
    return _resolve_title(title, (item["title"] for item in querier.articles), resolve)


def sortgs_lookup(
    rows: Iterable[Mapping[str, str]], *, resolve: Lookup = lookup_semantic_scholar
) -> Lookup:
    """Index sort-google-scholar export rows and fetch abstracts on demand."""
    titles = {_key(row["Title"]): row["Title"] for row in rows if row.get("Title")}

    def lookup(title: str) -> Paper | None:
        hit = titles.get(_key(title))
        return resolve(hit) if hit else None

    return lookup


def ask_question(
    prompt: str,
    model: Callable[[str], str],
    parse: Callable[[str], Parsed | None],
    *,
    max_attempts: int = MAX_ATTEMPTS,
) -> Parsed | None:
    """Ask one question with at most max_attempts model calls.

    The caller supplies the complete prompt and a parser. A parser should
    return an empty value on a format mismatch. Model errors propagate.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    for _ in range(max_attempts):
        value = parse(model(prompt))
        if value:
            return value
    return None


def _parse_decomposition(text: str) -> tuple[str, str, str] | None:
    question = extract_research_question(text)
    hypothesis = extract_main_hypothesis(text)
    if question and hypothesis:
        return question, hypothesis, text
    return None


def _propose(
    model: Callable[[str], str],
    lookup: Lookup,
    paper: str,
    context: dict[str, str],
    index: int,
    idea: str,
    sources: list[dict[str, str]],
    attempted: dict[str, str],
) -> dict[str, str] | None:
    """Try one citation, excluding all previous nominations for this paper."""
    inputs = dict(
        context,
        paper=paper,
        excluded=json.dumps(list(attempted.values()), ensure_ascii=False),
    )
    if idea:
        prompt = CITED_PAPER_PROMPT.format(**inputs, index=index, inspiration=idea)
    else:
        prompt = SUPPLEMENT_PROMPT.format(
            **inputs, sources=json.dumps(sources, ensure_ascii=False)
        )
    reply = model(prompt)
    idea = idea or _extract_field(reply, "Inspiration")
    title = extract_inspiration_title(reply)
    if not title:
        return None
    key = _key(title)
    if not key or key in attempted:
        return None
    attempted[key] = title
    if not idea:
        return None
    found = lookup(title)
    if not found:
        return None
    matched, abstract = found
    if not matched or _key(matched) != key or not (abstract or "").strip():
        return None
    return {"idea": idea, "title": matched.strip(), "abstract": abstract.strip()}


def process_paper(
    paper: str,
    background_survey: str,
    model: Callable[[str], str],
    *,
    lookup: Lookup = lookup_semantic_scholar,
) -> dict | None:
    """Build one accepted sample from paper text including its bibliography.

    Each model call must start a fresh conversation. The lookup function takes a
    cited title and returns (title, abstract) or None. Service errors propagate.
    A rejected paper returns None. Each initial idea has five nominations and
    all subsequent additions share five further nominations.
    """
    if not paper.strip() or not background_survey.strip():
        raise ValueError("Paper text and background survey are required")
    inputs = {"paper": paper, "background_survey": background_survey}
    first = ask_question(
        DECOMPOSITION_PROMPT.format(**inputs), model, _parse_decomposition
    )
    if not first:
        return None
    question, hypothesis, decomposition = first
    context = {
        "research_question": question,
        "background_survey": background_survey,
        "hypothesis": hypothesis,
    }
    parsed = ask_question(
        ENUMERATE_INSPIRATIONS_PROMPT.format(**inputs, decomposition=decomposition),
        model,
        extract_inspirations,
    )
    if not parsed:
        return None
    ideas = [str(value) for value in parsed[1:]]
    initial_attempts = [MAX_ATTEMPTS] * len(ideas)
    additions_left = MAX_ATTEMPTS
    attempted: dict[str, str] = {}
    sources: dict[int, dict[str, str]] = {}

    while True:
        for i, idea in enumerate(ideas):
            while i not in sources:
                if i < len(initial_attempts):
                    if initial_attempts[i] == 0:
                        return None
                    initial_attempts[i] -= 1
                else:
                    if additions_left == 0:
                        return None
                    additions_left -= 1
                source = _propose(
                    model,
                    lookup,
                    paper,
                    context,
                    i + 1,
                    idea,
                    list(sources.values()),
                    attempted,
                )
                if source:
                    sources[i] = source
                    ideas[i] = source["idea"]

        # Changing a source can make a previously necessary paper redundant.
        accepted = []
        for i, idea in enumerate(ideas):
            source = sources[i]
            relation = check_necessity(
                model,
                **context,
                inspiration=idea,
                title=source["title"],
                abstract=source["abstract"],
                other_inspirations=[s for j, s in sources.items() if j != i],
            )
            if not relation:
                del sources[i]
                break
            accepted.append(
                {
                    "title": source["title"],
                    "abstract": source["abstract"],
                    "relation": relation,
                }
            )
        else:
            verdict = check_sufficiency(model, **context, inspirations=accepted)
            if verdict == "yes":
                return {
                    "research_question": question,
                    "background_survey": background_survey,
                    "main_hypothesis": hypothesis,
                    "inspirations": accepted,
                    "sufficiency_tag": "yes",
                }
            if verdict != "no" or additions_left == 0:
                return None
            ideas.append("")
