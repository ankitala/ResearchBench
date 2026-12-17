"""Check the necessity of each citation and the sufficiency of a full set."""

import json
import re
from collections.abc import Callable

NECESSITY_PROMPT = """Research question: {research_question}
Background survey: {background_survey}
Main hypothesis: {hypothesis}
Inspiration under review: {inspiration}
Other inspirations: {other_inspirations}

I need the collected inspiration paper to be precise, that is to say, if an
inspiration candidate is only marginally related to the main inspiration, I would
not be willing to take it. Given these information, do you think this paper can
serve as an inspiration?
Title for inspiration paper: {title}
Abstract for inspiration paper: {abstract}

Describe the specific idea the paper contributes and how that idea leads to
the hypothesis. Say no if the contribution is marginal, redundant with the
other sources, or already supplied by the background. Use exactly two fields:
**Analyze:** <explain the connection and whether this source is necessary>
**Result:** <yes or no>"""

SUFFICIENCY_PROMPT = """Now that we have identified the research question, the background survey, the main
research hypothesis, and several inspirations used to lead to the main hypothesis
with the research question and background survey.

However, one of the main goals of the decomposition here is to investigate the
ability of LLMs to rediscover the main research hypothesis, only using the
research question, the background survey, and the several inspirations. To test
this association ability on mixing research background and inspiration for
research hypothesis, we might need the research background and inspiration to
already provide sufficient information for the success of the association leading
to the research hypothesis.

Therefore, now, please inspect the provided information, and check whether the
several inspirations can provide a sufficient set of information (together with
the research question and the background survey) for the formulation of the
hypothesis. Please note that here we want to check whether the inspirations have
provided enough building blocks, where the building blocks can be mixed into the
research hypothesis castle. We don't need any of the inspiration building block to
be already close to the research hypothesis castle (although it would definitely
be easier to formulate the castle). We neither need the building blocks to appear
apparent on how they should be mixed into a research hypothesis: they are good as
long as they provide enough information as the building blocks to compose the
hypothesis.

For example, for a chemistry hypothesis, "enough information" means the
inspirations have included the main innovation concepts used in the hypothesis. It
is ok though if the hypothesis has a very specific setting (e.g., a temperature),
while the exact temperature is not included in the inspirations or the research
question/background survey.

The background survey is: {background_survey}
The research question is: {research_question}
The inspirations are (title, abstract and relation to the hypothesis):
{inspirations}
The research hypothesis is: {hypothesis}

Please answer yes if you think the inspirations have provided enough information.
Else please identify which piece of (core) concept in the hypothesis is missing in
the research question/background survey and the inspirations.

**analyze:** <explain coverage and identify any missing core concept>
**final answer:** <yes or no>"""


def _judgment(text: str, label: str) -> list[str] | None:
    """Require a single, unambiguous final verdict on its own line."""
    fields = list(
        re.finditer(
            rf"^[ \t]*\*{{0,2}}(analyze|analysis|{label})\*{{0,2}}:\*{{0,2}}[ \t]*",
            text,
            re.I | re.M,
        )
    )
    if not fields or fields[-1][1].lower() != label:
        return None
    if len(fields) > 2 or (len(fields) == 2 and fields[0][1].lower() == label):
        return None
    verdict = text[fields[-1].end() :].strip().strip("*").strip()
    if not re.fullmatch(r"yes|no", verdict, re.I):
        return None
    analysis = (
        text[fields[0].end() : fields[-1].start()].strip() if len(fields) == 2 else ""
    )
    return [analysis, verdict]


def extract_necessity(text: str) -> list[str] | None:
    """Return the analysis and verdict. A positive decision needs a relation."""
    parsed = _judgment(text, "result")
    if parsed and (parsed[0] or parsed[1].lower() == "no"):
        return parsed
    return None


def extract_judge_paper(text: str) -> str:
    """Read just the final Result field."""
    parsed = _judgment(text, "result")
    return parsed[1] if parsed else ""


def extract_sufficiency(text: str) -> list[str] | None:
    """Return the analysis and final answer, or None for malformed output."""
    return _judgment(text, "final answer")


def check_necessity(
    model: Callable[[str], str],
    *,
    research_question: str,
    background_survey: str,
    hypothesis: str,
    inspiration: str,
    title: str,
    abstract: str,
    other_inspirations: list[dict[str, str]],
) -> str | None:
    """Return only the analysis of an affirmative judgment."""
    prompt = NECESSITY_PROMPT.format(
        research_question=research_question,
        background_survey=background_survey,
        hypothesis=hypothesis,
        inspiration=inspiration,
        title=title,
        abstract=abstract,
        other_inspirations=json.dumps(other_inspirations, ensure_ascii=False),
    )
    parsed = extract_necessity(model(prompt))
    return parsed[0] if parsed and parsed[1].lower() == "yes" else None


def check_sufficiency(
    model: Callable[[str], str],
    *,
    research_question: str,
    background_survey: str,
    hypothesis: str,
    inspirations: list[dict[str, str]],
) -> str | None:
    """Judge the complete set without returning the critique to the proposer."""
    prompt = SUFFICIENCY_PROMPT.format(
        research_question=research_question,
        background_survey=background_survey,
        hypothesis=hypothesis,
        inspirations=json.dumps(inspirations, ensure_ascii=False),
    )
    parsed = extract_sufficiency(model(prompt))
    return parsed[1].lower() if parsed else None
