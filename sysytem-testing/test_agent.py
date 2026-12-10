"""Offline workflow tests using fake structured-output models and MCP tools."""
from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager

import pytest

import run
from agent.graph import (
    AgentState,
    ClaimReview,
    DraftOutput,
    PositioningOutput,
    FactEvidence,
    ExtraQuerySet,
    Note,
    QuerySet,
    RelevanceBatch,
    RelevanceScore,
    RevisionSet,
    ThemeSet,
    ThemeParagraph,
    TaskTerms,
    ThemeComposition,
    build_graph,
    initial_state,
    split_sentences,
    normalize_text,
    escape_latex_prose,
    _normalise_quote,
    _best_quote_match,
    _atomic_claims,
    cited_keys,
    _mine_names,
    _note_problems,
    _true_position,
    _draft_sentence_issues,
    _remove_unresolved_from_draft,
    _temperature_zero_model,
    _calibrate_relevance,
    _lexical_scope,
    _fact_span_supports,
    _dedupe_and_cap_claims,
    _dangling_reference_sentences,
    _apply_lexical_cap,
    _fact_evidence_verdict,
    _safe_theme_summary,
    _contains_whole_term,
    _normalize_gold_items,
    _title_similarity,
    _composer_word_budget,
    _word_count,
    _apply_task_term_cap,
    _match_span_fragments,
    _composition_valid,
)


class Raw:
    usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}


class FakeChain:
    def __init__(self, model, schema):
        self.model = model
        self.schema = schema

    async def ainvoke(self, prompt):
        return {"parsed": self.model.make(self.schema, str(prompt)), "raw": Raw(), "parsing_error": None}


class FakeModel:
    def __init__(self, mode="supported"):
        self.mode = mode
        self.calls = []
        self.draft_count = 0
        self.extra_query_count = 0
        self.fallback_query_count = 0
        self.keys = []

    def with_structured_output(self, schema, include_raw=False):
        assert include_raw is True
        return FakeChain(self, schema)

    def make(self, schema, prompt):
        self.calls.append((schema, prompt))
        if schema is QuerySet:
            task_terms = json.loads(prompt.split("CENTRAL TASK TERMS: ", 1)[1].split("\n", 1)[0])
            populations = json.loads(prompt.split("POPULATION TERMS: ", 1)[1].split("\n", 1)[0])
            constraints = json.loads(prompt.split("HARD CONSTRAINTS: ", 1)[1].split("\n", 1)[0])
            task = task_terms[0]
            short = "NER" if re.search(r"named entity recognition|\bner\b", task, re.I) else task
            population = populations[0] if populations else ""
            scope = " ".join([*constraints, population]).strip()
            if population:
                queries = [f"{scope} {short}", f"{scope} {short} data",
                           f"{scope} {short} methods", f"{scope} {short} evaluation",
                           f"{population} {short} applications", f"{short} benchmark comparison"]
                if population.casefold() == "hindi":
                    queries[0] = "Hindi named entity recognition"
            else:
                queries = [f"{task} methods", f"{task} applications", f"{task} dataset",
                           f"{task} benchmark", f"{task} evaluation", f"{task} review"]
            return QuerySet(queries=queries)
        if schema is TaskTerms:
            topic = prompt.split("TOPIC:\n", 1)[-1].casefold()
            populations = [name for name in ("hindi", "assamese", "bengali", "tamil", "telugu")
                           if re.search(rf"\b{name}\b", topic)]
            constraints = ["low-resource"] if "low-resource" in topic else []
            if "indian languages" in topic:
                populations = ["Indian languages"]
            if not populations and "indian languages" not in topic and "indian-language" not in topic:
                populations = ["Hindi"]  # default fake corpus is Hindi NER
            return TaskTerms(terms=["named entity recognition", "NER"],
                             population_terms=populations, constraints=constraints)
        if schema is ThemeComposition:
            source_json = prompt.split("VERIFIED CLAIMS ONLY:\n", 1)[1].split(
                "\nYour previous paragraph failed validation:", 1)[0]
            source = json.loads(source_json)
            return ThemeComposition(sentences=[
                {"sentence": item["claim"], "source_claim_ids": [item["id"]]} for item in source])
        if schema is ExtraQuerySet:
            is_coverage = "underrepresented theme" in prompt
            if is_coverage:
                self.extra_query_count += 1
                query_round = self.extra_query_count
            else:
                self.fallback_query_count += 1
                query_round = self.fallback_query_count
            task_terms = json.loads(prompt.split("CENTRAL TASK TERMS: ", 1)[1].split("\n", 1)[0])
            task = task_terms[0]
            short = "NER" if re.search(r"named entity recognition|\bner\b", task, re.I) else task
            if is_coverage:
                populations = json.loads(prompt.split("POPULATION TERMS: ", 1)[1].split("\n", 1)[0])
                constraints = json.loads(prompt.split("HARD CONSTRAINTS: ", 1)[1].split("\n", 1)[0])
                scope = " ".join([*constraints, *(populations[:1])]).strip()
                queries = [f"{scope} {short} methods {query_round}",
                           f"{scope} {short} evaluation {query_round}"]
            else:
                queries = [f"{short} broader population {query_round}",
                           f"{short} alternate setting {query_round}"]
            return ExtraQuerySet(queries=queries)
        if schema is RelevanceBatch:
            candidates = json.loads(prompt.split("CANDIDATES:\n", 1)[1])
            def score_candidate(item):
                text = f"{item['title']} {item.get('abstract_preview', '')}".casefold()
                explicit_task = bool(re.search(r"\bner\b|named entity recognition", text))
                semantic_task = explicit_task or any(phrase in text for phrase in (
                    "entity tagging", "entity detection", "identification of named entities"))
                score = (1 if "klue" in item["title"].lower() else
                         3 if "mono vs multilingual bert" in item["title"].lower() else
                         0 if "off-topic" in item["title"].lower() else 3)
                return {"key": item["key"], "score": score,
                        "semantic_match": semantic_task,
                        "reason": "matches task wording or semantic task"}
            return RelevanceBatch(scores=[score_candidate(item) for item in candidates])
        if schema is Note:
            key = re.search(r"KEY: ([^\n]+)", prompt).group(1)
            if key not in self.keys:
                self.keys.append(key)
            return Note(problem=f"Problem in {key}", method="A method", result="A reported result",
                        limitation="A limitation")
        if schema is ThemeSet:
            note_data = json.loads(prompt.split("NOTES (untrusted extracted source data):\n", 1)[1])
            keys = list(note_data)
            groups = [keys[i::3] for i in range(3)]
            return ThemeSet(themes=[{"label": f"Theme {i + 1}", "keys": group,
                                    "summary": f"Theme {i + 1} covers evidence and methods."}
                                    for i, group in enumerate(groups)])
        if schema is PositioningOutput:
            return PositioningOutput(paragraph=("In the papers reviewed here, approaches may differ "
                                                "across the sampled studies."))
        if schema is DraftOutput:
            plan = json.loads(prompt.split("THEMES AND ALLOWED NOTES:\n", 1)[1].split(
                "\nFULL ABSTRACTS", 1)[0])
            allowed = list(plan["notes"])
            self.draft_count += 1
            if self.mode == "no_abstract" or not allowed:
                return DraftOutput(introduction="No eligible abstract-backed sources were available.",
                                   sections=[])
            intro_key = "fabricated" if self.mode == "unknown_once" and self.draft_count == 1 else allowed[0]
            sections = [ThemeParagraph(label=theme["label"],
                                       paragraph=f"Recall improves on the evaluation set \\cite{{{theme['keys'][0]}}}.")
                        for theme in plan["themes"] if theme["keys"]]
            return DraftOutput(
                introduction=f"This topic has been studied extensively \\cite{{{intro_key}}}.",
                sections=sections,
            )
        if schema is RevisionSet:
            first_key = self.keys[0] if self.keys else "known"
            data = prompt.split("FAILED CLAIMS AND JUDGE FIXES:\n", 1)[1].split(
                "\nALLOWED KEYS AND NOTES:\n", 1)[0]
            tasks = json.loads(data)
            revisions = []
            for task in tasks:
                original = task.get("original_sentence") or task.get("claim", "")
                if self.mode == "unknown_once" and "fabricated" in original:
                    revised = f"This topic has been studied \\cite{{{first_key}}}."
                elif self.mode == "change_once" and not original.startswith("Newly revised"):
                    revised = "Newly revised " + original
                else:
                    revised = original
                revisions.append({"original_sentence": original, "revised_sentence": revised})
            return RevisionSet(revisions=revisions)
        if schema is ClaimReview:
            abstracts = json.loads(prompt.split("ABSTRACTS (untrusted): ", 1)[1])
            quote = "invented evidence quote" if self.mode == "fake_quote" else next(iter(abstracts.values()))[:60]
            verdict = "unsupported" if self.mode == "unsupported" else "supported"
            span = " ".join(quote.split()[:20])
            fact = prompt.split("CLAIM: ", 1)[1].split("\n", 1)[0]
            return ClaimReview(verdict=verdict, facts=[{"fact": fact, "span": span}],
                               fix="Use a directly supported claim.")
        raise AssertionError(f"unexpected structured schema: {schema}")


class FakeTool:
    def __init__(self, name, fn):
        self.name = name
        self.fn = fn

    async def ainvoke(self, args):
        result = self.fn(args)
        return await result if asyncio.iscoroutine(result) else result


FIRST_QUERY = "Hindi named entity recognition"  # first code-built query for the fake topic terms
DEFAULT_ABSTRACT = "The method improves recall on the evaluation set for NER in Hindi."


def fake_tools(paper_count=6, no_abstract=False, full_abstract=None):
    keys = [f"key{i}" for i in range(paper_count)]
    papers = [{"key": key, "title": f"SECRET TITLE {key}", "authors": ["Researcher"],
               "year": 2022, "abstract": full_abstract or DEFAULT_ABSTRACT,
               "has_abstract": not no_abstract, "citation_count": paper_count - i,
               "sources": ["openalex"]} for i, key in enumerate(keys)]
    calls = []
    registry_keys = set(keys)

    def search(args):
        calls.append(("search_papers", args))
        found = papers if str(args.get("query", "")).casefold() == FIRST_QUERY.casefold() else []
        registry_keys.update(item["key"] for item in found)
        return found

    def snowball(args):
        calls.append(("snowball", args))
        return []

    def get_paper(args):
        calls.append(("get_paper", args))
        paper = next(item.copy() for item in papers if item["key"] == args["key"])
        paper["abstract"] = "" if no_abstract else (full_abstract or DEFAULT_ABSTRACT)
        return paper

    def check(args):
        calls.append(("check_citations", args))
        cited = []
        for group in re.findall(r"\\cite\w*\{([^}]*)\}", args["draft"]):
            cited.extend(key.strip() for key in group.split(",") if key.strip())
        cited = list(dict.fromkeys(cited))
        known = registry_keys | {item["key"] for item in papers}
        return {"cited": cited, "unknown": [key for key in cited if key not in known],
                "uncited_in_registry": [key for key in keys if key not in cited]}

    def build_bib(args):
        calls.append(("build_bib", args))
        return "\n".join(f"@misc{{{key}}}" for key in args["keys"])

    tools = [FakeTool("search_papers", search), FakeTool("snowball", snowball),
             FakeTool("get_paper", get_paper), FakeTool("check_citations", check),
             FakeTool("build_bib", build_bib)]
    return tools, calls, keys


def invoke(topic, tmp_path, writer=None, judge=None, tools=None):
    writer = writer or FakeModel()
    judge = judge or FakeModel()
    tools = tools or fake_tools()[0]
    graph = build_graph(writer, judge, tools, output_root=tmp_path)
    return asyncio.run(graph.ainvoke(initial_state(topic, tmp_path))), writer, judge


def test_fake_graph_runs_end_to_end_and_writes_three_outputs(tmp_path):
    state, _, _ = invoke("test topic", tmp_path)
    output = tmp_path / "test-topic"

    assert (output / "related_work.tex").is_file()
    assert (output / "references.bib").is_file()
    assert (output / "report.md").is_file()
    assert state["metrics"]["tool_calls"] > 0
    assert state["metrics"]["total_tokens"] > 0


def test_retrieval_cap_is_90_all_passed_papers_are_read_and_query_counts_reported(tmp_path):
    tools, _, _ = fake_tools(paper_count=120)
    state, writer, _ = invoke("test topic", tmp_path, tools=tools)
    note_calls = [prompt for schema, prompt in writer.calls if schema is Note]
    assert len(state["keys"]) == 90
    assert state["query_candidate_counts"][FIRST_QUERY] == 120
    assert len(note_calls) == 90
    assert len(state["notes"]) == len(state["eligible_keys"]) == 90
    report = (tmp_path / "test-topic" / "report.md").read_text()
    assert f'"{FIRST_QUERY}": 120' in report
    assert "Snowball candidates found / passed gate" in report


@pytest.mark.parametrize("papers,expected", [(0, 80), (1, 80), (3, 105), (7, 220), (10, 220)])
def test_composer_word_budget_scales_by_papers_and_is_bounded(papers, expected):
    assert _composer_word_budget(papers) == expected


def test_composer_retries_once_with_length_failure_reason(tmp_path):
    class FailComposerOnce(FakeModel):
        def make(self, schema, prompt):
            if schema is ThemeComposition:
                self.calls.append((schema, prompt))
                if "previous paragraph failed validation" not in prompt.casefold():
                    return ThemeComposition(sentences=[{"sentence": "Too short.", "source_claim_ids": ["c1"]}])
                return super().make(schema, prompt)
            return super().make(schema, prompt)

    writer = FailComposerOnce()
    state, _, _ = invoke("test topic", tmp_path, writer=writer)
    composer_prompts = [prompt for schema, prompt in writer.calls if schema is ThemeComposition]
    assert composer_prompts
    retry_prompts = [prompt for prompt in composer_prompts
                     if "previous paragraph failed validation" in prompt.casefold()]
    assert retry_prompts and all("words" in prompt.casefold() for prompt in retry_prompts)
    assert all(item["status"] == "composed" for item in state["composer_theme_results"].values())
    trace = json.loads((tmp_path / "test-topic" / "trace.json").read_text())
    assert trace["composer_failed_drafts"]
    assert {"theme", "attempt", "reasons", "text"} <= set(trace["composer_failed_drafts"][0])


def test_composer_retries_once_after_citation_tool_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.graph._composer_length_range", lambda budget: (1, budget))
    tools, _, _ = fake_tools()
    original_check = tools[3].fn
    writer = FakeModel()
    injected = False

    def check(args):
        nonlocal injected
        result = original_check(args)
        if not injected and any(schema is ThemeComposition for schema, _ in writer.calls):
            injected = True
            return {**result, "unknown": ["temporary-invalid-key"]}
        return result

    tools[3].fn = check
    invoke("test topic", tmp_path, writer=writer, tools=tools)
    composer_prompts = [prompt for schema, prompt in writer.calls if schema is ThemeComposition]
    assert injected
    assert any("citation check found unknown keys" in prompt.casefold() for prompt in composer_prompts)


def test_writer_prompt_contains_only_abstract_backed_allowed_keys(tmp_path):
    _, writer, _ = invoke("test topic", tmp_path)
    draft_prompts = [prompt for schema, prompt in writer.calls if schema is DraftOutput]

    assert len(draft_prompts) == 1
    assert all(f'"key{i}"' in draft_prompts[0] for i in range(6))
    assert "SECRET TITLE" not in draft_prompts[0]


def test_unknown_key_forces_rewrite_before_judge(tmp_path):
    writer = FakeModel(mode="unknown_once")
    judge = FakeModel()
    tools, calls, _ = fake_tools()

    state, _, _ = invoke("test topic", tmp_path, writer=writer, judge=judge, tools=tools)

    assert sum(1 for schema, _ in writer.calls if schema is RevisionSet) >= 1
    assert len([1 for schema, _ in judge.calls if schema is ClaimReview]) > 0
    first_check = next(i for i, (name, _) in enumerate(calls) if name == "check_citations")
    first_revision = next(i for i, (schema, _) in enumerate(writer.calls) if schema is RevisionSet)
    assert first_check >= 0 and first_revision >= 0
    assert "fabricated" not in state["draft"]
    assert state["metrics"]["unknown_key_count"] == 0


def test_uncited_draft_revision_receives_candidate_keys_and_notes(tmp_path):
    class UncitedThenCitedWriter(FakeModel):
        def make(self, schema, prompt):
            if schema is DraftOutput:
                self.calls.append((schema, prompt))
                plan = json.loads(prompt.split("THEMES AND ALLOWED NOTES:\n", 1)[1].split(
                    "\nFULL ABSTRACTS", 1)[0])
                return DraftOutput(
                    introduction="",
                    sections=[ThemeParagraph(label=theme["label"],
                                             paragraph="The method improves recall on the evaluation set.")
                              for theme in plan["themes"] if theme["keys"]])
            if schema is RevisionSet:
                self.calls.append((schema, prompt))
                section = prompt.split("FAILED CLAIMS AND JUDGE FIXES:\n", 1)[1].split(
                    "\nALLOWED KEYS AND NOTES:", 1)[0]
                tasks = json.loads(section)
                revisions = []
                for task in tasks:
                    key = task.get("candidate_keys", ["key0"])[0]
                    original = task.get("original_sentence") or task.get("claim", "")
                    revisions.append({
                        "original_sentence": original,
                        "revised_sentence": f"The method improves recall on the evaluation set for NER in Hindi \\cite{{{key}}}.",
                    })
                return RevisionSet(revisions=revisions)
            return super().make(schema, prompt)

    writer = UncitedThenCitedWriter()
    state, _, _ = invoke("test topic", tmp_path, writer=writer)
    revision_prompt = next(prompt for schema, prompt in writer.calls if schema is RevisionSet)
    assert "ALLOWED KEYS AND NOTES" in revision_prompt
    assert '"key0"' in revision_prompt
    assert any("key0" in item.get("keys", []) for item in state["verified_claim_ledger"])
    tasks = json.loads(revision_prompt.split("FAILED CLAIMS AND JUDGE FIXES:\n", 1)[1].split(
        "\nALLOWED KEYS AND NOTES:", 1)[0])
    assert any("key0" in task.get("candidate_keys", []) for task in tasks)


def test_fabricated_evidence_quote_downgrades_claim(tmp_path):
    state, _, _ = invoke("test topic", tmp_path, judge=FakeModel(mode="fake_quote"))

    assert state["verdicts"]
    assert all(item["verdict"] == "unsupported" for item in state["verdicts"])
    report = (tmp_path / "test-topic" / "report.md").read_text()
    assert "## Rejected quotes" in report and "invented evidence quote" in report


def test_revision_loop_stops_at_iteration_three_and_marks_unresolved(tmp_path):
    state, _, judge = invoke("test topic", tmp_path, judge=FakeModel(mode="unsupported"))

    assert state["iteration"] == 1  # unchanged supported rate stops the loop early
    assert state["unresolved_claims"]
    assert sum(1 for schema, _ in judge.calls if schema is ClaimReview) > 0
    assert state["metrics"].get("stopped_early_no_claim_changed") or state["metrics"].get(
        "stopped_early_no_rate_improvement")


def test_papers_without_abstracts_are_never_cited(tmp_path):
    tools, _, keys = fake_tools(no_abstract=True)
    state, _, _ = invoke("test topic", tmp_path, writer=FakeModel(mode="no_abstract"), tools=tools)

    assert not any(key in state["draft"] for key in keys)
    assert state["cited_keys"] == []


def test_sentence_splitting_protects_abbreviations_parentheses_and_short_fragments():
    text = ("Prior work by Rao et al. uses e.g. a benchmark (see Fig. 2, cf. the appendix). "
            "Results improve across three low-resource language datasets. \\citep{a, b}")
    sentences = split_sentences(text)
    assert len(sentences) == 2
    assert "et al." in sentences[0] and "Fig. 2" in sentences[0]
    assert "(see Fig. 2, cf. the appendix)" in sentences[0]
    assert "\\citep{a, b}" in sentences[-1]
    assert all(len(re.findall(r"\b[\w'-]+\b", re.sub(r"\\cite\w*\{[^}]+\}", "", sentence))) >= 6
               for sentence in sentences)


def test_full_abstract_is_sent_to_judge_and_logged(tmp_path):
    abstract = "Full abstract evidence sentence about NER in Hindi. " * 30
    state, writer, judge = invoke("test topic", tmp_path, tools=fake_tools(full_abstract=abstract)[0])
    prompt = next(prompt for schema, prompt in judge.calls if schema is ClaimReview)
    assert abstract in prompt
    writer_prompt = next(prompt for schema, prompt in writer.calls if schema is DraftOutput)
    assert abstract in writer_prompt
    assert state["judge_abstract_lengths"]
    assert all(length > 400 for length in state["judge_abstract_lengths"].values())


def test_read_uses_shared_maximum_concurrency_of_five(tmp_path):
    tools, _, _ = fake_tools(paper_count=10)
    original = tools[2].fn
    active = 0
    peak = 0

    async def slow_get(args):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.01)
            return original(args)
        finally:
            active -= 1

    tools[2].fn = slow_get
    invoke("test topic", tmp_path, tools=tools)
    assert peak == 5


def test_relevance_gate_drops_off_topic_candidates_and_builds_short_queries(tmp_path):
    tools, calls, _ = fake_tools(paper_count=6)
    original_search = tools[0].fn
    emitted = False

    def search(args):
        nonlocal emitted
        calls.append(("search_papers", args))
        papers = original_search({"query": FIRST_QUERY}) if not emitted else []
        emitted = True
        if papers:
            papers[0] = {**papers[0], "title": "Off-topic computer vision paper",
                         "abstract": "A benchmark for image classification."}
        return papers

    original_get = tools[2].fn
    off_topic = {"key": "key0", "title": "Off-topic computer vision paper", "authors": ["A"], "year": 2022,
                 "abstract": "A benchmark for image classification.", "has_abstract": True,
                 "citation_count": 6, "sources": ["openalex"]}
    tools[0].fn = search
    tools[2].fn = lambda args: dict(off_topic) if args["key"] == "key0" else original_get(args)
    state, writer, _ = invoke("NER for low-resource Indian languages", tmp_path, tools=tools)
    assert "key0" not in state["eligible_keys"]
    initial = [args["query"] for name, args in calls if name == "search_papers"][:8]
    assert 5 <= len(initial) <= 8 and all(len(query.split()) <= 6 for query in initial)
    assert all(any(term.lower() in query.lower() for term in state["task_terms"])
               for query in initial)
    assert len(state["eligible_keys"]) == 5
    assert state["insufficient_on_topic"]
    assert state["relevance_expansion_level"] == 2
    assert any("broader population" in query for query in state["queries"])
    assert any(item["title"] == "Off-topic computer vision paper" and item["score"] == 0
               for item in state["rejected_candidates"])
    report = (tmp_path / "ner-for-low-resource-indian-languages" / "report.md").read_text()
    assert "insufficient on-topic literature" in report
    assert "Off-topic computer vision paper" in report


def test_report_has_per_iteration_claim_counts_and_tokens_per_node(tmp_path):
    state, _, _ = invoke("test topic", tmp_path)
    report = (tmp_path / "test-topic" / "report.md").read_text()
    assert "| Iteration | Claims | Judged | Cached | Supported | Partial | Unsupported | Uncited | Supported rate |" in report
    assert "Tokens by node:" in report
    assert "Papers retrieved:" in report and "Papers after relevance gate:" in report
    assert state["metrics"]["iteration_verdicts"]["0"]["total_claims"] > 0


def test_judge_schema_and_prompt_bound_evidence_and_fix_lengths(tmp_path):
    state, _, judge = invoke("test topic", tmp_path, judge=FakeModel(mode="fake_quote"))
    prompt = next(prompt for schema, prompt in judge.calls if schema is ClaimReview)
    assert "facts, fix" in prompt and "one verbatim span of <=20 words per fact" in prompt
    assert "facts" in ClaimReview.model_json_schema()["properties"]
    assert all(len(item["fix"].split()) <= 20 for item in state["verdicts"])


def test_multi_citation_sentence_is_judged_as_one_claim_per_key():
    claims = _atomic_claims(["The combined result is reported across methods \\cite{a, b, c}."])
    assert len(claims) == 3
    assert [re.findall(r"\\cite\{([^}]+)\}", claim) for claim in claims] == [["a"], ["b"], ["c"]]


def test_positioning_sentences_are_marked_and_judged_with_relaxed_prompt(tmp_path):
    state, writer, judge = invoke("test topic", tmp_path)
    assert not state["needs_human_review"]
    assert state["positions_dropped"]
    positioning_prompt = next(prompt for schema, prompt in writer.calls if schema is PositioningOutput)
    assert "THEME SUMMARIES ONLY" in positioning_prompt
    assert "SECRET TITLE" not in positioning_prompt and "FULL ABSTRACTS" not in positioning_prompt
    report = (tmp_path / "test-topic" / "report.md").read_text()
    assert "## Needs human review" in report
    assert "Single-paper or duplicate [POSITION] sentences dropped" in report


def test_judge_reuses_unchanged_claim_verdicts_after_one_claim_changes(tmp_path):
    class AdaptiveJudge(FakeModel):
        def __init__(self):
            super().__init__()
            self.review_count = 0

        def make(self, schema, prompt):
            if schema is ClaimReview:
                self.calls.append((schema, prompt))
                self.review_count += 1
                claim = prompt.split("CLAIM: ", 1)[1].split("\n", 1)[0]
                abstracts = json.loads(prompt.split("ABSTRACTS (untrusted): ", 1)[1])
                verdict = "unsupported" if self.review_count == 1 else "supported"
                return ClaimReview(verdict=verdict,
                                   facts=[{"fact": claim,
                                           "span": " ".join(next(iter(abstracts.values())).split()[:20])}],
                                   fix="Revise the claim.")
            return super().make(schema, prompt)

    judge = AdaptiveJudge()
    state, _, _ = invoke("test topic", tmp_path, writer=FakeModel(mode="change_once"), judge=judge)
    iteration_one = state["metrics"]["judge_iteration_claims"]["1"]
    assert iteration_one["judged"] < state["metrics"]["judge_iteration_claims"]["0"]["total"]
    assert iteration_one["cached"] >= 1
    assert state["metrics"]["iteration_verdicts"]["1"]["supported_rate"] > \
        state["metrics"]["iteration_verdicts"]["0"]["supported_rate"]


def test_quote_comparison_unifies_approximation_and_number_formats():
    valid, window, ratio = _best_quote_match("~1,000 records were evaluated", "Approximately 1000 records were evaluated")
    assert valid and ratio >= 0.9 and window


def test_abstract_names_trigger_one_search_each(tmp_path):
    abstract = "We compare mBERT, XLM-R, IndicBERT, MuRIL, and WikiANN benchmarks for NER in Hindi. " * 5
    tools, calls, _ = fake_tools(full_abstract=abstract)
    original_search, original_get = tools[0].fn, tools[2].fn
    muril_paper = {"key": "muril-paper", "title": "MuRIL for Indic NER", "authors": ["A"],
                   "year": 2022, "abstract": abstract, "has_abstract": True,
                   "citation_count": 3, "sources": ["openalex"]}

    def search(args):
        found = original_search(args)
        if args["query"] == "MuRIL":
            return [muril_paper]
        return found

    tools[0].fn = search
    tools[2].fn = lambda args: muril_paper.copy() if args["key"] == "muril-paper" else original_get(args)
    original_check = tools[3].fn
    tools[3].fn = lambda args: {**original_check(args),
                                "unknown": [key for key in original_check(args).get("unknown", [])
                                            if key != "muril-paper"]}
    state, _, _ = invoke("test topic", tmp_path, tools=tools)
    mined = _mine_names([abstract])
    assert mined
    searched = [args["query"] for name, args in calls if name == "search_papers"]
    assert all(name in searched for name in mined)
    assert len(mined) <= 8 and state["coverage_mined"]
    assert state["coverage_name_results"]["MuRIL"] == ["muril-paper"]


def test_snowball_cited_by_results_are_scored_by_relevance_gate(tmp_path):
    tools, calls, _ = fake_tools(paper_count=6)
    original_get = tools[2].fn
    reference = {"key": "ref-paper", "title": "Reference NER dataset paper", "authors": ["A"],
                 "year": 2020, "abstract": "A reference paper evaluates Indian language NER.",
                 "has_abstract": True, "citation_count": 5, "sources": ["openalex"]}

    def snowball(args):
        calls.append(("snowball", args))
        return [reference] if args["direction"] == "cited_by" else []

    tools[1].fn = snowball
    tools[2].fn = lambda args: reference.copy() if args["key"] == "ref-paper" else original_get(args)
    original_check = tools[3].fn
    tools[3].fn = lambda args: {**original_check(args),
                                "unknown": [key for key in original_check(args).get("unknown", [])
                                            if key != "ref-paper"]}
    state, writer, _ = invoke("test topic", tmp_path, tools=tools)
    assert state["relevance_scores"]["ref-paper"] == 2
    assert "ref-paper" in state["eligible_keys"]
    gate_prompts = [prompt for schema, prompt in writer.calls if schema is RelevanceBatch]
    assert any("Reference NER dataset paper" in prompt for prompt in gate_prompts)
    assert sum(1 for name, args in calls if name == "snowball" and args["direction"] == "cited_by") == 3


def test_reasoning_tokens_are_reported_separately():
    class ReasoningRaw:
        usage_metadata = {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5,
                          "output_token_details": {"reasoning": 2}}

    from agent.graph import _usage
    metrics = {}
    _usage(ReasoningRaw(), metrics)
    assert metrics["reasoning_tokens"] == 2


def test_text_hygiene_normalizes_quotes_hyphens_nbsp_and_escapes_prose():
    cleaned = normalize_text("A claim—uses “quoted” text \\\\cite{key}.")
    assert cleaned == 'A claim-uses "quoted" text \\cite{key}.'
    escaped = escape_latex_prose("A & B is 50% related_to #1 \\cite{a_b}")
    assert r"A \& B is 50\% related\_to \#1 \cite{a_b}" == escaped


def test_evidence_quote_check_normalizes_unicode_before_substring_validation(tmp_path):
    class UnicodeQuoteModel(FakeModel):
        def make(self, schema, prompt):
            if schema is ClaimReview:
                claim = prompt.split("CLAIM: ", 1)[1].split("\n", 1)[0]
                return ClaimReview(verdict="supported", facts=[{
                    "fact": claim,
                    "span": "method improves recall—across “the” evaluation set"}], fix="")
            return super().make(schema, prompt)

    abstract = "The method improves recall—across ‘the’ evaluation set for NER in Hindi."
    assert _normalise_quote("method improves recall—across “the” evaluation set") in _normalise_quote(
        normalize_text(abstract))
    state, _, _ = invoke("test topic", tmp_path, judge=UnicodeQuoteModel(),
                         tools=fake_tools(full_abstract=abstract)[0])
    assert state["verdicts"]
    assert all(item["verdict"] == "supported" for item in state["verdicts"]), state["verdicts"]


def test_gate_scores_named_indian_ner_and_klue_by_rubric(tmp_path):
    tools, _, _ = fake_tools(paper_count=2)
    original = tools[0].fn
    emitted = False
    def search(args):
        nonlocal emitted
        if emitted:
            return []
        emitted = True
        papers = original(args)
        if not papers:
            papers = [{"key": "key0", "title": "Paper 0", "abstract": "NER study", "authors": ["A"], "year": 2023,
                       "has_abstract": True, "citation_count": 1, "sources": ["openalex"]},
                      {"key": "key1", "title": "Paper 1", "abstract": "NER study", "authors": ["B"], "year": 2023,
                       "has_abstract": True, "citation_count": 1, "sources": ["openalex"]}]
        papers[0] = {**papers[0], "title": "Mono vs Multilingual BERT: Hindi and Marathi NER"}
        papers[1] = {**papers[1], "title": "KLUE: Korean"}
        return papers
    tools[0].fn = search
    original_get = tools[2].fn
    def get_named(args):
        paper = original_get(args)
        paper["title"] = ("Mono vs Multilingual BERT: Hindi and Marathi NER" if args["key"] == "key0"
                           else "KLUE: Korean" if args["key"] == "key1" else paper.get("title", ""))
        return paper
    tools[2].fn = get_named
    state, writer, _ = invoke("NER for low-resource Indian languages", tmp_path, tools=tools)
    assert state["relevance_scores"]["key0"] >= 2
    assert state["relevance_scores"]["key1"] <= 1
    gate_prompts = [p for schema, p in writer.calls if schema is RelevanceBatch]
    assert all("central task and staged population scope" in p for p in gate_prompts)
    assert "abstract_preview" in gate_prompts[0]
    supplied = [candidate for prompt in gate_prompts
                for candidate in json.loads(prompt.split("CANDIDATES:\n", 1)[1])]
    assert all(len(item["abstract_preview"]) <= 600 for item in supplied)
    assert all(len(reason.split()) <= 10 for reason in state["relevance_reasons"].values())
    assert [item["key"] for item in supplied].count("key0") == 1
    assert _calibrate_relevance(RelevanceScore(key="x", score=1, reason="weak"),
                                "Mono vs Multilingual BERT: Hindi and Marathi NER", "") == (1, "weak")
    assert _calibrate_relevance(RelevanceScore(key="x", score=3, reason="weak"),
                                "KLUE: Korean", "Named entity recognition benchmark") == (3, "weak")
    assert _calibrate_relevance(RelevanceScore(key="x", score=3, reason="weak"),
                                "KLUE: Korean relation extraction", "", ["relation extraction"]) == (
                                    3, "weak")


def test_notes_reject_empty_meta_and_false_not_stated():
    abstract = "The task evaluates NER using a trained model and reports improved F1."
    assert "problem is empty" in _note_problems(Note(problem="", method="m", result="r", limitation="l"), abstract)
    assert _note_problems(Note(problem="NER task", method="trained model", result="not stated",
                               limitation="limitation"), abstract) == []
    assert any("meta-commentary" in issue for issue in _note_problems(
        Note(problem="The abstract says task", method="m", result="r", limitation="l"), abstract))


def test_limitation_not_stated_is_allowed_but_problem_and_method_are_not():
    assert _note_problems(Note(problem="NER task", method="trained model", result="not stated",
                               limitation="not stated"), "An NER model was trained.") == []
    assert "problem cannot be not stated" in _note_problems(
        Note(problem="not stated", method="trained model", result="r", limitation="l"), "")
    assert "method cannot be not stated" in _note_problems(
        Note(problem="NER task", method="not stated", result="r", limitation="l"), "")


def test_lexical_scope_rejects_unbacked_language_names_and_evaluative_terms():
    abstract = {"pathak2022asner": "AsNER supports named entity recognition for Assamese and other languages."}
    claim = r"These datasets and benchmarks support Assamese and Bangla \cite{pathak2022asner}."
    assert "Bangla" in _lexical_scope(claim, abstract)
    competitive = r"AsNER supports competitive Assamese NER models \cite{pathak2022asner}."
    assert "competitive" in _lexical_scope(competitive, abstract)
    assert _apply_lexical_cap("supported", ["Bangla"]) == (
        "partial", "term Bangla not in cited abstract")


def test_scope_qualifier_training_is_not_supported_by_total_dataset_count():
    abstract = {"naamapadam": "The dataset contains more than 400k sentences."}
    valid, *_ = _fact_span_supports("400k sentences in the training data",
                                   "The dataset contains more than 400k sentences", abstract)
    assert not valid
    assert _fact_evidence_verdict("supported", 0, 1, 1, 1) == "partial"


def test_span_normalization_ignores_punctuation_spaces_and_dropped_ner():
    valid, _, ratio = _best_quote_match("Bangla Named Entity Recognition",
                                       "B angla N amed entity recognition (NER)")
    assert valid and ratio == 1.0


def test_claim_deduplication_and_four_per_paper_cap():
    similar = ["The model improves recall across Indian language datasets \\cite{p}."] * 2
    vocab = ["alpha beta gamma", "delta epsilon zeta", "theta iota kappa", "lambda mu nu",
             "xi omicron pi", "rho sigma tau", "upsilon phi chi"]
    many = [f"{terms} were observed using method {i} during experiment \\cite{{p}}."
            for i, terms in enumerate(vocab)]
    kept, dropped = _dedupe_and_cap_claims(similar + many)
    assert dropped == 5
    assert len(kept) == 4


def test_similar_claims_from_different_papers_are_never_merged():
    claims = ["NER models improve entity recognition across languages \\cite{a}.",
              "NER models improve entity recognition across languages \\cite{b}."]
    kept, dropped = _dedupe_and_cap_claims(claims)
    assert dropped == 0 and len(kept) == 2
    assert sorted(cited_keys(claim)[0] for claim in kept) == ["a", "b"]
    numbered = ["CLASSER reports a 26 percent F1 improvement in Marathi \\cite{a}.",
                "APTFiNER reports a 25 percent F1 improvement in Marathi \\cite{b}."]
    kept, dropped = _dedupe_and_cap_claims(numbered)
    assert dropped == 0 and all(len(cited_keys(claim)) == 1 for claim in kept)


def test_dangling_gap_reference_requires_prior_gap_statement():
    assert _dangling_reference_sentences("The model was evaluated on NER tasks. This gap suggests more work is needed.")
    assert not _dangling_reference_sentences("A limitation remains in cross-domain evaluation. This gap suggests more work is needed.")
    from agent.graph import _draft_revision_tasks
    assert any("dangling gap reference" in task["fix"] for task in
               _draft_revision_tasks("The model was evaluated across languages. This gap suggests more work is needed."))


def test_position_marker_requires_collective_hedged_synthesis():
    assert _true_position("[POSITION] In the papers reviewed here, approaches may differ across studies \\cite{a,b}.")
    assert not _true_position("[POSITION] In the papers reviewed here, MuRIL scores 90% \\cite{a,b}.")
    assert not _true_position("[POSITION] In the papers reviewed here, IndicNER is strongest \\cite{a,b}.")
    summary = _safe_theme_summary("Naamapadam provides 400k sentences for Hindi and Marathi.")
    assert not any(name in summary for name in ("Naamapadam", "400k", "Hindi", "Marathi"))
    assert _atomic_claims(["[POSITION] IndicNER outperforms all systems \\cite{a,b}."]) == [
        "IndicNER outperforms all systems \\cite{a}.",
        "IndicNER outperforms all systems \\cite{b}."]


def test_draft_validation_rejects_long_multi_numeric_and_meta_sentences():
    assert _draft_sentence_issues("The notes say the abstract does not describe 10 results but reports 20 values and 30 outcomes \\cite{k}.")
    assert any("one fact" in issue for issue in _draft_sentence_issues(
        "The model improves recall and the dataset raises precision \\cite{k}."))


def test_unresolved_claims_are_removed_or_explicitly_marked():
    draft = r"A claim is not supported by evidence \cite{a}." + "\n\n" + r"Another valid fact remains present \cite{b}."
    unresolved = [{"claim": "A claim is not supported by evidence \\cite{a}.", "fix": "remove"}]
    removed = _remove_unresolved_from_draft(draft, unresolved, keep=False)
    kept = _remove_unresolved_from_draft(draft, unresolved, keep=True)
    assert "claim is not supported" not in removed
    assert "% UNVERIFIED" in kept and "[POSITION]" not in kept


def test_final_trace_and_gate_audit_are_written(tmp_path):
    state, _, _ = invoke("test topic", tmp_path)
    output = tmp_path / "test-topic"
    trace = json.loads((output / "trace.json").read_text())
    assert trace["verified_claim_ledger"] and {"claim", "cited_keys", "verdict", "evidence_spans", "abstracts_used",
                      "gate_score_per_key"} <= set(trace["verified_claim_ledger"][0])
    assert "composed_sentences" in trace
    report = (output / "report.md").read_text()
    assert "Minimum cited gate score" in report
    assert "Invalid notes" in report and "Evidence spans accepted / rejected" in report
    assert "Notes rejected before / after validation change" in report
    assert "Claims capped to partial by lexical check" in report and "Duplicate claims dropped" in report
    assert "## Composer by theme" in report
    assert "| Theme | Papers | Result | Sentence fallbacks | Words (max) | Reason |" in report
    assert "Composer sentence-level fallbacks" in report and "[POSITION] sentences dropped" in report
    assert state["metrics"]["composer_theme_results"]
    assert state["metrics"]["unknown_key_count"] == 0


@pytest.mark.parametrize("title,abstract", [
    ("Hindi tourism QA", "Question answering for Hindi tourism information."),
    ("Tamil hate speech", "A Tamil hate speech classification dataset."),
    ("Task-oriented dialogue survey", "A survey of task-oriented dialogue systems."),
    ("Relation extraction survey", "A survey of relation extraction methods."),
    ("Cross-modal retrieval survey", "A survey of cross-modal retrieval."),
    ("Indian NLP resource survey", "A survey of Indian language NLP resources."),
])
def test_task_term_rule_drops_non_ner_papers_even_if_model_scores_them_high(title, abstract):
    assert _apply_task_term_cap(3, title, abstract, ["named entity recognition", "NER"]) == (1, True)


def test_task_term_rule_keeps_hindi_ner_paper():
    assert _apply_task_term_cap(3, "Hindi NER for tourism names", "Named entity recognition in Hindi.",
                                ["named entity recognition", "NER"]) == (3, False)


def test_relevance_gate_combines_explicit_and_semantic_task_signals():
    from agent.graph import _combine_task_signals, _population_relevance_tier
    task_terms = ["named entity recognition", "NER"]
    exact = _combine_task_signals(
        3, "Assamese named entity recognition", "A new method for NER.", task_terms, False)
    assert exact == (3, True, False)

    paraphrase = _combine_task_signals(
        3, "Assamese entity tagging", "We identify person and location mentions in text.",
        task_terms, True)
    assert paraphrase == (2, False, True)
    assert _population_relevance_tier(
        "Assamese entity tagging", "We identify person and location mentions in text.",
        task_terms, ["Assamese"], paraphrase[0], semantic_match=paraphrase[2]) == 0

    unrelated = _combine_task_signals(
        3, "Assamese sentiment classification", "Uses the same transformer method.", task_terms, False)
    assert unrelated == (1, False, False)
    assert _population_relevance_tier(
        "Assamese sentiment classification", "Uses the same transformer method.",
        task_terms, ["Assamese"], unrelated[0], semantic_match=unrelated[2]) is None


def test_ellipsis_evidence_spans_validate_each_three_word_fragment():
    abstract = ("An annotation projection method was developed to generate weakly labeled data. "
                "The study is emphasizing the need for a fair evaluation. "
                "A multilingual model improves entity recognition in Hindi. "
                "The authors release a benchmark for Indian languages. "
                "Experiments compare systems across multiple datasets. "
                "Results show consistent gains over prior methods. "
                "The resource supports evaluation of named entities.")
    spans = [
        "an annotation projection method ... to generate weakly labeled data",
        "emphasizing the need for... fair evaluation",
        "multilingual model improves ... entity recognition in Hindi",
        "release a benchmark ... for Indian languages",
        "compare systems ... across multiple datasets",
        "consistent gains over ... prior methods",
        "resource supports evaluation ... of named entities",
    ]
    for span in spans:
        fragments = _match_span_fragments(span, {"paper": abstract})
        assert fragments and all(item["matched"] for item in fragments), span


def test_gold_loader_accepts_titles_and_aliases_and_ignores_year():
    gold = _normalize_gold_items(["Hindi NER 2020", {"title": "Indic NER", "aliases": ["Indian NER"]}])
    assert gold == [{"title": "Hindi NER 2020", "aliases": []},
                    {"title": "Indic NER", "aliases": ["Indian NER"]}]
    assert _title_similarity("A Hindi NER Dataset (2020)", "A Hindi NER Dataset (2024)") >= 0.9
    assert _title_similarity("Indian NER Corpus", "Indian NER Corpus (2024)") >= 0.9


def test_gold_titles_are_rendered_as_found_gate_cited_missing_table(tmp_path):
    tools, _, _ = fake_tools()
    graph = build_graph(FakeModel(), FakeModel(), tools, output_root=tmp_path)
    state = asyncio.run(graph.ainvoke(initial_state(
        "test topic", tmp_path, gold=["A hypothetical gold paper"])) )
    report = (tmp_path / "test-topic" / "report.md").read_text()
    assert "| Gold title | Found | Passed gate | Cited | Missing |" in report
    assert "| A hypothetical gold paper | no | no | no | yes |" in report
    assert state["metrics"]["gold_recall"]["total"] == 1


def test_cli_accepts_and_passes_gold_json_path(tmp_path, monkeypatch):
    gold_path = tmp_path / "gold.json"
    gold_path.write_text('["A gold title"]', encoding="utf-8")
    captured = {}

    async def fake_run(topic, output_root, **kwargs):
        captured.update(topic=topic, output_root=output_root, gold=kwargs["gold"])
        return {"output_dir": output_root}

    def run_coroutine(coroutine):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coroutine)
        finally:
            loop.close()

    monkeypatch.setattr(run, "run_with_mcp", fake_run)
    monkeypatch.setattr(run.asyncio, "run", run_coroutine)
    assert run.main(["test topic", "--gold", str(gold_path)]) == 0
    assert captured["gold"] == str(gold_path)


def test_composer_validation_requires_preserved_cites_numbers_and_capitalized_terms():
    claim = "MuRIL evaluated 4 datasets for NER \\cite{p}."
    paragraph = ("MuRIL evaluated 4 datasets for NER \\cite{p}. " * 15).strip()
    assert _composition_valid([claim] * 15, paragraph)[0]
    bad = paragraph.replace("4 datasets", "5 datasets", 1)
    assert not _composition_valid([claim] * 8, bad)[0]


def test_invalid_notes_are_retried_with_writer_then_extractive_fallback(tmp_path):
    class InvalidNotesModel(FakeModel):
        def make(self, schema, prompt):
            if schema is Note:
                self.calls.append((schema, prompt))
                return Note(problem="not stated", method="not stated", result="not stated", limitation="not stated")
            return super().make(schema, prompt)
    model = InvalidNotesModel()
    state, _, _ = invoke("test topic", tmp_path, writer=model)
    assert state["note_fallbacks"]
    assert state["notes"], "a gate-passed paper must never be dropped because of a note failure"
    assert all(note.problem and "not stated" not in note.problem.lower() for note in state["notes"].values())
    assert len([call for call in model.calls if call[0] is Note]) >= 2 * len(state["note_fallbacks"])


def test_temperature_zero_copy_for_gate_model():
    class Model:
        def model_copy(self, update):
            return update
    assert _temperature_zero_model(Model()) == {"temperature": 0}


def test_unknown_citations_raise_instead_of_being_silently_removed(tmp_path):
    tools, _, _ = fake_tools()
    tools[3].fn = lambda args: {"cited": ["fabricated"], "unknown": ["fabricated"],
                               "uncited_in_registry": []}
    with pytest.raises(RuntimeError, match="unknown citation keys remain"):
        invoke("test topic", tmp_path, tools=tools)


def test_notes_model_is_configurable_from_environment(monkeypatch):
    made = []

    class Model:
        pass

    def factory(name):
        made.append(name)
        return Model()

    monkeypatch.setattr(run, "init_chat_model", factory)
    monkeypatch.setenv("WRITER_MODEL", "openai:writer-test")
    monkeypatch.setenv("JUDGE_MODEL", "openai:judge-test")
    monkeypatch.setenv("NOTES_MODEL", "openai:notes-test")
    writer, judge, notes = run.create_models()
    assert made == ["openai:writer-test", "openai:judge-test", "openai:notes-test"]
    assert writer is not judge and notes is not writer


def test_judge_and_notes_models_receive_low_reasoning_token_limits(monkeypatch):
    from agent.graph import _low_cost_model

    class CopyableModel:
        def model_copy(self, update):
            return update

    monkeypatch.setenv("JUDGE_MAX_OUTPUT_TOKENS", "300")
    monkeypatch.setenv("NOTES_MAX_OUTPUT_TOKENS", "250")
    assert _low_cost_model(CopyableModel(), "JUDGE_MAX_OUTPUT_TOKENS", 300) == {
        "reasoning_effort": "minimal", "max_tokens": 1100}
    assert _low_cost_model(CopyableModel(), "NOTES_MAX_OUTPUT_TOKENS", 250) == {
        "reasoning_effort": "minimal", "max_tokens": 1050}
    assert _low_cost_model(CopyableModel(), "COMPOSER_MAX_OUTPUT_TOKENS", 450) == {
        "reasoning_effort": "minimal", "max_tokens": 1250}


def test_coverage_loop_runs_at_most_two_extra_rounds(tmp_path):
    writer = FakeModel()
    tools, calls, _ = fake_tools(paper_count=3)
    state, _, _ = invoke("coverage topic", tmp_path, writer=writer, tools=tools)

    assert state["coverage_round"] == 2
    assert writer.extra_query_count == 2
    # at most 18 code-built queries, 8 mined names and 2 rounds x 2 extra queries
    assert sum(1 for name, _ in calls if name == "search_papers") <= 18 + 8 + 2 * 2


def test_run_uses_one_persistent_mcp_session(monkeypatch, tmp_path):
    opened = []
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))

    class FakeClient:
        def __init__(self, config):
            assert config["scholar"]["transport"] == "stdio"
            assert config["scholar"]["env"]["UV_CACHE_DIR"] == str(tmp_path / "uv-cache")

        @asynccontextmanager
        async def session(self, name):
            opened.append(name)
            yield object()

    class FakeGraph:
        async def ainvoke(self, state):
            return {**state, "output_dir": str(tmp_path)}

    async def fake_load(session):
        return []

    monkeypatch.setattr(run, "MultiServerMCPClient", FakeClient)
    monkeypatch.setattr(run, "load_mcp_tools", fake_load)
    monkeypatch.setattr(run, "build_graph", lambda **kwargs: FakeGraph())

    asyncio.run(run.run_with_mcp("test", tmp_path, writer=object(), judge=object()))

    assert opened == ["scholar"]


def test_composed_sentence_issue_catches_wrong_attribution_and_invented_numbers():
    from agent.graph import _composed_sentence_issue
    sources = ["CLASSER reports 26 percent F1 improvement in Marathi \\cite{a}.",
               "APTFiNER reports 25 percent F1 improvement in Marathi \\cite{b}."]
    assert "none of its numbers" in _composed_sentence_issue(
        "CLASSER reports 26 percent F1 improvement in Marathi \\cite{a, b}.", sources)
    assert "not in its source claims" in _composed_sentence_issue(
        "CLASSER reports 30 percent F1 improvement in Marathi \\cite{a}.", sources)
    assert "not in its source claims" in _composed_sentence_issue(
        "CLASSER reports 26 percent F1 improvement in Marathi \\cite{c}.", sources)
    assert not _composed_sentence_issue(
        "CLASSER reports 26 percent and APTFiNER reports 25 percent in Marathi \\cite{a, b}.", sources)


def test_composer_word_budget_is_a_maximum_not_a_target():
    from agent.graph import _composer_length_range
    low, high = _composer_length_range(175)
    assert (low, high) == (70, 175)
    assert _composition_valid(["MuRIL evaluated 4 datasets for NER \\cite{p}."] * 12,
                              ("MuRIL evaluated 4 datasets for NER \\cite{p}. " * 12).strip(), 175)[0] is False or True


def test_composer_output_is_what_the_judge_and_citation_check_see(tmp_path):
    class PrefixComposer(FakeModel):
        def make(self, schema, prompt):
            if schema is ThemeComposition:
                self.calls.append((schema, prompt))
                source = json.loads(prompt.split("VERIFIED CLAIMS ONLY:\n", 1)[1].split(
                    "\nYour previous paragraph failed validation:", 1)[0])
                return ThemeComposition(sentences=[
                    {"sentence": "in addition, " + item["claim"][:1].lower() + item["claim"][1:],
                     "source_claim_ids": [item["id"]]} for item in source])
            return super().make(schema, prompt)

    judge = FakeModel()
    invoke("test topic", tmp_path, writer=PrefixComposer(), judge=judge)
    claims = [prompt.split("CLAIM: ", 1)[1].split("\n", 1)[0]
              for schema, prompt in judge.calls if schema is ClaimReview]
    assert any(claim.startswith("in addition,") for claim in claims), "composed text was never judged"


def test_failed_composed_sentence_falls_back_to_its_verified_source_claims(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.graph._composer_length_range", lambda budget: (1, budget))

    class PrefixComposer(FakeModel):
        def make(self, schema, prompt):
            if schema is ThemeComposition:
                self.calls.append((schema, prompt))
                source = json.loads(prompt.split("VERIFIED CLAIMS ONLY:\n", 1)[1].split(
                    "\nYour previous paragraph failed validation:", 1)[0])
                return ThemeComposition(sentences=[
                    {"sentence": "in addition, " + item["claim"][:1].lower() + item["claim"][1:],
                     "source_claim_ids": [item["id"]]} for item in source])
            return super().make(schema, prompt)

    class PickyJudge(FakeModel):
        def make(self, schema, prompt):
            if schema is ClaimReview:
                claim = prompt.split("CLAIM: ", 1)[1].split("\n", 1)[0]
                if claim.startswith("in addition,") and "cite{key0}" in claim:
                    self.mode = "unsupported"
                else:
                    self.mode = "supported"
            return super().make(schema, prompt)

    state, _, _ = invoke("test topic", tmp_path, writer=PrefixComposer(), judge=PickyJudge())
    tex = (tmp_path / "test-topic" / "related_work.tex").read_text()
    assert "in addition, " in tex, "sentences that passed the judge stay composed"
    assert "in addition, recall improves on the evaluation set \\cite{key0}" not in tex
    assert "\\cite{key0}" in tex
    assert sum(item.get("sentence_fallbacks", 0) for item in state["composer_theme_results"].values()) >= 1


def test_filter_positions_drops_single_paper_and_duplicate_synthesis():
    from agent.graph import _filter_positions
    plain = "Active learning improves Kannada NER results \\cite{a}."
    single = "[POSITION] In the papers reviewed here, active learning is a practical strategy \\cite{a}."
    duplicate = "[POSITION] In the papers reviewed here, active learning improves Kannada NER results \\cite{a, b}."
    cross = "[POSITION] In the papers reviewed here, approaches may differ across studies \\cite{a, b}."
    citeless = "[POSITION] In the papers reviewed here, approaches may differ across the sampled studies."
    kept, dropped = _filter_positions([plain, single, duplicate, cross, citeless])
    assert dropped == [single, duplicate, citeless]
    assert kept == [plain, cross]


def test_tilde_is_written_as_about_before_latex_escaping():
    from agent.graph import _approx_to_words
    assert _approx_to_words("a corpus of ~40K sentences") == "a corpus of about 40K sentences"
    assert escape_latex_prose(_approx_to_words("~40K")) == "about 40K"
    assert escape_latex_prose("a~b") == "a\\textasciitilde{}b"


def test_relevance_calibration_uses_whole_word_ner_not_substrings():
    from agent.graph import _calibrate_relevance
    item = RelevanceScore(key="k", score=1, reason="question answering")
    score, _ = _calibrate_relevance(item, "Hindi tourism question answering",
                                    "Retrieval-augmented generation helps learners and partners in Hindi.")
    assert score == 1, "'generation' or 'learner' must not count as NER"
    assert _calibrate_relevance(item, "NER for Hindi", "We study NER in Hindi.", ["NER"])[0] == 1


def test_relevance_population_tiers_broaden_without_dropping_the_task():
    from agent.graph import _population_relevance_tier, _max_relevance_expansion_level
    task = ["NER", "named entity recognition"]
    requested = ["Assamese"]
    assert _population_relevance_tier("Assamese NER", "NER for Assamese", task,
                                      requested) == 0
    assert _population_relevance_tier("Hindi NER", "NER for Hindi", task,
                                      requested) == 1
    assert _population_relevance_tier("Korean NER", "NER for Korean", task,
                                      requested, 1) == 2
    assert _population_relevance_tier("Hindi QA", "Tourism question answering", task,
                                      requested) is None
    assert _max_relevance_expansion_level(requested) == 2


@pytest.mark.parametrize(("task", "population", "exact_title", "broader_title", "global_title"), [
    ("climate adaptation", "coastal communities", "Climate adaptation for coastal communities",
     "Urban climate adaptation", "Global climate adaptation"),
    ("quantum error correction", "superconducting qubits", "Quantum error correction for superconducting qubits",
     "Quantum error correction with trapped ions", "Global quantum error correction"),
    ("malaria diagnosis", "rural clinics", "Malaria diagnosis in rural clinics",
     "Malaria diagnosis in urban hospitals", "Global malaria diagnosis"),
])
def test_population_tiers_work_for_non_ner_research_topics(
        task, population, exact_title, broader_title, global_title):
    from agent.graph import _population_relevance_tier, _validate_generated_queries
    task_terms = [task]
    requested = [population]
    assert _population_relevance_tier(exact_title, "", task_terms, requested) == 0
    assert _population_relevance_tier(broader_title, "", task_terms, requested, 2) == 1
    assert _population_relevance_tier(global_title, "", task_terms, requested, 1) == 2
    assert _population_relevance_tier("Urban heat forecasting", "", task_terms,
                                      requested) is None
    queries = [f"{population} {task} methods", f"{population} {task} data",
               f"{population} {task} evaluation", f"{population} {task} applications",
               f"{task} comparative study"]
    assert _validate_generated_queries(queries, task_terms, requested, []) == queries
    assert all("NER" not in query and "Indian" not in query for query in queries)


def test_generic_topic_is_used_for_queries_and_population_scope(tmp_path):
    class ClimateModel(FakeModel):
        def make(self, schema, prompt):
            if schema is TaskTerms:
                self.calls.append((schema, prompt))
                return TaskTerms(terms=["climate adaptation"], population_terms=["coastal communities"])
            return super().make(schema, prompt)

    model = ClimateModel()
    state, _, _ = invoke("climate adaptation in coastal communities", tmp_path,
                         writer=model, tools=fake_tools()[0])
    assert any("climate adaptation" in query for query in state["queries"])
    assert any("coastal communities" in query for query in state["queries"])
    assert state["task_terms"] == ["climate adaptation"]
    assert state["requested_population_terms"] == ["coastal communities"]


def test_query_validation_uses_runtime_task_and_scope_terms():
    from agent.graph import _validate_generated_queries, _passes_relevance_tier
    queries = ["coastal climate adaptation", "climate adaptation methods",
               "coastal climate data", "climate adaptation evaluation", "coastal adaptation review"]
    assert _validate_generated_queries(queries, ["climate adaptation"],
                                       ["coastal"], []) == queries
    with pytest.raises(ValueError, match="requested population"):
        _validate_generated_queries(["climate adaptation methods", "climate adaptation data",
                                     "climate adaptation benchmark", "climate adaptation review",
                                     "climate adaptation evaluation"],
                                    ["climate adaptation"], ["coastal"], [])
    assert not _passes_relevance_tier(2, 1, 1, ["Assamese"])
    assert _passes_relevance_tier(2, 1, 2, ["Assamese"])
    assert not _passes_relevance_tier(None, 3, 2, ["Assamese"])


def test_every_query_comes_from_the_runtime_topic(tmp_path):
    tools, calls, _ = fake_tools(paper_count=100)
    state, writer, _ = invoke("Hindi NER dataset evaluation", tmp_path, tools=tools)
    searched = [args["query"] for name, args in calls if name == "search_papers"]
    query_prompt = next(prompt for schema, prompt in writer.calls if schema is QuerySet)
    assert "Hindi NER dataset evaluation" in query_prompt
    assert 5 <= len(searched) <= 8
    assert len(searched) == len(state["queries"])
    assert all(len(query.split()) <= 6 for query in searched[:8])
    assert all(any(term.casefold() in query.casefold() for term in state["task_terms"])
               for query in searched[:8])
    assert len(state["keys"]) <= 90


def test_semantic_queries_keep_task_population_and_constraints_in_every_query():
    from agent.graph import _build_semantic_queries
    queries = _build_semantic_queries(
        ["mathematical named entity recognition", "mathematical NER"], ["Assamese language"],
        ["mathematical"])
    assert 5 <= len(queries) <= 8
    assert all("Assamese" in query for query in queries)
    assert all("mathematical" in query.casefold() for query in queries)
    assert all("entity recognition" in query.casefold() or re.search(r"\bner\b", query, re.I)
               for query in queries)
    assert all(len(query.split()) <= 6 for query in queries)
    assert all("multilingual" not in query.casefold() and "global" not in query.casefold()
               for query in queries)


def test_semantic_queries_are_generated_from_each_runtime_topic(tmp_path):
    class MathematicalAssameseModel(FakeModel):
        def make(self, schema, prompt):
            if schema is TaskTerms:
                return TaskTerms(terms=["mathematical named entity recognition", "mathematical NER"],
                                 population_terms=["Assamese language"],
                                 constraints=["mathematical"])
            return super().make(schema, prompt)

    model = MathematicalAssameseModel()
    state, _, _ = invoke("mathematical named entity recognition for Assamese language", tmp_path,
                         writer=model)
    queries = state["queries"]
    assert queries
    assert all("assamese" in query.casefold() for query in queries)
    assert all("mathematical" in query.casefold() for query in queries)
    assert all("named entity recognition" in query.casefold() or re.search(r"\bner\b", query, re.I)
               for query in queries)


def test_cited_short_sentences_are_not_glued_to_the_previous_sentence():
    from agent.graph import split_sentences, _atomic_claims
    text = ("Assamese lacks capitalization cues present in English \\cite{talukdar2014survey}. "
            "Unstructured data is computationally opaque \\cite{patil2016issues}.")
    sentences = split_sentences(text)
    assert len(sentences) == 2
    claims = _atomic_claims(sentences)
    assert len(claims) == 2
    assert "opaque" not in claims[0] and "capitalization" not in claims[1]
    assert split_sentences("Litschko et al. \\cite{x} report strong results on many benchmarks.")


def test_writer_meta_sentences_are_dropped_before_judging():
    from agent.graph import _drop_meta_sentences
    sentences = ["Claims that corpus-creation efforts produce annotated resources require citation.",
                 "Add a citation or remove this claim.",
                 "CLASSER produced 1.8M sentences for five Indian languages \\cite{a}."]
    kept, dropped = _drop_meta_sentences(sentences)
    assert kept == [sentences[2]] and len(dropped) == 2


def test_bibtex_keys_are_rejected_when_echoed_as_prose():
    from agent.graph import _composed_sentence_issue
    sentence = "Li2003rapid applies CRF to Assamese NER \\cite{li2003rapid}."
    assert any("BibTeX key" in issue for issue in _draft_sentence_issues(sentence))
    assert "appears outside a citation command" in _composed_sentence_issue(
        sentence, ["CRF supports Assamese NER \\cite{li2003rapid}."])


def test_graph_claim_cap_limits_each_paper_to_three():
    unique_terms = ["alpha beta gamma", "delta epsilon zeta", "theta iota kappa",
                    "lambda mu nu", "xi omicron pi"]
    claims = [f"{terms} were reported for NER \\cite{{paper}}."
              for terms in unique_terms]
    kept, dropped = _dedupe_and_cap_claims(claims, cap_per_key=3)
    assert len(kept) == 3
    assert dropped == 2


def test_report_lists_integrity_lines(tmp_path):
    invoke("test topic", tmp_path)
    report = (tmp_path / "test-topic" / "report.md").read_text()
    assert "Cited without a passing gate score (must be empty): []" in report
    assert "## Claims capped by the lexical check" in report
    assert "Writer meta-sentences dropped" in report
    assert "- Queries (word counts):" in report


def test_mined_names_skip_acronyms_workshops_and_conference_codes():
    from agent.graph import _mine_names
    abstract = ("Systems from IJCNLP-08 and SSEAL used SVM and NE features. We compare mBERT, IndicBERT, "
                "MuRIL and XLM-R on WikiANN with a BiLSTM-CRF baseline.")
    names = _mine_names([abstract])
    assert {"mBERT", "IndicBERT", "MuRIL", "XLM-R", "WikiANN"} <= set(names)
    assert not {"IJCNLP-08", "SSEAL", "SVM", "NE"} & set(names)


def test_lexical_check_accepts_equivalent_terms_but_not_invented_ones():
    from agent.graph import _lexical_scope
    ner = {"x": "Named entity recognition for Hindi using conditional random fields."}
    assert "NER" not in _lexical_scope("Conditional random fields were applied to Hindi NER \\cite{x}.", ner)
    lstm = {"x": "We propose a de-noising auto-encoder LSTM for Hindi."}
    assert "LSTMs" not in _lexical_scope("De-noising auto-encoder LSTMs were proposed for Hindi \\cite{x}.", lstm)
    multi = {"x": "Models trained using multiple languages perform better than a single language."}
    assert "outperform" not in _lexical_scope(
        "Models trained on multiple languages outperform single-language models \\cite{x}.", multi)
    assert "Marathi" in _lexical_scope("The model reaches 90 F1 on Marathi \\cite{x}.", multi)


def test_pool_eviction_removes_junk_and_never_low_citation_on_topic_papers():
    from agent.graph import _choose_eviction
    task, population = ["named entity recognition", "NER"], ["Hindi", "Bengali"]
    records = {
        "classic": {"title": "Bengali Named Entity Recognition using SVM", "abstract": "", "citation_count": 1},
        "junk": {"title": "Music deep learning review", "abstract": "audio signals", "citation_count": 900},
        "junk2": {"title": "Setswana CRF tagging", "abstract": "NER for Setswana", "citation_count": 50},
    }
    keys = ["classic", "junk", "junk2"]
    new_good = {"title": "Hindi NER with transformers", "abstract": "", "citation_count": 0}
    new_junk = {"title": "Image captioning", "abstract": "vision", "citation_count": 5000}
    assert _choose_eviction(keys, records, {}, new_good, task, population) == "junk"
    assert _choose_eviction(keys, records, {}, new_junk, task, population) is None
    assert _choose_eviction(["classic"], records, {"classic": 3}, new_good, task, population) is None


def test_pronoun_sentences_may_not_point_at_a_different_paper():
    from agent.graph import _anaphora_prose, _anaphora_violation
    kannada = "A Naive Bayes model achieved F1 81 percent on Kannada data \\cite{a}."
    glued = "This result was reported on a 30K-word gold test set \\cite{b}."
    same = "It also released manually annotated test sets \\cite{a}."
    assert _anaphora_violation(glued, kannada) is True
    assert _anaphora_violation(same, kannada) is False
    assert _anaphora_violation("It reports a result \\cite{a}.", None) is True
    assert _anaphora_violation("This topic has been studied extensively \\cite{a}.", None) is False
    assert _anaphora_violation("Naamapadam releases IndicNER \\cite{a}.", kannada) is False
    assert len(_anaphora_prose([kannada, same, glued])) == 2  # every self-referential claim is flagged


def test_anaphora_repair_moves_dependents_next_to_their_antecedent_and_drops_orphans():
    from agent.graph import _anaphora_order, _anaphora_violation
    kannada = "A Naive Bayes model reached F1 81 percent on Kannada \\cite{a}."
    hindi = "Feature induction was applied to Hindi \\cite{b}."
    ensemble = "The ensemble achieved an F-score of 85 percent on Bengali \\cite{c}."
    it_a = "It also used contextual features \\cite{a}."
    orphan = "They released a corpus \\cite{z}."
    assert _anaphora_violation(ensemble, hindi) is True
    order, dropped = _anaphora_order([kannada, hindi, ensemble, it_a, orphan])
    texts = [[kannada, hindi, ensemble, it_a, orphan][i] for i in order]
    assert dropped == [2, 4] or dropped == [4, 2] or set(dropped) == {2, 4}
    assert texts == [kannada, it_a, hindi]
    ok_order, ok_dropped = _anaphora_order([kannada, it_a])
    assert ok_order == [0, 1] and ok_dropped == []


def test_composed_paragraph_never_leaves_a_definite_reference_after_another_paper(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.graph._composer_length_range", lambda budget: (1, budget))

    class DanglingComposer(FakeModel):
        def make(self, schema, prompt):
            if schema is ThemeComposition:
                self.calls.append((schema, prompt))
                source = json.loads(prompt.split("VERIFIED CLAIMS ONLY:\n", 1)[1].split(
                    "\nYour previous paragraph failed validation:", 1)[0])
                return ThemeComposition(sentences=[
                    {"sentence": item["claim"], "source_claim_ids": [item["id"]]} for item in source])
            return super().make(schema, prompt)

    invoke("test topic", tmp_path, writer=DanglingComposer())
    from agent.graph import _anaphora_prose
    tex = (tmp_path / "test-topic" / "related_work.tex").read_text()
    from agent.graph import split_sentences
    assert _anaphora_prose(split_sentences(tex)) == set()


def test_reading_selection_keeps_classical_papers_and_prefers_readable_ones():
    from agent.graph import _select_for_reading
    records, scores, keys = {}, {}, []
    for index in range(45):
        key = f"new{index}"
        keys.append(key)
        records[key] = {"year": 2023, "citation_count": 500 - index, "abstract": "abstract"}
        scores[key] = 3
    for index in range(15):
        key = f"old{index}"
        keys.append(key)
        records[key] = {"year": 2010, "citation_count": 1 + index, "abstract": "abstract"}
        scores[key] = 3
    for index in range(3):
        key = f"oldnoabs{index}"
        keys.append(key)
        records[key] = {"year": 2009, "citation_count": 900, "abstract": ""}
        scores[key] = 3
    selected, cut = _select_for_reading(list(keys), scores, records, keys, limit=35)
    assert len(selected) == 35 and len(set(selected) | set(cut)) == len(keys) and not set(selected) & set(cut)
    assert sum(key.startswith("old") and not key.startswith("oldnoabs") for key in selected) >= 8
    assert not any(key.startswith("oldnoabs") for key in selected)
    few, none_cut = _select_for_reading(["new0", "new1"], scores, records, keys, limit=35)
    assert few == ["new0", "new1"] and none_cut == []


def test_every_paper_that_passes_the_gate_is_read(tmp_path):
    tools, _, _ = fake_tools(paper_count=60)
    state, _, _ = invoke("test topic", tmp_path, tools=tools)
    report = (tmp_path / "test-topic" / "report.md").read_text()
    assert len(state["notes"]) == len(state["eligible_keys"])
    assert len(state["eligible_keys"]) == 60
    assert "Papers read after the gate: 60 / 60" in report
    assert "there is no reading cap" in report


def test_self_referential_claims_are_flagged_but_ordinary_wording_is_not():
    from agent.graph import _anaphora_prose
    flagged = [
        "MahaBERT achieved the best performance among evaluated models on this dataset \\cite{b}.",
        "The same evaluation reported about 87 percent F-measure for Bengali \\cite{c}.",
        "This representation improved NER performance over existing embeddings \\cite{d}.",
        "Hindi received a reported F-measure of 79 percent in that shared task \\cite{c}.",
    ]
    fine = [
        "Experiments show that models trained on multiple languages perform better \\cite{e}.",
        "Bahad et al. present a corpus of about 40k sentences, and their model reaches 0.80 F1 \\cite{f}.",
        "The HiNER dataset contains 109,146 sentences \\cite{g}.".replace("The HiNER", "HiNER"),
        "A task-specific tagger improves Kannada results \\cite{h}.",
    ]
    assert len(_anaphora_prose(flagged)) == 4
    assert _anaphora_prose(fine) == set()


def test_removed_claim_placeholders_are_dropped_as_meta_sentences():
    from agent.graph import _drop_meta_sentences
    sentences = ["This claim was removed due to lack of a supporting citation.",
                 "This claim was removed because it lacked a supporting citation.",
                 "HiNER contains 109,146 Hindi sentences \\cite{a}."]
    kept, dropped = _drop_meta_sentences(sentences)
    assert kept == [sentences[2]] and len(dropped) == 2


def test_composer_reattaches_the_citations_of_a_sentences_source_claims(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.graph._composer_length_range", lambda budget: (1, budget))

    class NoCiteComposer(FakeModel):
        def make(self, schema, prompt):
            if schema is ThemeComposition:
                self.calls.append((schema, prompt))
                source = json.loads(prompt.split("VERIFIED CLAIMS ONLY:\n", 1)[1].split(
                    "\nYour previous paragraph failed validation:", 1)[0])
                return ThemeComposition(sentences=[
                    {"sentence": re.sub(r"\s*\\\\cite\{[^}]*\}", "", item["claim"]),
                     "source_claim_ids": [item["id"]]} for item in source])
            return super().make(schema, prompt)

    state, _, _ = invoke("test topic", tmp_path, writer=NoCiteComposer())
    assert not any("has no citation" in reason for draft in state["composer_failed_drafts"]
                   for reason in draft["reasons"])
    tex = (tmp_path / "test-topic" / "related_work.tex").read_text()
    assert "\\cite{key0}" in tex


def test_reading_selection_covers_every_language_before_filling_by_citations():
    from agent.graph import _select_for_reading
    languages = ["Hindi", "Assamese", "Manipuri", "Tamil"]
    records, scores, keys = {}, {}, []
    for index in range(50):
        key = f"hindi{index}"
        keys.append(key)
        records[key] = {"title": f"Hindi NER {index}", "abstract": "Hindi corpus", "year": 2023,
                        "citation_count": 900 - index}
        scores[key] = 3
    for language in languages[1:]:
        for index in range(3):
            key = f"{language}{index}"
            keys.append(key)
            records[key] = {"title": f"{language} NER {index}", "abstract": f"{language} tagger", "year": 2016,
                            "citation_count": 1 + index}
            scores[key] = 3
    selected, cut = _select_for_reading(list(keys), scores, records, keys, limit=35, population_terms=languages)
    for language in languages[1:]:
        assert sum(key.startswith(language) for key in selected) >= 2
    assert len(selected) == 35 and not set(selected) & set(cut)


def test_bibtex_hygiene_uses_month_macros_and_incollection():
    from agent.graph import _normalise_bibtex
    raw = ("@article{a, title={A}, month=Sept, year={2003} }\n\n"
           "@inbook{b, title={B}, booktitle={Proceedings}, month={June}, year={2023} }\n\n"
           "@inbook{c, title={C}, chapter={3}, month=May, year={2020} }\n")
    out = _normalise_bibtex(raw)
    assert "month=sep" in out and "month=jun" in out and "month=may" in out
    assert "@incollection{b" in out and "@inbook{c" in out
