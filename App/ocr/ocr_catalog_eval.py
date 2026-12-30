"""Compare raw OCR product rows with local XLSX catalogs, without correcting OCR."""

from __future__ import annotations



import argparse

import csv

import hashlib

import html

import json

import os

import re

import unicodedata

from collections import Counter

from decimal import Decimal

from pathlib import Path



import cv2

import numpy as np

import openpyxl

from dotenv import load_dotenv

from openpyxl.styles import PatternFill

from rapidfuzz import fuzz, process

if __package__:

    from .manual_mappings import ManualMappings

else:

    from manual_mappings import ManualMappings



ROOT = Path(__file__).resolve().parents[2]

load_dotenv(ROOT / ".env")





def env_number(name, default):

    try:

        return float(os.getenv(name, str(default)).strip().rstrip("%"))

    except ValueError:

        return float(default)





PASS_SIMILARITY = env_number("SIMILARITY_PASS_THRESHOLD", 87.0)

STATUS_LABELS = dict(exact_name="Совпало название", suggested="Вероятный вариант", review="Проверить",

                     manual_mapping="Ручное сопоставление из базы знаний",

                     not_found="Кандидат не найден", unreadable="Не прочитано", excluded_tax="НДС",

                     excluded_service="Доставка", excluded_total="Итог", excluded_unreadable="Не прочитано")





def similarity_color(row):

    if row["kind"] != "product":

        return ""

    score = row.get("similarity", "")

    return "catalog-high" if score != "" and float(score) >= PASS_SIMILARITY else "catalog-low"





def needs_review(row):

    if row.get("status") == "manual_mapping":

        return False

    return row["kind"] == "product" and (similarity_color(row) == "catalog-low"

        or row["status"] in {"review", "not_found", "unreadable"}

        or len([a for a in row.get("articles", "").split(";") if a.strip()]) > 1)





def review_reason(row):

    if row["kind"] != "product":

        return ""

    match = row["match"]

    if match.get("source") == "manual_mapping":

        return ""

    best = match["best"]

    if best is None:

        return "Название не прочитано или кандидат не найден"

    reasons = []

    if best["score"] < PASS_SIMILARITY:

        reasons.append(f"Сходство ниже {PASS_SIMILARITY:g}%")

    if best.get("missing_query_numbers"):

        missing = ", ".join(format(Decimal(value), "f") for value in best["missing_query_numbers"])

        reasons.append("Не совпали числа в названии: " + missing)

    if match["status"] != "exact_name" and match.get("gap", 0) < 5:

        reasons.append("Близкие варианты в справочнике")

    if len({source["article"] for source in best["sources"] if source["article"]}) > 1:

        reasons.append("У названия несколько артикулов")

    if match["status"] == "review" and not reasons:

        reasons.append("Название требует проверки")

    return "; ".join(reasons)





def normalize_name(value):

    text = unicodedata.normalize("NFKC", str(value)).casefold().replace("ё", "е")

    text = re.sub(r"(?<=\d)[,](?=\d)", ".", text)

    text = re.sub(r"(?<=\d)\s*[xх×*]\s*(?=\d)", "x", text)

    text = re.sub(r"[^\w\d.ø⌀]+", " ", text, flags=re.UNICODE)

    # A matching key only: raw OCR is always preserved separately. Latin and

    # Cyrillic lookalikes are common in mixed brand names and printed capitals.

    text = text.translate(str.maketrans("авсенкмортху", "abcehkmoptxy"))

    return " ".join(text.split())





def comparison_key(value):

    """Tolerant key for scoring low-similarity rows; stored names stay unchanged."""

    text = normalize_name(value)

    text = re.sub(r"[ø⌀∅]", "", text)

    text = re.sub(r"(?<=\d)[oо]", "0", text)

    text = re.sub(r"(?<!\d)0+(?=\d)", "", text)

    return " ".join(text.split())





def punctuation_key(value):

    """Comparison-only key where dots/commas are optional in OCR text."""

    text = comparison_key(value)

    text = text.replace(".", "").replace(",", "")

    merged = []

    for token in text.split():

        if merged and re.fullmatch(r"\d+", merged[-1]) and re.fullmatch(r"\d+x\d+", token):

            merged[-1] += token

        elif merged and re.fullmatch(r"\d+x\d+", merged[-1]) and re.fullmatch(r"\d+", token):

            merged[-1] += token

        else:

            merged.append(token)

    return " ".join(merged)





def word_count(text):

    """Count word-like tokens, ignoring standalone numbers and codes."""

    return sum(1 for token in text.split() if re.search(r"[^\W\d_]", token, re.UNICODE))





def word_count_factor(query, candidate):

    """Rank viable variants by how close their word counts are."""

    query_words = word_count(query)

    candidate_words = word_count(candidate)

    if not query_words or not candidate_words:

        return 1.0

    difference = abs(query_words - candidate_words) / max(query_words, candidate_words)

    return 1.0 - 0.35 * difference





HYPHEN_BREAK = re.compile(r"(?<=\w)-\s+(?=\w)")





def fallback_variants(value):

    """Raw OCR variants for a low-similarity row; original text is not changed."""

    text = " ".join(str(value).split())

    words = text.split()

    variants = []

    if len(words) >= 3:

        variants.append(" ".join(words[1:]))

    joined = HYPHEN_BREAK.sub("", text)

    if joined != text:

        variants.append(joined)

        joined_words = joined.split()

        if len(joined_words) >= 3:

            variants.append(" ".join(joined_words[1:]))

    seen, result = set(), []

    for variant in variants:

        key = comparison_key(variant)

        if key not in seen:

            seen.add(key)

            result.append(variant)

    return result





def numbers(text):

    return {str(Decimal(n.replace(",", ".")).normalize()) for n in re.findall(r"\d+(?:[.,]\d+)?", text)}





def penalty_numbers(value):

    """Numbers for scoring; a leading 3 in a word token is an OCR lookalike for З."""

    tokens = []

    for token in value.split():

        match = re.fullmatch(r"3([^\W\d_]{3,})", token)

        if match and re.search(r"[а-я]", match.group(1)):

            token = "з" + token[1:]

        tokens.append(token)

    return numbers(" ".join(tokens))





NAME_HEADERS = {"название", "наименование", "наименование товара", "товар", "name", "product"}

ARTICLE_HEADERS = {"артикул", "артикул товара", "арт", "код", "sku", "article"}

SKIP_CATALOG_NAMES = {"итого", "всего", "товар", "название", "наименование", "артикул", "состояние склада"}

HEADER_SCAN_ROWS = 50





def _cell_text(value):

    return "" if value is None else str(value).strip()





def _find_header(row):

    cells = [_cell_text(value).casefold() for value in row]

    name_column = next((i for i, value in enumerate(cells) if value in NAME_HEADERS), None)

    article_column = next((i for i, value in enumerate(cells) if value in ARTICLE_HEADERS), None)

    return name_column, article_column





def _looks_like_positional_row(row):

    if not row or row[0] is None:

        return False

    name = _cell_text(row[0])

    if normalize_name(name) in SKIP_CATALOG_NAMES:

        return False

    filled = sum(1 for value in row if value is not None and _cell_text(value))

    return filled >= 2 and any(ch.isalpha() for ch in name)





def catalog_conflicts(entries):

    conflicts = []

    for entry in entries:

        articles = sorted({source["article"] for source in entry["sources"] if source["article"]})

        if len(articles) > 1:

            conflicts.append(dict(name=entry["name"], normalized=entry["normalized"], articles=articles,

                                  sources=entry["sources"]))

    return conflicts





def load_catalog(directory):

    grouped, workbooks = {}, []

    for path in sorted(Path(directory).glob("*.xlsx")):

        if path.name.startswith("~$"):

            continue

        try:

            workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)

        except Exception as exc:

            workbooks.append(dict(file=path.name, rows=0, sha256="", sheets=[], warnings=[f"failed to open: {exc}"]))

            continue

        count = 0

        sheet_meta, warnings = [], []

        try:

            for sheet in workbook:

                rows = sheet.iter_rows(values_only=True)

                buffered = []

                name_column = article_column = None

                header_row = None

                mode = "header"

                for row_number, row in enumerate(rows, 1):

                    if row_number <= HEADER_SCAN_ROWS:

                        candidate_name, candidate_article = _find_header(row)

                        if candidate_name is not None:

                            name_column = candidate_name

                            article_column = candidate_article

                            header_row = row_number

                            break

                    buffered.append((row_number, row))

                    if row_number >= HEADER_SCAN_ROWS:

                        break

                if name_column is None:

                    if any(_looks_like_positional_row(row) for _, row in buffered):

                        name_column, article_column = 0, 1

                        mode = "positional"

                        warning = f"{path.name}/{sheet.title}: header not found; positional A/B"

                        warnings.append(warning)

                    else:

                        warning = f"{path.name}/{sheet.title}: skipped (no usable header or data)"

                        warnings.append(warning)

                        sheet_meta.append(dict(sheet=sheet.title, rows=0, header_row=None, name_column=None,

                                               article_column=None, mode="skipped", warning=warning))

                        continue

                else:

                    warning = None

                sheet_count = 0



                def add_row(row_number, row):

                    nonlocal sheet_count

                    if not row or name_column >= len(row) or row[name_column] is None:

                        return

                    name = str(row[name_column]).strip()

                    normalized = normalize_name(name)

                    if len(normalized) < 2 or not any(c.isalpha() for c in normalized):

                        return

                    if normalized in SKIP_CATALOG_NAMES:

                        return

                    article = ""

                    if article_column is not None and article_column < len(row) and row[article_column] is not None:

                        article = str(row[article_column]).strip()

                    entry = grouped.setdefault(normalized, dict(name=name, normalized=normalized, sources=[]))

                    entry["sources"].append(dict(workbook=path.name, sheet=sheet.title, row=row_number, article=article))

                    sheet_count += 1



                if mode == "positional":

                    for row_number, row in buffered:

                        add_row(row_number, row)

                    start_row = len(buffered) + 1

                else:

                    start_row = header_row + 1

                for row_number, row in enumerate(rows, start_row):

                    add_row(row_number, row)

                count += sheet_count

                sheet_meta.append(dict(sheet=sheet.title, rows=sheet_count, header_row=header_row,

                                       name_column=name_column, article_column=article_column,

                                       mode=mode, warning=warning))

        finally:

            workbook.close()

        workbooks.append(dict(file=path.name, rows=count, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),

                              sheets=sheet_meta, warnings=warnings))

    if not grouped:

        raise ValueError("Reference catalog is empty; comparison is impossible")

    return list(grouped.values()), workbooks





class CatalogMatcher:

    def __init__(self, entries, knowledge=None):

        self.entries = entries

        self.names = [entry["normalized"] for entry in entries]

        self.comparison_names = [comparison_key(entry["normalized"]) for entry in entries]

        self.punctuation_names = [punctuation_key(entry["normalized"]) for entry in entries]

        self.cache = {}

        self.knowledge = knowledge if knowledge is not None else ManualMappings()

        self.catalog_index = {entry["normalized"]:entry for entry in entries}



    def _choices(self, query, names, *, short_ok=False):
        if len(names)>1000 and (len(query)>=8 or short_ok) and os.environ.get("CATALOG_SHORTLIST","1")=="1":
            # Retain catalogue ordering on ties. WRatio and all numeric penalties
            # still use the full name, only the retrieval pass uses plain Indel.
            pool = process.extract(query,names,scorer=fuzz.ratio,limit=256)
            return {i:names[i] for i in sorted(x[2] for x in pool)}
        return names

    def _match(self, query, names, rank_by_words=False, letter_three=False, *, choices=None, pool=None, short_ok=False):
        number_fn = penalty_numbers if letter_three else numbers
        query_numbers = number_fn(query)
        if choices is None:
            choices = self._choices(query, names, short_ok=short_ok)
        extracted = list(process.extract(query, choices, scorer=fuzz.WRatio,

                                         limit=50 if rank_by_words else 15))
        if pool is not None:
            pool.extend(index for _, _, index in extracted)

        if rank_by_words:

            query_words = word_count(query)

            closest = min(abs(query_words - word_count(names[index])) for _, _, index in extracted)

            if closest:

                extracted = extracted[:15]

                rank_by_words = False

        candidates = []

        for _, raw_score, index in extracted:

            entry = self.entries[index]

            entry_name = names[index]

            missing = query_numbers - number_fn(entry_name)

            penalty = 1 - .15 * len(missing) / max(1, len(query_numbers))

            rank_penalty = word_count_factor(query, entry_name) if rank_by_words and query != entry_name else 1.0

            candidates.append(dict(name=entry["name"], score=round(raw_score*penalty*rank_penalty, 2),

                                   raw_similarity=round(raw_score, 2), missing_query_numbers=sorted(missing),

                                   normalized=entry["normalized"], sources=entry["sources"], _name=entry_name))

        candidates.sort(key=lambda c: c["score"], reverse=True)

        best = candidates[0]

        gap = best["score"] - candidates[1]["score"] if len(candidates) > 1 else best["score"]

        if query == best["_name"]:

            status = "exact_name"

        elif best["score"] >= 90 and gap >= 5 and not best["missing_query_numbers"]:

            status = "suggested"

        elif best["score"] >= 55:

            status = "review"

        else:

            status = "not_found"

        for candidate in candidates:

            candidate.pop("_name", None)

        return dict(status=status, best=best, gap=round(gap, 2), top_matches=candidates[:5])



    def _comparison_match(self, query, *, short_ok=False):

        result = self._match(comparison_key(query), self.comparison_names, rank_by_words=True, letter_three=True, short_ok=short_ok)

        punctuation = self._match(punctuation_key(query), self.punctuation_names, rank_by_words=True, letter_three=True, short_ok=short_ok)

        if punctuation["best"]["score"] > result["best"]["score"]:

            result = punctuation

        return result



    def _word_gap(self, query, result):

        return abs(word_count(query) - word_count(result["best"]["normalized"]))



    def _containment_result(self, query, other, names):

        if len(query) < 10 or len(query.split()) < 2:

            return None

        query_numbers = penalty_numbers(query)

        hits = [index for index, name in enumerate(names)

                if query in name and not query_numbers - penalty_numbers(name)]

        if len(hits) != 1:

            return None

        index = hits[0]

        entry = self.entries[index]

        candidate = dict(name=entry["name"], score=100.0, raw_similarity=100.0, missing_query_numbers=[],

                         normalized=entry["normalized"], sources=entry["sources"])

        others = [c for c in other["top_matches"] if c["name"] != entry["name"]]

        gap = 100.0 - others[0]["score"] if others else 100.0

        if query == names[index]:

            status = "exact_name"

        elif gap >= 5:

            status = "suggested"

        else:

            status = "review"

        return dict(status=status, best=candidate, gap=round(gap, 2), top_matches=[candidate]+others[:4])



    def match(self, raw_text):

        automatic = self._automatic_match(raw_text).copy()
        automatic.pop('_pool', None)

        return self.knowledge.resolve(raw_text, self.catalog_index, automatic) if self.knowledge else automatic

    def retry_choices(self, original):
        indices = self.cache.get(normalize_name(original), {}).get('_pool', ())
        return {i: self.names[i] for i in sorted(indices)}

    def match_saved(self, query, choices):
        """Score one normalized alternative without retrieval or global caching."""
        if not choices:
            return None
        return self._match(query, self.names, choices=choices)


    def _automatic_match(self, raw_text):

        query = normalize_name(raw_text)

        if query in self.cache:

            return self.cache[query]

        if len(query) < 3 or not any(c.isalpha() for c in query):

            return dict(status="unreadable", best=None, top_matches=[])

        choices = self._choices(query, self.names)
        pool = []
        result = self._match(query, self.names, choices=choices, pool=pool)

        tolerant_query = comparison_key(raw_text)

        if result["best"]["score"] < PASS_SIMILARITY:

            result = self._match(query, self.names, rank_by_words=True, letter_three=True, choices=choices)

            tolerant = self._comparison_match(tolerant_query)

            if tolerant["best"]["score"] > result["best"]["score"]:

                result = tolerant

        if result["best"]["score"] < PASS_SIMILARITY:

            seen = {query, tolerant_query}

            for variant in fallback_variants(raw_text):

                variant_query = comparison_key(variant)

                if variant_query in seen:

                    continue

                seen.add(variant_query)

                variant_result = self._comparison_match(variant_query, short_ok=True)

                if (variant_result["best"]["score"] > result["best"]["score"]

                        and self._word_gap(query, variant_result) <= self._word_gap(query, result)):

                    result = variant_result

                for containment_query, names in ((variant_query, self.comparison_names),

                                                  (punctuation_key(variant_query), self.punctuation_names)):

                    containment = self._containment_result(containment_query, variant_result, names)

                    if containment and containment["best"]["score"] > result["best"]["score"]:

                        result = containment

        # Retain only the indices already selected by the initial WRatio pass.
        result['_pool'] = tuple(pool)
        self.cache[query] = result

        return result





