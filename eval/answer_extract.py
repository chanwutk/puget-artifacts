# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Lenient answer extraction for MCQ video benchmarks.

Many VLMs (especially image models like LLaVA-1.5 applied per-frame) ignore
the "answer with the letter only" instruction and respond with free-form
text describing the answer. Strict lmms-eval scoring marks these wrong even
when the model's intent is clearly correct.

This module mirrors MVBench's lenient `check_ans()` philosophy: extract the
letter the model meant, including by matching response text against the
option strings when no letter is emitted.

Extraction priority:
    1. Exact letter (A/B/C/D/E with optional period/paren).
    2. Parenthesized letter near the start: (A), (B), ...
    3. Leading letter followed by . : ) - or whitespace.
    4. First A-E character in the first whitespace-token if isolated.
    5. Option-text substring match: response contains a non-trivial substring
       of one option's text → pick that option's letter.
    6. None (caller decides — usually counts as wrong).
"""

from __future__ import annotations

import re
import string

LETTERS = list(string.ascii_uppercase)


def _strip_option_label(opt: str) -> str:
    """Strip a leading 'A.' / '(A)' / 'A:' label from an option string."""
    s = opt.strip()
    s = re.sub(r"^\(?[A-Ea-e]\)?[\.\:\)\-\s]+", "", s)
    return s.strip().rstrip(".").strip()


def extract_letter(
    response: str,
    options: list[str] | None = None,
    n_options: int | None = None,
) -> str | None:
    """Extract the letter (A, B, C, ...) the model meant to choose.

    Args:
        response: raw model output.
        options: list of option strings, including or excluding 'A.' prefix.
            If provided, enables rule 5 (option-text substring match).
        n_options: number of valid options (defaults to len(options) or 4).

    Returns:
        A single uppercase letter, or None if no match.
    """
    if response is None:
        return None
    n_opt = n_options if n_options is not None else (len(options) if options else 4)
    valid_letters = set(LETTERS[:n_opt])

    text = response.strip()
    if not text:
        return None

    # Rule 1: exact letter (with optional period).
    m = re.fullmatch(r"\(?([A-E])\)?\.?", text)
    if m and m.group(1) in valid_letters:
        return m.group(1)

    # Rule 2: parenthesized letter in first 30 chars.
    m = re.search(r"\(([A-E])\)", text[:30])
    if m and m.group(1) in valid_letters:
        return m.group(1)

    # Rule 3: leading letter followed by . : ) - or whitespace.
    m = re.match(r"\s*([A-E])[\.\:\)\-\s]", text)
    if m and m.group(1) in valid_letters:
        return m.group(1)

    # Rule 4: first token is a single A-E letter (with trailing punctuation).
    first_tok = text.split()[0] if text.split() else ""
    first_tok_clean = first_tok.rstrip(string.punctuation)
    if len(first_tok_clean) == 1 and first_tok_clean.upper() in valid_letters:
        return first_tok_clean.upper()

    # Rule 5: option-text substring match.
    if options:
        # Strip 'A.' / '(A)' prefixes from options for fair matching.
        opt_texts = [_strip_option_label(o) for o in options[:n_opt]]
        resp_lower = text.lower().strip().rstrip(".").strip()

        # A very short response (< 5 chars) is too ambiguous for substring
        # matching — short strings like "Yes" or "No" match multiple options
        # (e.g. "Yes" matches both "Yes, it does" and "Yes, but not always").
        if len(resp_lower) < 5:
            return None

        # 5a: full bidirectional substring (response is a substring of option
        # text, or option text is a substring of response). Prefer longest.
        candidates = []
        for i, opt in enumerate(opt_texts):
            if not opt or len(opt) < 5:
                continue
            opt_lower = opt.lower()
            if opt_lower in resp_lower or resp_lower in opt_lower:
                candidates.append((len(opt_lower), LETTERS[i]))
        if candidates:
            # Longest match wins.
            candidates.sort(reverse=True)
            return candidates[0][1]

        # 5b: token-overlap fallback — pick option with most shared
        # content words (skip stopwords). Only fire if overlap >= 2.
        STOP = {
            "a",
            "an",
            "the",
            "is",
            "are",
            "was",
            "were",
            "of",
            "to",
            "in",
            "on",
            "at",
            "for",
            "and",
            "or",
            "but",
            "with",
            "that",
            "this",
            "it",
            "as",
            "by",
            "be",
            "have",
            "has",
            "had",
            "from",
        }
        resp_tokens = {t.lower().strip(string.punctuation) for t in text.split()} - STOP
        best_overlap = 0
        best_letter = None
        for i, opt in enumerate(opt_texts):
            opt_tokens = {
                t.lower().strip(string.punctuation) for t in opt.split()
            } - STOP
            overlap = len(resp_tokens & opt_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_letter = LETTERS[i]
        if best_overlap >= 2:
            return best_letter

    return None
