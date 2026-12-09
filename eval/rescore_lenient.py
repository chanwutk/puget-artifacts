# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Re-score lmms-eval slice outputs with lenient answer extraction.

Walks all `*_slice_<id>_of_<N>.json` files in a results directory, applies
`extract_letter()` to each prediction, and writes a side-by-side
`results_lenient.json` summarizing strict vs lenient accuracy.

Usage:
    python -m eval.rescore_lenient \\
        --results_dir $STOVE_ARTIFACTS/M1.2_trim_repro/results/trim/videomme/<model_args>/ \\
        --benchmark videomme

Supports:
    videomme  (doc has 'options' list, 'answer' = letter)
    longvideobench  (doc has 'option0..4', 'correct_choice' = index)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Make the eval module importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.answer_extract import extract_letter, LETTERS  # noqa: E402

_SLICE_PATTERN = re.compile(r"^(.+)_slice_(\d+)_of_(\d+)\.json$")


def _extract_doc_options_videomme(doc: dict) -> tuple[list[str], str]:
    """VideoMME: options is a list like ['A. Apples.', ...], answer is 'C'."""
    return doc["options"], doc["answer"].strip().upper()


def _extract_doc_options_lvb(doc: dict) -> tuple[list[str], str]:
    """LongVideoBench: options are option0..4 fields; correct_choice is int index."""
    opts = []
    for i in range(5):
        v = doc.get(f"option{i}")
        if v and str(v).strip() and str(v).strip().upper() != "N/A":
            opts.append(f"{LETTERS[i]}. {v}")
    correct_idx = int(doc["correct_choice"])
    return opts, LETTERS[correct_idx]


_EXTRACTORS = {
    "videomme": _extract_doc_options_videomme,
    "longvideobench": _extract_doc_options_lvb,
    "longvideobench_val_v": _extract_doc_options_lvb,
}


def _strict_was_correct(log: dict, benchmark: str, gt_letter: str) -> bool:
    """Did the original strict scoring count this sample as correct?

    For lmms-eval format we can look at the per-sample metric field if
    present, otherwise re-derive by checking if filtered_resp starts with
    the gt letter.
    """
    # VideoMME stores per-doc score under 'videomme_percetion_score' as a
    # dict with sub-category accuracy contributions; not reliable per-doc.
    # Easiest: re-derive by exact-letter extraction of filtered_resps[0].
    resp = (log.get("filtered_resps") or [""])[0]
    pred = extract_letter(resp, options=None)  # strict: no option fallback
    return pred == gt_letter


def rescore(results_dir: Path, benchmark: str) -> dict:
    extractor = _EXTRACTORS[benchmark]

    slice_files = []
    for f in sorted(results_dir.iterdir()):
        m = _SLICE_PATTERN.match(f.name)
        if m:
            slice_files.append((int(m.group(2)), f))
    if not slice_files:
        raise RuntimeError(f"No slice files found in {results_dir}")

    n_total = 0
    n_strict_correct = 0
    n_lenient_correct = 0
    n_extracted = 0  # lenient extracted *something*
    n_strict_extracted = 0
    by_category: dict[str, dict[str, int]] = {}

    for _, f in slice_files:
        data = json.loads(f.read_text())
        for log in data.get("logs", []):
            doc = log["doc"]
            try:
                options, gt = extractor(doc)
            except Exception:
                continue
            resp = (log.get("filtered_resps") or [""])[0]
            strict_pred = extract_letter(resp, options=None)
            lenient_pred = extract_letter(resp, options=options)

            n_total += 1
            if strict_pred is not None:
                n_strict_extracted += 1
            if lenient_pred is not None:
                n_extracted += 1
            strict_ok = strict_pred == gt
            lenient_ok = lenient_pred == gt
            if strict_ok:
                n_strict_correct += 1
            if lenient_ok:
                n_lenient_correct += 1

            # Per-category breakdown (best-effort).
            cat = (
                doc.get("task_type")
                or doc.get("duration_group")
                or doc.get("question_category")
                or "all"
            )
            d = by_category.setdefault(
                str(cat), {"total": 0, "strict": 0, "lenient": 0}
            )
            d["total"] += 1
            d["strict"] += int(strict_ok)
            d["lenient"] += int(lenient_ok)

    return {
        "benchmark": benchmark,
        "results_dir": str(results_dir),
        "n_samples": n_total,
        "strict_correct": n_strict_correct,
        "strict_accuracy": (n_strict_correct / n_total if n_total else 0.0),
        "strict_extracted": n_strict_extracted,
        "lenient_correct": n_lenient_correct,
        "lenient_accuracy": (n_lenient_correct / n_total if n_total else 0.0),
        "lenient_extracted": n_extracted,
        "by_category": by_category,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument(
        "--benchmark",
        choices=list(_EXTRACTORS.keys()),
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to write results_lenient.json (default: alongside slices)",
    )
    args = parser.parse_args()

    summary = rescore(args.results_dir, args.benchmark)
    out = args.output or (args.results_dir / "results_lenient.json")
    out.write_text(json.dumps(summary, indent=2))

    print(f"benchmark:   {summary['benchmark']}")
    print(f"samples:     {summary['n_samples']}")
    print(
        f"strict:      {summary['strict_correct']}/{summary['n_samples']} = "
        f"{100 * summary['strict_accuracy']:.2f}%  "
        f"(extracted {summary['strict_extracted']})"
    )
    print(
        f"lenient:     {summary['lenient_correct']}/{summary['n_samples']} = "
        f"{100 * summary['lenient_accuracy']:.2f}%  "
        f"(extracted {summary['lenient_extracted']})"
    )
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
