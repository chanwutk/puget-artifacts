# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""v8 gold-MCQA dataset: LLaVA-Video-178K MC subsets -> answers-only supervision.

The v8 (train_v5) counterpart of :mod:`training.data.distill_dataset`. Instead of
the teacher's ``<think>``+answer generation, the supervision target here is the
**gold MCQA letter shipped in the dataset** (LLaVA-Video-178K
``*mc*qa_processed.json``): thinking OFF, target = ``<letter> <|im_end|>``,
hard-CE on the answer rows only. It reuses the exact frame-decode / round256 /
pruner-frames plumbing of the distill dataset (imported below for DRY), so the
batch dicts are drop-in for :class:`~legacy.training.steps.unified_step.UnifiedStep`.

Two consumers:

* :class:`McqaGoldDataset` — the training set (one QA pair per item, with optional
  native conversation history; frame count chosen uniformly at random per
  ``__getitem__``, random-retry on a bad clip).
* :class:`McqaGoldValDataset` — the held-out validation set, indexed by
  ``(entry, frame_count)`` **units** so the loop can evaluate the SAME sample at
  each of {128,256,512} deterministically. :func:`build_balanced_val_units`
  distributes those units across the dp ranks balanced by per-clip pixel budget
  (``T * round256-area``) so all 8 GPUs finish validation together.

The train/val split (:func:`build_train_val_split`) partitions by ``sample_id``
(video), which is leak-free: LLaVA sids that collide across source shards map to
the SAME physical ``{id}.mp4``, so a whole-sid assignment never straddles the
split (no teacher cache is involved, so the cross-shard KL-collision bug is moot).

Shape legend: S_prompt = prompt token length; S_full = prompt + target;
P_full = grid_t*grid_h*grid_w raw patches; 1536 = raw patch feat dim;
T = frames; tw,th = round256 target width/height.
"""

from __future__ import annotations

import glob
import json
import random
import re
from pathlib import Path
from typing import Any, NamedTuple, Optional

import torch
from torch.utils.data import Dataset

# Reuse the distill dataset's decode / resolution / pruner-frame plumbing (DRY):
# identical frame sampling + round256 geometry + processor config + IPC packing.
from training.data.distill_dataset import (
    _configure_processor,
    _configure_processor_noop,
    _decode_frames,
    _MAX_LOAD_RETRIES,
    _probe_native_hw,
    _pruner_frames_uint8,
    round256_eligible_frames,
    round256_target,
)
from training.enums import McqaConversationMode, McqaScorerPromptMode

# Strip a leading ``<image>\n`` the LLaVA human turn prepends; parse the gold
# letter (first alpha char) from the assistant turn -- both ported from the M2.1.2
# reference (exprs/M2.1.2_debug_train/train_v11.py:154-155).
_LEADING_IMAGE_RE: re.Pattern[str] = re.compile(r"^\s*<image>\s*\n?")
_GOLD_LETTER_RE: re.Pattern[str] = re.compile(r"^\s*([A-Za-z])")


class PriorMcqaTurn(NamedTuple):
    """One earlier valid source turn available as conversation context.

    Attributes:
        question (str): Cleaned human question text.
        gold (str): Parsed uppercase gold-answer letter.
    """

    question: str
    gold: str


class McqaEntry(NamedTuple):
    """One multiple-choice QA row with immutable prior-turn context.

    The final two fields have defaults so existing three-argument construction
    remains valid. Parsed dataset rows always receive a nonempty stable
    ``qa_id``; hand-built entries may leave it empty.

    Attributes:
        sample_id (str): LLaVA ``id`` == the extracted flat ``{id}.mp4`` stem.
        question (str): Current cleaned human question, without history flattening.
        gold (str): Current uppercase gold-answer letter.
        prior_turns (tuple[PriorMcqaTurn, ...]): All earlier valid QA pairs from
            the same source conversation, in chronological order.
        qa_id (str): Stable source-relative path/record/pair identifier.
    """

    sample_id: str
    question: str
    gold: str
    prior_turns: tuple[PriorMcqaTurn, ...] = ()
    qa_id: str = ""


def _clean_question(raw_value: object) -> str:
    """Normalize one source human turn into prompt text.

    Args:
        raw_value (object): Raw ``value`` field from a LLaVA human turn.

    Returns:
        str: Question text with a leading ``<image>`` marker removed and outer
        whitespace stripped.
    """
    return _LEADING_IMAGE_RE.sub("", str(raw_value)).strip()


def build_mcqa_messages(
    pil_frames: list[Any],
    question: str,
    prior_turns: tuple[PriorMcqaTurn, ...] = (),
    conversation_mode: McqaConversationMode = McqaConversationMode.CURRENT_ONLY,
) -> list[dict[str, Any]]:
    """Build the Qwen messages for one current MCQA target.

    Native history is represented as actual alternating chat roles, rather than
    flattened into one user string. The video appears exactly once on the first
    user message. Only completed prior turns receive assistant messages; the
    current gold target is deliberately absent because the caller appends it as
    supervised tokens.

    Args:
        pil_frames (list[Any]): Decoded video frames consumed by the processor.
        question (str): Current cleaned MCQA question.
        prior_turns (tuple[PriorMcqaTurn, ...]): Earlier valid turns in source
            order. Defaults to no history.
        conversation_mode (McqaConversationMode): Qwen context policy. Defaults
            to the established current-question-only behavior.

    Returns:
        list[dict[str, Any]]: Qwen multimodal chat messages ending in the current
        user question.

    Raises:
        ValueError: If ``conversation_mode`` is not a supported enum value.
    """
    mode: McqaConversationMode = McqaConversationMode(conversation_mode)
    if mode is McqaConversationMode.CURRENT_ONLY:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": pil_frames},
                    {"type": "text", "text": question},
                ],
            }
        ]

    messages: list[dict[str, Any]] = []
    user_questions: tuple[str, ...] = tuple(turn.question for turn in prior_turns) + (
        question,
    )
    for turn_index, user_question in enumerate(user_questions):
        user_content: list[dict[str, Any]] = []
        if turn_index == 0:
            user_content.append({"type": "video", "video": pil_frames})
        user_content.append({"type": "text", "text": user_question})
        messages.append({"role": "user", "content": user_content})
        if turn_index < len(prior_turns):
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": prior_turns[turn_index].gold}],
                }
            )
    return messages


def build_mcqa_scorer_prompt(
    question: str,
    prior_turns: tuple[PriorMcqaTurn, ...] = (),
    scorer_prompt_mode: McqaScorerPromptMode = McqaScorerPromptMode.CURRENT_QUESTION,
) -> str:
    """Build the visual scorer's text for one MCQA row without truncation.

    Args:
        question (str): Current cleaned MCQA question.
        prior_turns (tuple[PriorMcqaTurn, ...]): Earlier valid turns in source
            order. Defaults to no history.
        scorer_prompt_mode (McqaScorerPromptMode): Scorer context policy.
            Defaults to the established current-question-only behavior.

    Returns:
        str: The current question or a canonical role-marked transcript containing
        every prior turn and ending at the current user question.

    Raises:
        ValueError: If ``scorer_prompt_mode`` is not a supported enum value.
    """
    mode: McqaScorerPromptMode = McqaScorerPromptMode(scorer_prompt_mode)
    if mode is McqaScorerPromptMode.CURRENT_QUESTION:
        return question
    prior_blocks: list[str] = [
        f"User:\n{turn.question}\n\nAssistant:\n{turn.gold}" for turn in prior_turns
    ]
    return "\n\n".join([*prior_blocks, f"User:\n{question}"])


def build_mcqa_gold_index(
    llava_root: Path, video_ids: set[str]
) -> tuple[list[McqaEntry], int]:
    """Scan the LLaVA-Video-178K MC subsets for ``(sample_id, question, gold)`` triples.

    Train-safe (LLaVA-Video-178K, NOT VideoMME). MC records are identified by
    membership in a ``*mc*qa_processed.json`` file; the gold letter is inline in
    each assistant (``gpt``) turn (first alpha char); a leading ``<image>\\n`` is
    stripped from every human question. Only records whose id has an extracted
    ``{id}.mp4`` (``video_ids``) are kept. Multi-turn records emit one row per
    valid QA pair; each row retains all earlier valid pairs as structured,
    immutable history. No ``limit`` here -- sizing is the split's job
    (:func:`build_train_val_split`).

    Args:
        llava_root (Path): ``$STOVE_DATASETS/llava_video_178k`` (holds the
            ``*/*mc*qa_processed.json`` subsets).
        video_ids (set[str]): ids with an extracted flat mp4 (from
            ``video_index.json``).

    Returns:
        tuple[list[McqaEntry], int]: (entries, n_skipped_no_gold). Entries are
        sorted by ``(sample_id, question, gold, qa_id)`` for determinism.

    Raises:
        FileNotFoundError: if no ``*mc*qa_processed.json`` files are found.
    """
    files: list[str] = sorted(
        glob.glob(str(llava_root / "*" / "*mc*qa_processed.json"))
    )
    if not files:
        raise FileNotFoundError(f"no *mc*qa_processed.json under {llava_root}")
    entries: list[McqaEntry] = []
    n_skipped: int = 0
    for fp in files:
        source_path: Path = Path(fp)
        source_id: str = source_path.relative_to(llava_root).as_posix()
        with open(source_path) as f:
            data: list[dict[str, Any]] = json.load(f)
        for record_index, rec in enumerate(data):
            rid: str = str(rec.get("id", ""))
            if not rid or rid not in video_ids:
                continue
            conv: list[dict[str, Any]] = rec.get("conversations", []) or []
            prior_turns: list[PriorMcqaTurn] = []
            # Pair consecutive (human, gpt) turns.
            for pair_index, turn_index in enumerate(range(0, len(conv) - 1, 2)):
                human: dict[str, Any] = conv[turn_index]
                gpt: dict[str, Any] = conv[turn_index + 1]
                if human.get("from") != "human" or gpt.get("from") != "gpt":
                    continue
                question: str = _clean_question(human.get("value", ""))
                raw_answer: str = str(gpt.get("value", ""))
                m: Optional[re.Match[str]] = _GOLD_LETTER_RE.match(raw_answer)
                if question and m is not None:
                    gold: str = m.group(1).upper()
                    qa_id: str = f"{source_id}:{record_index}:{pair_index}"
                    entries.append(
                        McqaEntry(
                            rid,
                            question,
                            gold,
                            tuple(prior_turns),
                            qa_id,
                        )
                    )
                    # History uses the parsed gold letter, not arbitrary source
                    # answer prose, so it matches the assistant target semantics.
                    prior_turns.append(PriorMcqaTurn(question, gold))
                else:
                    n_skipped += 1
    entries.sort(
        key=lambda entry: (
            entry.sample_id,
            entry.question,
            entry.gold,
            entry.qa_id,
        )
    )
    return entries, n_skipped


def build_train_val_split(
    entries: list[McqaEntry], *, train_size: int, val_size: int, seed: int
) -> tuple[list[McqaEntry], list[McqaEntry]]:
    """Partition MCQA entries into (train, val) by ``sample_id`` -- leak-free.

    Groups all QA of a video under its ``sample_id`` and assigns each whole group
    to exactly ONE side (a video never straddles the split -> no train/val
    leakage, even for the LLaVA sids that collide across source shards, since both
    copies share the id string). Fills ``val`` first (the held-out set), then
    ``train``; each side is trimmed to its exact QA cap (trimming only DROPS the
    tail of the last group, never moves it across -> still leak-free).

    Args:
        entries (list[McqaEntry]): the full MCQA-gold index.
        train_size (int): target number of train QA pairs.
        val_size (int): target number of held-out val QA pairs.
        seed (int): RNG seed for the deterministic sid shuffle.

    Returns:
        tuple[list[McqaEntry], list[McqaEntry]]: (train_entries, val_entries).
    """
    by_sid: dict[str, list[McqaEntry]] = {}
    for e in entries:
        by_sid.setdefault(e.sample_id, []).append(e)
    sids: list[str] = sorted(by_sid.keys())  # stable base order before shuffle
    random.Random(seed).shuffle(sids)
    val: list[McqaEntry] = []
    train: list[McqaEntry] = []
    for sid in sids:
        group: list[McqaEntry] = by_sid[sid]
        if len(val) < val_size:
            val.extend(group)
        elif len(train) < train_size:
            train.extend(group)
        else:
            break
    return train[:train_size], val[:val_size]


def assemble_mcqa_sample(
    processor: Any,
    im_end_id: int,
    pil_frames: list[Any],
    question: str,
    gold: str,
    frame_count: int,
    sample_id: str,
    pruner_frame_px: Optional[int],
    round256: bool = False,
    prior_turns: tuple[PriorMcqaTurn, ...] = (),
    conversation_mode: McqaConversationMode = McqaConversationMode.CURRENT_ONLY,
    scorer_prompt_mode: McqaScorerPromptMode = McqaScorerPromptMode.CURRENT_QUESTION,
    answer_ids_override: Optional[list[int]] = None,
) -> dict[str, Any]:
    """Tokenize one MCQA-gold sample (thinking OFF, gold-letter target) -> batch dict.

    Mirrors :func:`training.data.distill_dataset.assemble_distill_sample` (same
    frame resize + processor + pruner-frames + IPC packing) with two differences:
    the chat template is rendered ``enable_thinking=False`` and the assistant
    target is just the gold letter + ``<|im_end|>`` (assistant-only CE), not the
    teacher's generation.

    ``answer_ids_override`` supports the M2.4 v2 KL-distillation path: when given,
    the supervised answer tail is *exactly* those token IDs (the teacher's cached
    greedy ``generated_ids``, already including the terminal ``<|im_end|>``)
    instead of the tokenized gold letter, so the pruned student is teacher-forced
    on the teacher's own answer and its answer-position logits align with the
    cached teacher distributions. The prompt build is identical either way, so the
    prompt-token digest is unchanged.

    Args:
        processor (Any): the Qwen3.5 processor.
        im_end_id (int): the ``<|im_end|>`` token id (stop token appended to target).
        pil_frames (list[Any]): decoded PIL frames (resized here if ``round256``).
        question (str): the MCQ question (options embedded).
        gold (str): the gold answer letter.
        frame_count (int): T (recorded on the sample for per-T val aggregation).
        sample_id (str): LLaVA id.
        pruner_frame_px (Optional[int]): shorter-side cap for the pruner frames
            (ignored when ``round256`` -- the pruner then sees the round256 frames).
        round256 (bool): resize each frame aspect-ratio-preserving to the round256
            geometry (M2.1 deployment resolution).
        prior_turns (tuple[PriorMcqaTurn, ...]): Earlier valid source turns.
            Defaults to no history.
        conversation_mode (McqaConversationMode): Qwen context policy. Defaults
            to current question only.
        scorer_prompt_mode (McqaScorerPromptMode): Visual-scorer text policy.
            Defaults to current question only.
        answer_ids_override (Optional[list[int]]): Exact supervised answer tail
            token IDs (must already include the terminal token). When ``None``
            (default) the gold letter + ``<|im_end|>`` is used, preserving the v1
            byte-identical behavior. Used by the M2.4 v2 KL teacher-forcing path.

    Returns:
        dict[str, Any]: the UnifiedStep batch dict (input_ids/attention_mask/labels/
        pixel_values/video_grid_thw/pruner_frames/prompt/sample_id/frame_count).
    """
    if round256:
        from PIL import Image as _Image

        w0, h0 = pil_frames[0].size  # PIL .size is (width, height)
        tw, th = round256_target(h0, w0)
        pil_frames = [f.resize((tw, th), _Image.Resampling.BICUBIC) for f in pil_frames]
        pruner_frame_px = None  # pruner sees the round256 frames (no downscale)
    # Thinking-OFF video chat prompt; options are embedded inside each question.
    messages: list[dict[str, Any]] = build_mcqa_messages(
        pil_frames,
        question,
        prior_turns,
        conversation_mode,
    )
    # https://huggingface.co/docs/transformers/main/en/chat_templating_multimodal
    inputs: Any = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,  # v8: answers-only (no <think> primed)
        processor_kwargs={"do_sample_frames": False},
    )
    prompt_ids: torch.Tensor = inputs["input_ids"][0]  # (S_prompt,)
    s_prompt: int = int(prompt_ids.shape[0])
    # gold answer = the letter (+ im_end so the model learns to stop), unless the
    # caller overrides the answer tail (M2.4 v2 KL teacher-forcing: the teacher's
    # cached generated_ids, which already include the terminal token).
    answer_ids: list[int]
    if answer_ids_override is not None:
        answer_ids = [int(token) for token in answer_ids_override]
    else:
        answer_ids = list(
            processor.tokenizer(gold, add_special_tokens=False).input_ids
        ) + [int(im_end_id)]
    tgt: torch.Tensor = torch.tensor(answer_ids, dtype=torch.long)  # (S_tgt,)
    input_ids: torch.Tensor = torch.cat([prompt_ids, tgt])  # (S_full,)
    labels: torch.Tensor = torch.cat(
        [torch.full((s_prompt,), -100, dtype=torch.long), tgt]  # (S_full,)
    )
    attn: torch.Tensor = torch.ones_like(input_ids)  # (S_full,)
    pixel_values: torch.Tensor = inputs["pixel_values_videos"].to(
        torch.bfloat16
    )  # (P_full, 1536)
    return {
        "input_ids": input_ids.unsqueeze(0),  # (1, S_full)
        "attention_mask": attn.unsqueeze(0),  # (1, S_full)
        "labels": labels.unsqueeze(0),  # (1, S_full)
        "pixel_values": pixel_values,  # (P_full, 1536) bf16
        "video_grid_thw": inputs["video_grid_thw"],  # (1, 3)
        "pruner_frames": _pruner_frames_uint8(
            pil_frames, pruner_frame_px
        ),  # (T, H, W, 3) uint8
        "prompt": build_mcqa_scorer_prompt(
            question,
            prior_turns,
            scorer_prompt_mode,
        ),
        "sample_id": sample_id,
        "frame_count": int(frame_count),
    }


class _McqaDatasetBase(Dataset):
    """Shared worker-init + decode/assemble for the MCQA train + val datasets.

    Subclasses supply ``__len__`` / ``__getitem__``; this holds the geometry
    config, the lazily-built (per-worker) processor + RNG, and the pure
    decode-then-assemble helper.

    Attributes:
        video_dir (Path): the flat ``{id}.mp4`` directory.
        pretrained (str): student HF id (processor source).
        max_pixels (int): non-round256 per-frame area budget.
        pruner_frame_px (Optional[int]): pruner-frame shorter-side cap.
        round256 (bool): use the round256 deployment geometry.
        px_budget (Optional[int]): per-clip pixel ceiling (round256 only).
        seed (int): base RNG seed (per-worker offset added in ``_ensure_worker``).
        conversation_mode (McqaConversationMode): Qwen conversation context policy.
        scorer_prompt_mode (McqaScorerPromptMode): Visual-scorer text policy.
    """

    def __init__(
        self,
        video_dir: Path,
        *,
        pretrained: str,
        max_pixels: int,
        pruner_frame_px: Optional[int],
        round256: bool,
        px_budget: Optional[int],
        seed: int,
        conversation_mode: McqaConversationMode,
        scorer_prompt_mode: McqaScorerPromptMode,
    ) -> None:
        """Store shared dataset configuration for lazy worker initialization.

        Args:
            video_dir (Path): Flat directory containing ``{sample_id}.mp4`` files.
            pretrained (str): Qwen processor identifier.
            max_pixels (int): Non-round256 per-frame area budget.
            pruner_frame_px (Optional[int]): Optional scorer-frame shorter-side cap.
            round256 (bool): Whether to use round256 deployment geometry.
            px_budget (Optional[int]): Optional per-clip round256 pixel budget.
            seed (int): Base random seed.
            conversation_mode (McqaConversationMode): Qwen conversation context
                policy.
            scorer_prompt_mode (McqaScorerPromptMode): Visual-scorer text policy.

        Returns:
            None.
        """
        self.video_dir: Path = Path(video_dir)
        self.pretrained: str = pretrained
        self.max_pixels: int = int(max_pixels)
        self.pruner_frame_px: Optional[int] = pruner_frame_px
        self.round256: bool = bool(round256)
        self.px_budget: Optional[int] = int(px_budget) if px_budget else None
        self.seed: int = int(seed)
        self.conversation_mode: McqaConversationMode = McqaConversationMode(
            conversation_mode
        )
        self.scorer_prompt_mode: McqaScorerPromptMode = McqaScorerPromptMode(
            scorer_prompt_mode
        )
        self._processor: Optional[Any] = None
        self._im_end_id: Optional[int] = None
        self._rng: Optional[random.Random] = None

    def _ensure_worker(self) -> None:
        """Build the processor + im_end id + RNG once per DataLoader worker."""
        if self._processor is not None:
            return
        from transformers import AutoProcessor

        proc: Any = AutoProcessor.from_pretrained(self.pretrained)
        if self.round256:
            _configure_processor_noop(proc, max_frames_hint=512)
        else:
            _configure_processor(proc, self.max_pixels, max_frames_hint=512)
        self._processor = proc
        self._im_end_id = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
        wid: int = 0
        info: Any = torch.utils.data.get_worker_info()
        if info is not None:
            wid = int(info.id)
        self._rng = random.Random(self.seed + 1000 * wid)

    def _decode_and_assemble(
        self, entry: McqaEntry, frame_count: int
    ) -> dict[str, Any]:
        """Decode ``frame_count`` frames for ``entry`` and assemble the batch dict."""
        assert self._processor is not None and self._im_end_id is not None
        video_path: Path = self.video_dir / f"{entry.sample_id}.mp4"
        pil_frames: list[Any] = _decode_frames(video_path, frame_count)
        return assemble_mcqa_sample(
            self._processor,
            self._im_end_id,
            pil_frames,
            entry.question,
            entry.gold,
            frame_count,
            entry.sample_id,
            self.pruner_frame_px,
            round256=self.round256,
            prior_turns=entry.prior_turns,
            conversation_mode=self.conversation_mode,
            scorer_prompt_mode=self.scorer_prompt_mode,
        )


class McqaGoldDataset(_McqaDatasetBase):
    """Training set: one QA per item, frame count uniform-random per ``__getitem__``.

    Batch size is 1 (variable-length sequences + per-sample grid_thw); the loop
    accumulates gradients for its effective batch. A bad/oversized clip triggers a
    random-index retry (never a contiguous walk -- entries are sorted, so bad clips
    cluster; see :class:`~training.data.distill_dataset.DistillDataset`).

    Attributes:
        entries (list[McqaEntry]): the train split.
        frame_counts (tuple[int, ...]): eligible frame counts to sample T from.
    """

    def __init__(
        self,
        entries: list[McqaEntry],
        video_dir: Path,
        *,
        frame_counts: tuple[int, ...] = (128, 256, 512),
        pretrained: str = "Qwen/Qwen3.5-4B",
        max_pixels: int = 200704,
        pruner_frame_px: Optional[int] = 448,
        round256: bool = False,
        px_budget: Optional[int] = None,
        seed: int = 42,
        conversation_mode: McqaConversationMode = McqaConversationMode.CURRENT_ONLY,
        scorer_prompt_mode: McqaScorerPromptMode = (
            McqaScorerPromptMode.CURRENT_QUESTION
        ),
    ) -> None:
        """Store the train split and shared MCQA processing configuration.

        Args:
            entries (list[McqaEntry]): Training rows.
            video_dir (Path): Flat directory containing source videos.
            frame_counts (tuple[int, ...]): Eligible sampled frame counts.
            pretrained (str): Qwen processor identifier.
            max_pixels (int): Non-round256 per-frame area budget.
            pruner_frame_px (Optional[int]): Optional scorer-frame shorter-side cap.
            round256 (bool): Whether to use round256 deployment geometry.
            px_budget (Optional[int]): Optional per-clip round256 pixel budget.
            seed (int): Base random seed.
            conversation_mode (McqaConversationMode): Qwen conversation context
                policy.
            scorer_prompt_mode (McqaScorerPromptMode): Visual-scorer text policy.

        Returns:
            None.
        """
        super().__init__(
            video_dir,
            pretrained=pretrained,
            max_pixels=max_pixels,
            pruner_frame_px=pruner_frame_px,
            round256=round256,
            px_budget=px_budget,
            seed=seed,
            conversation_mode=conversation_mode,
            scorer_prompt_mode=scorer_prompt_mode,
        )
        self.entries: list[McqaEntry] = entries
        self.frame_counts: tuple[int, ...] = tuple(frame_counts)

    def __len__(self) -> int:
        """Number of train QA pairs."""
        return len(self.entries)

    def _eligible_frames(self, video_path: Path) -> list[int]:
        """Frame counts that fit the round256 px budget (probes native dims)."""
        if not (self.round256 and self.px_budget is not None):
            return list(self.frame_counts)
        nh, nw = _probe_native_hw(video_path)
        return round256_eligible_frames(nh, nw, list(self.frame_counts), self.px_budget)

    def _try_get(self, i: int) -> Optional[dict[str, Any]]:
        """Decode+assemble entry ``i`` at a random eligible T, or None on failure."""
        assert self._rng is not None
        entry: McqaEntry = self.entries[i]
        video_path: Path = self.video_dir / f"{entry.sample_id}.mp4"
        try:
            eligible: list[int] = self._eligible_frames(video_path)
            if not eligible:
                return None  # too big to fit at any frame count -> skip
            T: int = self._rng.choice(eligible)
            return self._decode_and_assemble(entry, T)
        except Exception as e:  # noqa: BLE001 -- one bad video shouldn't kill the run
            import sys

            print(
                f"[mcqa][warn] sample {entry.sample_id}: {type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )
            return None

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return a valid sample, retrying RANDOM indices on load failure."""
        self._ensure_worker()
        assert self._rng is not None
        n: int = len(self.entries)
        item: Optional[dict[str, Any]] = self._try_get(index)
        if item is not None:
            return item
        for _ in range(_MAX_LOAD_RETRIES):
            item = self._try_get(self._rng.randrange(n))
            if item is not None:
                return item
        raise RuntimeError(
            f"{_MAX_LOAD_RETRIES + 1} MCQA samples failed to load (first index {index}) "
            "-- likely a systemic issue (missing videos / bad env)."
        )


class McqaGoldValDataset(_McqaDatasetBase):
    """Validation set indexed by ``(entry, frame_count)`` UNITS (deterministic).

    Each item is one validation unit -- the SAME sample decoded at a FIXED frame
    count -- so the loop can measure ``val/loss@{128,256,512}`` on identical clips
    every epoch. ``units`` is THIS rank's pixel-budget-balanced slice (see
    :func:`build_balanced_val_units`). A bad clip yields a ``{"_skip": True}``
    marker the loop drops (no random retry -- retrying would double-count a unit).

    Attributes:
        entries (list[McqaEntry]): the full val split (indexed by unit).
        units (list[tuple[int, int]]): this rank's ``(entry_idx, frame_count)``.
    """

    def __init__(
        self,
        entries: list[McqaEntry],
        units: list[tuple[int, int]],
        video_dir: Path,
        *,
        pretrained: str = "Qwen/Qwen3.5-4B",
        max_pixels: int = 200704,
        pruner_frame_px: Optional[int] = 448,
        round256: bool = False,
        px_budget: Optional[int] = None,
        seed: int = 42,
        conversation_mode: McqaConversationMode = McqaConversationMode.CURRENT_ONLY,
        scorer_prompt_mode: McqaScorerPromptMode = (
            McqaScorerPromptMode.CURRENT_QUESTION
        ),
    ) -> None:
        """Store validation rows, units, and shared processing configuration.

        Args:
            entries (list[McqaEntry]): Validation rows indexed by ``units``.
            units (list[tuple[int, int]]): Rank-local entry/frame-count units.
            video_dir (Path): Flat directory containing source videos.
            pretrained (str): Qwen processor identifier.
            max_pixels (int): Non-round256 per-frame area budget.
            pruner_frame_px (Optional[int]): Optional scorer-frame shorter-side cap.
            round256 (bool): Whether to use round256 deployment geometry.
            px_budget (Optional[int]): Optional per-clip round256 pixel budget.
            seed (int): Base random seed.
            conversation_mode (McqaConversationMode): Qwen conversation context
                policy.
            scorer_prompt_mode (McqaScorerPromptMode): Visual-scorer text policy.

        Returns:
            None.
        """
        super().__init__(
            video_dir,
            pretrained=pretrained,
            max_pixels=max_pixels,
            pruner_frame_px=pruner_frame_px,
            round256=round256,
            px_budget=px_budget,
            seed=seed,
            conversation_mode=conversation_mode,
            scorer_prompt_mode=scorer_prompt_mode,
        )
        self.entries: list[McqaEntry] = entries
        self.units: list[tuple[int, int]] = units

    def __len__(self) -> int:
        """Number of validation units assigned to this rank."""
        return len(self.units)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Decode+assemble unit ``index`` at its fixed T, or a skip marker on failure."""
        self._ensure_worker()
        entry_idx, T = self.units[index]
        entry: McqaEntry = self.entries[entry_idx]
        try:
            return self._decode_and_assemble(entry, T)
        except Exception as e:  # noqa: BLE001 -- drop a bad val clip (don't retry)
            import sys

            print(
                f"[mcqa-val][warn] sample {entry.sample_id} T={T}: "
                f"{type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )
            return {"_skip": True}


def build_balanced_val_units(
    val_entries: list[McqaEntry],
    video_dir: Path,
    *,
    frame_counts: tuple[int, ...],
    round256: bool,
    px_budget: Optional[int],
    max_pixels: int,
    n_ranks: int,
) -> tuple[list[list[tuple[int, int]]], int]:
    """Assign ``(entry_idx, frame_count)`` val units to ``n_ranks`` balanced by pixels.

    Probes each val clip's native dims once (frame 0) to get its per-clip pixel
    budget ``T * per_frame`` (``per_frame`` = round256 target area, else the
    non-round256 ``max_pixels`` cost proxy); keeps only units that fit
    ``px_budget`` (None = every frame count). Then greedy longest-processing-time:
    sort units by budget descending and give each to the currently-least-loaded
    rank -> the per-rank total budgets are balanced so all ``n_ranks`` GPUs finish
    validation together (no straggler). Deterministic, so every rank computes the
    identical assignment and reads its own slice. Unreadable clips are dropped.

    Args:
        val_entries (list[McqaEntry]): the val split.
        video_dir (Path): flat ``{id}.mp4`` dir.
        frame_counts (tuple[int, ...]): frame counts to validate at.
        round256 (bool): round256 geometry (pixel cost from the target dims).
        px_budget (Optional[int]): per-clip pixel ceiling; None = no cap.
        max_pixels (int): non-round256 per-frame cost proxy.
        n_ranks (int): number of dp ranks to balance across.

    Returns:
        tuple[list[list[tuple[int, int]]], int]: (per_rank_units, n_dropped) where
        ``per_rank_units[r]`` is rank ``r``'s list of ``(entry_idx, frame_count)``.
    """
    budgets: list[tuple[int, int, int]] = []  # (pixel_budget, entry_idx, T)
    n_dropped: int = 0
    for entry_idx, e in enumerate(val_entries):
        vp: Path = video_dir / f"{e.sample_id}.mp4"
        try:
            nh, nw = _probe_native_hw(vp)
        except Exception:  # noqa: BLE001 -- unreadable clip -> drop from val
            n_dropped += 1
            continue
        if round256:
            tw, th = round256_target(nh, nw)
            per_frame: int = tw * th
        else:
            per_frame = min(nh * nw, max_pixels)
        for T in frame_counts:
            pb: int = T * per_frame
            if px_budget is None or pb <= px_budget:
                budgets.append((pb, entry_idx, T))
    budgets.sort(reverse=True)  # largest first (LPT bin-packing)
    per_rank: list[list[tuple[int, int]]] = [[] for _ in range(n_ranks)]
    load: list[int] = [0] * n_ranks
    for pb, entry_idx, T in budgets:
        r: int = min(range(n_ranks), key=lambda k: load[k])
        per_rank[r].append((entry_idx, T))
        load[r] += pb
    return per_rank, n_dropped


def collate_mcqa(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Batch size is 1 -- return the single item (may be a ``{"_skip": True}`` marker)."""
    assert len(batch) == 1, "McqaGoldDataset must run with batch_size=1"
    return batch[0]
