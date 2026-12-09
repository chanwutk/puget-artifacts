# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared helpers for the ``exprs/<X>/gen_slurm*.py`` SLURM emitters.

Four concerns, split into focused modules:

* :mod:`stove.slurm._sbatch` -- pure text builders for the ``#SBATCH`` header
  block (:func:`render_sbatch_header`) and the ``source/activate/cd`` preamble
  (:func:`render_run_step`).
* :mod:`stove.slurm._packed_array` -- the slice-sharded array *script* builder
  (:func:`render_packed_array`), which renders both the 1-GPU-per-slice shape
  and the packed P-slices-per-allocation shape from one code path. Callers
  supply the per-slice shell as a :class:`SliceContext` -> ``str`` callback.
* :mod:`stove.slurm._submit` -- exact-byte authenticated submission, frozen
  script provenance, JID parsing, and atomic monitor receipts/manifests.
* :mod:`stove.slurm._source_snapshot` -- atomic, content-authenticated exports
  of a clean Git commit and every pinned recursive submodule.

Nothing here imports ``stove.paths``, torch, or anything GPU-bound, so it
imports cleanly in the HPC login environment. Emitters still resolve their own
absolute log/result paths via ``stove.paths`` and pass the baked strings in.
"""

from stove.slurm._atomic import atomic_write_text
from stove.slurm._directory_bootstrap import (
    DirectoryBootstrap,
    render_directory_bootstrap,
    submit_directory_bootstrap,
)
from stove.slurm._job_state import job_state, JobState
from stove.slurm._packed_array import (
    PACK_INDENT,
    PACK_SLICE_VAR,
    render_packed_array,
    SliceContext,
)
from stove.slurm._sbatch import (
    render_run_step,
    render_sbatch_header,
    SBATCH_VALUE_FREE_OPTIONS,
    UNSAFE_PREEXEC_ENVIRONMENT_VARIABLES,
    validate_sbatch_options,
    validate_source_bound_script,
)
from stove.slurm._source_snapshot import (
    prepare_source_snapshot,
    require_authenticated_source_script_bytes,
    require_authenticated_source_scripts,
    SOURCE_SNAPSHOT_MANIFEST,
    source_snapshot_provenance,
    SOURCE_SNAPSHOT_ROOT_ENV,
    SourceSnapshot,
    SourceSnapshotError,
    SourceSnapshotPublicationWarning,
    verify_source_snapshot,
)
from stove.slurm._submit import (
    AuthenticatedSbatchRun,
    AuthenticatedScriptBatch,
    capture_script_identity,
    extract_jid,
    IndependentSubmissionResult,
    parse_parsable_jid,
    preflight_authenticated_scripts,
    run_authenticated_sbatch,
    SbatchJobIdError,
    SbatchRejectedError,
    ScriptIdentity,
    source_submission_receipt_path,
    submission_bookkeeping_lock,
    SUBMISSION_SOURCE_RECEIPT_SUFFIX,
    submit_authenticated_script,
    submit_independent,
    submit_independent_with_provenance,
    SubmittedScript,
    write_jids,
    write_source_submission_receipt,
)

__all__ = [
    "atomic_write_text",
    "DirectoryBootstrap",
    "JobState",
    "render_directory_bootstrap",
    "job_state",
    "submit_directory_bootstrap",
    "render_sbatch_header",
    "render_run_step",
    "SBATCH_VALUE_FREE_OPTIONS",
    "UNSAFE_PREEXEC_ENVIRONMENT_VARIABLES",
    "validate_sbatch_options",
    "validate_source_bound_script",
    "prepare_source_snapshot",
    "require_authenticated_source_script_bytes",
    "require_authenticated_source_scripts",
    "verify_source_snapshot",
    "SourceSnapshot",
    "SourceSnapshotError",
    "SourceSnapshotPublicationWarning",
    "source_snapshot_provenance",
    "SOURCE_SNAPSHOT_MANIFEST",
    "SOURCE_SNAPSHOT_ROOT_ENV",
    "render_packed_array",
    "SliceContext",
    "PACK_SLICE_VAR",
    "PACK_INDENT",
    "extract_jid",
    "AuthenticatedSbatchRun",
    "AuthenticatedScriptBatch",
    "capture_script_identity",
    "IndependentSubmissionResult",
    "parse_parsable_jid",
    "preflight_authenticated_scripts",
    "SUBMISSION_SOURCE_RECEIPT_SUFFIX",
    "ScriptIdentity",
    "submission_bookkeeping_lock",
    "source_submission_receipt_path",
    "SbatchJobIdError",
    "SbatchRejectedError",
    "SubmittedScript",
    "run_authenticated_sbatch",
    "submit_authenticated_script",
    "submit_independent",
    "submit_independent_with_provenance",
    "write_source_submission_receipt",
    "write_jids",
]
