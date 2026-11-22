# Puget artifacts

## Implementation

Before changing a model, training recipe, or data pipeline, trace the corresponding paper implementation. Start with [the source map](transfers/SOURCE_MAP.tsv) and inspect the original checkout through `transfers/expr`. Port and reuse the behavior the artifact needs. Add fresh code only where the port or cleanup requires it. Larger refactors, such as consolidating the released model, should preserve the relevant behavior and document intentional differences.

The public implementation runs independently of the original checkout. Keep code that references the original checkout under `transfers/` and access it through `transfers/expr`.

## Equivalence tests

When the original and cleaned implementations can both run on CPU with small fixtures and without the training dataset, try a side-by-side equivalence test before finishing the change. Feed both the same inputs and compare the outcomes that matter, such as selected IDs, labels, shapes, or tensor values. Keep tests that use the original checkout in `transfers/tests/`. Report any parity check you could not run or any intentional difference the test exposed.
