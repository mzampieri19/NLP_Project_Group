# Data access

The [evaluation sources](../evaluation/DATA_SOURCES.md) document the datasets,
prompt adaptation, and frozen evaluation split. Training uses ESConv and
EmpatheticDialogues. Obtain source data through the original projects and follow
the terms of each release. Place the ESConv input at `data/ESConv.json` before
running `make extract-turns`.

Full reruns may require access to source text, model outputs, and scoring records
held by the team.
Some earlier training and evaluation assets are present in the course repository.
Review original dataset terms and the contents of those files before redistributing
them or using the repository as a submission supplement.
