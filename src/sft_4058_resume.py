"""Preserve and verify the frozen sample sequence on a mid-epoch resume."""

from importlib.metadata import version
from pathlib import Path


def preserve_epoch_on_skip(skip_batches):
    def skip_at_epoch(dataloader, num_batches=0):
        epoch = dataloader.iteration
        remainder = skip_batches(dataloader, num_batches)
        remainder.set_epoch(epoch)
        return remainder

    return skip_at_epoch


def configure_verified_resume(sft, release, input_root, run, model, condition, seed, sampler_report):
    import transformers.trainer as hf_trainer
    from accelerate.data_loader import SeedableRandomSampler

    if version("accelerate") != "1.12.0" or version("transformers") != "4.57.6":
        raise RuntimeError("The resume fix requires the tested package versions")
    snapshot, cache = sft.workspace_paths(input_root, model)
    rows = sft.read_cached_rows(cache, condition, sft.preflight(release, model, snapshot, cache))
    sampler = SeedableRandomSampler(rows, data_seed=seed)
    expected = []
    hashes = []
    for epoch in range(sft.EPOCHS):
        sampler.set_epoch(epoch)
        ids = [rows[index]["id"] for index in sampler]
        expected.extend(ids)
        hashes.append(sft.digest("\n".join(ids).encode()))
    report = sft.read_json(sampler_report)["models"][model][str(seed)]
    if hashes != report["sample_order_sha256_by_epoch"]:
        raise RuntimeError("The computed order does not match the frozen CPU sampler report")
    checkpoints = [p for p in run.glob("checkpoint-*") if sft.checkpoint_complete(p)]
    checkpoint = max(checkpoints, key=lambda p: int(p.name.split("-")[-1]))
    start = sft.read_json(checkpoint / "sample_order.json")
    if start != expected[:len(start)]:
        raise RuntimeError("The starting checkpoint has a mismatched sample order")

    original_skip = hf_trainer.skip_first_batches
    original_factory = sft.recorded_trainer_class
    base = original_factory()

    class ResumeOrderTrainer(base):
        def training_step(self, model, inputs, num_items_in_batch=None):
            ids = [self.train_dataset[i]["id"] for i in inputs["row_indices"].tolist()]
            position = len(self.sample_order)
            if ids != expected[position:position + len(ids)]:
                raise RuntimeError(f"Sample order diverged before training on sample {position}")
            return super().training_step(model, inputs, num_items_in_batch)

    hf_trainer.skip_first_batches = preserve_epoch_on_skip(original_skip)
    sft.recorded_trainer_class = lambda: ResumeOrderTrainer

    def restore():
        hf_trainer.skip_first_batches = original_skip
        sft.recorded_trainer_class = original_factory

    return restore


def resume_source_sha256(sft):
    return sft.file_digest(Path(__file__))
