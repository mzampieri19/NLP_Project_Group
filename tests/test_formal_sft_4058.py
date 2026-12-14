"""Local regression checks for the training loop; no GPU or weights required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import transformers.trainer
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, TrainerCallback, TrainingArguments, set_seed

from src.training.formal_sft_4058 import (
    EFFECTIVE_BATCH,
    EPOCHS,
    ROWS,
    STEPS_PER_EPOCH,
    collate_rows,
    recorded_trainer_class,
)
from src.training.sft_4058_resume import preserve_epoch_on_skip


class StopAndSave(TrainerCallback):
    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            control.should_save = control.should_training_stop = True


class FormalSFTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_padding_and_prompt_are_ignored(self):
        batch = collate_rows(
            [
                {"input_ids": [1, 2, 3, 4], "start": 2, "index": 0},
                {"input_ids": [1, 2], "start": 1, "index": 1},
            ],
            0,
        )
        self.assertEqual(batch["labels"].tolist(), [[-100, -100, 3, 4], [-100, 2, -100, -100]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 0, 0]])

    def test_token_normalized_accumulation(self):
        rows = [
            {
                "id": str(i),
                "index": i,
                "input_ids": [1, 2, *([3 + i % 7] * (1 + i % 4))],
                "start": 2,
            }
            for i in range(EFFECTIVE_BATCH)
        ]
        with TemporaryDirectory() as tmp:
            reference = self.run_tiny(Path(tmp) / "full", rows, 16, steps=1, dropout=0.0)[2]
            accumulated = self.run_tiny(Path(tmp) / "accum", rows, 1, steps=1, dropout=0.0)[2]
        # AdamW can magnify tiny differences in gradients close to zero.
        for key in reference:
            torch.testing.assert_close(accumulated[key], reference[key], rtol=1e-4, atol=2e-7)

    def test_full_exposure_and_resume(self):
        rows = [
            {"id": str(i), "index": i, "input_ids": [1, 2, 3 + i % 7, 4], "start": 2}
            for i in range(ROWS)
        ]
        with TemporaryDirectory() as tmp:
            reference, full_state, weights = self.run_tiny(Path(tmp) / "full", rows, 4)
            resumed, paused, _ = self.run_tiny(Path(tmp) / "resume", rows, 4, stop=127)
            self.assertEqual(paused.global_step, 127)
            resumed, resume_state, restored = self.run_tiny(
                Path(tmp) / "resume",
                rows,
                4,
                order=resumed,
                checkpoint=Path(tmp) / "resume/checkpoint-127",
            )
        self.assertEqual(full_state.global_step, STEPS_PER_EPOCH * EPOCHS)
        self.assertEqual(resume_state.global_step, full_state.global_step)
        self.assertEqual(resume_state.epoch, EPOCHS)
        self.assertEqual(resumed, reference)
        for epoch in range(EPOCHS):
            self.assertEqual(
                set(reference[epoch * ROWS : (epoch + 1) * ROWS]), {row["id"] for row in rows}
            )
        for name in weights:
            torch.testing.assert_close(weights[name], restored[name], rtol=0, atol=0)

    def test_resume_midway_through_second_epoch(self):
        rows = [
            {"id": str(i), "index": i, "input_ids": [1, 2, 3 + i % 7, 4], "start": 2}
            for i in range(42)
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected, full, weights = self.run_tiny(root / "full", rows, 1)
            prefix, paused, _ = self.run_tiny(root / "resume", rows, 1, stop=5)
            self.assertEqual(paused.global_step, 5)
            self.assertEqual(len(prefix), 74)
            original = transformers.trainer.skip_first_batches
            with patch.object(
                transformers.trainer, "skip_first_batches", preserve_epoch_on_skip(original)
            ):
                order, finished, restored = self.run_tiny(
                    root / "resume", rows, 1, order=prefix,
                    checkpoint=root / "resume/checkpoint-5",
                )
        self.assertEqual(finished.global_step, full.global_step)
        self.assertEqual(order, expected)
        for name in weights:
            torch.testing.assert_close(weights[name], restored[name], rtol=0, atol=0)

    def run_tiny(
        self,
        path,
        rows,
        micro_batch,
        *,
        steps=-1,
        dropout=0.05,
        stop=None,
        order=None,
        checkpoint=None,
    ):
        set_seed(42)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=16,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
        )
        model = get_peft_model(
            model,
            LoraConfig(
                r=2,
                lora_alpha=4,
                lora_dropout=dropout,
                target_modules="all-linear",
                task_type="CAUSAL_LM",
            ),
        )
        args = TrainingArguments(
            output_dir=str(path),
            use_cpu=True,
            per_device_train_batch_size=micro_batch,
            gradient_accumulation_steps=EFFECTIVE_BATCH // micro_batch,
            seed=42,
            data_seed=42,
            num_train_epochs=EPOCHS,
            max_steps=steps,
            learning_rate=1e-4,
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            remove_unused_columns=False,
            report_to="none",
            disable_tqdm=True,
            logging_strategy="no",
            save_strategy="no",
            accelerator_config={"use_seedable_sampler": True},
        )
        order = [] if order is None else order
        trainer = recorded_trainer_class()(
            model=model,
            args=args,
            train_dataset=rows,
            data_collator=lambda rows: collate_rows(rows, 0),
            sample_order=order,
            callbacks=[StopAndSave(stop)] if stop is not None else [],
        )
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        return (
            order,
            trainer.state,
            {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad},
        )


if __name__ == "__main__":
    unittest.main()
