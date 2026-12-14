.DEFAULT_GOAL := help

VENV := .venv
PY := $(VENV)/bin/python
BIN := $(VENV)/bin
PRE_COMMIT_CONFIG := config/.pre-commit-config.yaml

.PHONY: help setup lint format clean-nb check commit docker-build docker-run docker-stop fetch-ed esconv-split extract-turns source-qc pilot-contexts teacher-pilot teacher-pilot-sheet prompt-pilot prompt-pilot-sheet sample-formal generate-formal qc-formal export-formal audit-sheet audit-score audit-agree audit-resample audit-llm-score

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup: ## Create a local venv, install dev dependencies into it, and install git hooks
	python3 -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r config/requirements/dev.txt
	$(BIN)/pre-commit install -c $(PRE_COMMIT_CONFIG) --hook-type pre-commit --hook-type commit-msg

lint: ## Run ruff + nbqa checks (no fixes)
	$(BIN)/ruff check .
	$(BIN)/nbqa ruff .

format: ## Auto-fix and format Python code and notebooks
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .
	$(BIN)/nbqa ruff --fix .

clean-nb: ## Strip output/metadata from notebooks
	$(BIN)/nbstripout --all **/*.ipynb 2>/dev/null || find . -name '*.ipynb' -exec $(BIN)/nbstripout {} +

check: ## Run all pre-commit hooks against every file (what CI runs)
	$(BIN)/pre-commit run -c $(PRE_COMMIT_CONFIG) --all-files

commit: ## Interactively build a Conventional Commit message
	$(BIN)/cz commit

### Pipeline

select-pairs:
	python3 -m src.data.select_turns --esconv data/ESConv.json --out results/pilot/work

generate-pairs-10:
	python3 -m src.data.generate_pairs --work results/pilot/work --config config/data/pilot_rewrite.json --limit 10

generate-pairs-all:
	python3 -m src.data.generate_pairs --work results/pilot/work --config config/data/pilot_rewrite.json

check-pairs:
	python3 -m src.data.check_pairs --work results/pilot/work

finalize-pairs:
	python3 -m src.data.finalize_pairs --work results/pilot/work

process: # selects pairs, generates new sets, checks pairs
	make select-pairs generate-pairs-10 check-pairs finalize-pairs

### Formal dataset (Week 9+)

ED_URL := https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz
ED_DIR := data/empatheticdialogues/empatheticdialogues

fetch-ed: ## Download the official EmpatheticDialogues release into data/empatheticdialogues/
	mkdir -p data/empatheticdialogues
	test -f $(ED_DIR)/train.csv || (curl -sSfL -o data/empatheticdialogues/empatheticdialogues.tar.gz $(ED_URL) && tar -xzf data/empatheticdialogues/empatheticdialogues.tar.gz -C data/empatheticdialogues)

esconv-split: ## Freeze the ESConv 80/10/10 project split (seed 42, same as the pilot)
	python3 -m src.data.make_splits --esconv data/ESConv.json --out formal/splits/esconv_split.json

extract-turns: fetch-ed ## Step 1: extract all train supporter/listener turns into formal/extract/
	python3 -m src.data.extract_turns --esconv data/ESConv.json --esconv_split formal/splits/esconv_split.json --ed_dir $(ED_DIR) --out formal/extract

docker-build: ## Build the dev environment image
	docker build -f config/docker/Dockerfile -t nlp-project-group .

docker-run: ## Run Jupyter Lab in the dev container, mounting the repo
	docker run --rm -it --name nlp-dev -p 8888:8888 -v $(PWD):/app nlp-project-group

docker-stop: ## Stop the running dev container
	docker stop nlp-dev

source-qc: ## Step 2: mark every extracted turn PASS/REMOVE into formal/qc/
	python3 -m src.data.source_qc --extract formal/extract --out formal/qc --overrides formal/qc/source_qc_overrides.csv

TEACHERS := gpt-5.6-sol gpt-4o-2024-08-06

pilot-contexts: ## Step 3: pick the 10 teacher-pilot contexts (5 ESConv from Week 5 + 5 ED)
	python3 -m src.data.pick_pilot_contexts --out formal/teacher_pilot/pilot_contexts.jsonl

teacher-pilot: ## Step 3: generate Neutral+Empathy with both teachers (needs OPENAI_API_KEY)
	for t in $(TEACHERS); do $(PY) -m src.data.generate_rewrites --teacher formal/teachers/$$t.json --ids formal/teacher_pilot/pilot_contexts.jsonl --out formal/teacher_pilot || exit 1; done

teacher-pilot-sheet: ## Step 3: build the blinded 40-row sheet for Nikhil (key stays with Michael)
	python3 -m src.data.teacher_pilot_sheet build --gen $(addprefix formal/teacher_pilot/,$(TEACHERS))

prompt-pilot: ## v2.1 validation: GPT-5.6 Sol (medium) on the 10 pilot contexts (needs OPENAI_API_KEY)
	$(PY) -m src.data.generate_rewrites --teacher formal/teachers/gpt-5.6-sol-medium.json --prompts formal/prompts/v2.1 --ids formal/teacher_pilot/pilot_contexts.jsonl --out formal/prompt_pilot_v2.1

prompt-pilot-sheet: ## v2.1 validation: blinded 18-row sheet for Nikhil (pair_001 excluded; key stays with Michael)
	python3 -m src.data.prompt_pilot_sheet build --gen formal/prompt_pilot_v2.1/gpt-5.6-sol-medium

sample-formal: ## Week 10: conversation-first stratified sample -> formal/sample/v0.1/ (held-out list applied by default)
	python3 -m src.data.sample_formal --out formal/sample/v0.1 --exclude_convs $(or $(EXCLUDE),formal/splits/held_out_eval_convs.txt)

GEN_DIR := formal/generation/gpt-5.6-sol-medium
WORKERS ?= 16
VERSION ?= v0.1

generate-formal: ## Week 10: Neutral+Empathy, Sol medium + v2.1, WORKERS parallel calls; resumable; REDO=1 re-calls INVALID_JSON rows (needs OPENAI_API_KEY)
	$(PY) -m src.data.generate_rewrites --teacher formal/teachers/gpt-5.6-sol-medium.json --prompts formal/prompts/v2.1 --ids formal/sample/v0.1/sample_ids.jsonl --out formal/generation --workers $(WORKERS) $(if $(REDO),--redo_invalid)

qc-formal: ## Week 10: automated QC on 100% of generated records -> formal/generation/qc/
	python3 -m src.data.qc_generation --gen $(GEN_DIR) --out formal/generation/qc

export-formal: ## Week 10: export formal/release/$(VERSION)/ (add CORRECTIONS=formal/release/corrections.csv for v1.0)
	python3 -m src.data.export_dataset --version $(VERSION) --gen $(GEN_DIR) $(if $(CORRECTIONS),--corrections $(CORRECTIONS))

AUDIT := formal/audit/$(VERSION)

audit-sheet: ## Week 10: blind A/B audit sheets: 15% stratified for Nikhil, 22% of that for Rong (key stays with Michael)
	python3 -m src.data.audit_sheet build --release formal/release/$(VERSION)

audit-resample: ## Week 10 (revised 11-15): human audit = Rong's 135 pairs, new blind sheet for Nikhil; 150 disjoint pairs for the LLM audit
	python3 -m src.data.audit_sheet resample --release formal/release/$(VERSION)

audit-score: ## Week 10: unblind one rater's sheet -> training_data_audit_<rater>.csv, audit_summary, corrections_todo_<rater>.csv (FILLED=... RATER=nikhil|rong)
	python3 -m src.data.audit_sheet score --filled $(FILLED) --rater $(or $(RATER),nikhil) --key $(AUDIT)/audit_key.json

audit-agree: ## Week 10: Nikhil vs Rong agreement (weighted kappa / Cohen's kappa) (A=... B=...)
	python3 -m src.data.audit_sheet agree --a $(A) --b $(B) --key $(AUDIT)/audit_key.json

audit-llm-score: ## Week 10: unblind the two LLM audit files -> llm/llm_flags_to_verify.csv (FILLED="a.csv b.csv" MODELS="m1 m2")
	python3 -m src.data.audit_sheet llm-score --filled $(FILLED) --models $(MODELS) --key $(AUDIT)/audit_key.json
