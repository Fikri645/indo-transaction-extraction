.PHONY: help install models data train eval all app test lint clean

PY ?= python

help:
	@echo "Targets:"
	@echo "  install  pip install -r requirements.txt"
	@echo "  models   download base models (Qwen2.5-3B, Gemma-4-E2B, Phi-3.5-mini)"
	@echo "  data     generate synthetic Indonesian transaction dataset"
	@echo "  train    fine-tune the default model (QLoRA/DoRA)"
	@echo "  eval     evaluate the default fine-tuned model"
	@echo "  all      run the full multi-model + method-ablation comparison"
	@echo "  app      launch the Gradio demo"
	@echo "  test     run unit tests"
	@echo "  lint     flake8"

install:
	$(PY) -m pip install -r requirements.txt

models:
	$(PY) scripts/download_models.py

data:
	$(PY) scripts/make_dataset.py

train:
	$(PY) scripts/run_sft.py --model qwen2.5-3b --method dora

eval:
	$(PY) scripts/run_eval.py --model qwen2.5-3b --method dora

all:
	$(PY) scripts/run_all_experiments.py

app:
	$(PY) app/gradio_app.py

test:
	$(PY) -m pytest tests/ -v

lint:
	flake8 src/ tests/ scripts/ app/

clean:
	rm -rf __pycache__ */__pycache__ .pytest_cache mlruns
