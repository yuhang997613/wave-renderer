# Wave-Field Software Renderer — developer shortcuts.
# Optional: each target is a one-line python command documented in README.md.
# GNU make required; on Windows use `mingw32-make` or run the commands directly.

PYTHON ?= python
# UTF-8 console: the report tables are bilingual and non-ASCII.
PYTHONIOENCODING ?= utf-8
export PYTHONIOENCODING

.DEFAULT_GOAL := help
.PHONY: help verify smoke demo bench clean

help:
	@echo targets:
	@echo   verify  hash + compile + README-link self-check, via python verify.py
	@echo   smoke   verify + import smoke over the self-contained modules
	@echo   demo    run both self-checking demos, 2D ~10s and 3D ~30s
	@echo   bench   bounded benchmarks: GPGPU model, WATT-LLM self-test
	@echo   clean   remove __pycache__ directories

verify:
	$(PYTHON) verify.py

smoke: verify
	$(PYTHON) -c "import weave_render, weave_rt_render, benchmarks.weave_gpgpu_benchmark, benchmarks.watt_llm; print('import-smoke OK')"

demo:
	$(PYTHON) weave_render.py
	$(PYTHON) weave_rt_render.py

bench:
	$(PYTHON) benchmarks/weave_gpgpu_benchmark.py
	$(PYTHON) benchmarks/watt_llm.py

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; print('clean: __pycache__ removed')"
