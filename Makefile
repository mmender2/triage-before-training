PY ?= python

.PHONY: paper figures data verify

# Rebuild every number and the PDF from results/ (no API key, no data needed).
paper:
	$(PY) src/macros.py
	cd paper && tectonic paper.tex

# Download VTaC v1.1 windows and labels, and the 2015 Challenge training set (~900 MB).
data:
	$(PY) src/vt_fetch.py
	$(PY) src/z_compare.py fetch
	$(PY) src/fetch_c2015.py
	$(PY) src/x_c2015.py convert-all

# Recompute the headline numbers with separate code and check the data (needs `make data`).
verify:
	$(PY) src/verify_vt.py

# Redraw the figures (fig1 and fig4 need `make data`).
figures:
	$(PY) src/make_figures.py
	$(PY) src/h_misses.py
