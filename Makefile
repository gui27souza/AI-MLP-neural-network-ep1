# ==============================================================================
#  Configuração do Ambiente
# ==============================================================================

PYTHON ?= $(if $(wildcard venv/bin/python),venv/bin/python,python3)

.PHONY: help main lab_logic_gates lab_mesa_test grid_search evaluate evaluate_grid full_pipeline full_grid_pipeline

# ==============================================================================
#  Ajuda
# ==============================================================================

help:
	@echo
	@echo "== MLP from Scratch: OCR A-Z =="
	@echo
	@echo "====> full_pipeline -> treino + avaliacao completa (relatorio, graficos, CSVs em results/)"
	@echo "      Ex: make full_pipeline NUM_EPOCHS=120 HIDDEN_NEURONS=48 LEARN_RATE=0.005 MOMENTUM=0.85 PATIENCE=5 VAL_RATIO=0.30"
	@echo
	@echo "====> main -> apenas treino (checkpoint .json em models/)"
	@echo "      Ex: make main NUM_EPOCHS=120 HIDDEN_NEURONS=48 LEARN_RATE=0.005 MOMENTUM=0.85 PATIENCE=5 VAL_RATIO=0.30"
	@echo
	@echo "====> evaluate -> avalia um checkpoint salvo (matriz de confusao, curvas, relatorio)"
	@echo "      Ex: make evaluate MODEL=models/mlp_caracteres_acc85.4_h48.json"
	@echo
	@echo "====> full_grid_pipeline -> grid search + analise grafica (heatmaps e sensibilidade)"
	@echo "      Ex: make full_grid_pipeline MAX_EPOCHS=120 VAL_RATIOS=0.3 HIDDEN_NEURONS=16,48,64 LEARN_RATE=0.005,0.025 MOMENTUM=0.0,0.85 PATIENCE=5"
	@echo
	@echo "====> grid_search -> apenas o grid search (modelos em models/grid_search/)"
	@echo "====> evaluate_grid -> analise grafica de um grid ja executado"
	@echo "      Ex: make evaluate_grid DIR=models/grid_search/<pasta>"
	@echo
	@echo "====> lab_mesa_test -> valida o backpropagation contra um exemplo numerico de referencia"
	@echo "====> lab_logic_gates -> convergencia em AND, OR e XOR"
	@echo "      Ex: make lab_logic_gates NUM_EPOCHS=1000"
	@echo

main:
	@NUM_EPOCHS="$(NUM_EPOCHS)" \
	LEARN_RATE="$(LEARN_RATE)" \
	HIDDEN_NEURONS="$(HIDDEN_NEURONS)" \
	MOMENTUM="$(MOMENTUM)" \
	VAL_RATIO="$(VAL_RATIO)" \
	TARGET_MSE="$(TARGET_MSE)" \
	PATIENCE="$(PATIENCE)" \
	PRINT_INTERVAL="$(PRINT_INTERVAL)" \
	SEED="$(SEED)" \
	NOISE_RATE="$(NOISE_RATE)" \
	AUGMENT_COPIES="$(AUGMENT_COPIES)" \
	STRATIFIED="$(STRATIFIED)" \
	$(PYTHON) -m src.main

lab_logic_gates:
	@NUM_EPOCHS="$(or $(NUM_EPOCHS),1000)" \
	SEED="$(SEED)" \
	$(PYTHON) -m lab.logic_gates.logic_gates

lab_mesa_test:
	@$(PYTHON) -m lab.mesa_test.mesa_test

grid_search:
	@MAX_EPOCHS="$(MAX_EPOCHS)" \
	VAL_RATIOS="$(VAL_RATIOS)" \
	HIDDEN_NEURONS="$(HIDDEN_NEURONS)" \
	LEARN_RATE="$(LEARN_RATE)" \
	MOMENTUM="$(MOMENTUM)" \
	PATIENCE="$(PATIENCE)" \
	TARGET_MSE="$(TARGET_MSE)" \
	MIN_ACC_THRESHOLD="$(MIN_ACC_THRESHOLD)" \
	SEED="$(SEED)" \
	NOISE_RATES="$(NOISE_RATES)" \
	AUGMENT_COPIES="$(AUGMENT_COPIES)" \
	$(PYTHON) -m src.experiments.grid_search

evaluate:
	@MODEL="$(MODEL)" $(PYTHON) -m lab.evaluation.evaluator

evaluate_grid:
	@GRID_DIR="$(or $(GRID_DIR),$(DIR))" $(PYTHON) -m lab.analysis.grid_evaluator

full_grid_pipeline: grid_search
	@if [ -f "models/grid_search/.latest_grid.txt" ]; then \
		LATEST_GRID=$$(cat models/grid_search/.latest_grid.txt); \
		echo ""; \
		echo "== Executando analise e geracao de graficos do Grid Search: $$LATEST_GRID =="; \
		echo ""; \
		$(PYTHON) -m lab.analysis.grid_evaluator "$$LATEST_GRID"; \
	else \
		echo "Aviso: Nenhum diretorio de grid search foi registrado."; \
	fi

full_pipeline: main
	@if [ -f "models/.latest_model.txt" ]; then \
		LATEST_MODEL=$$(cat models/.latest_model.txt); \
		echo ""; \
		echo "== Iniciando avaliacao automatica do modelo gerado: $$LATEST_MODEL =="; \
		echo ""; \
		MODEL="$$LATEST_MODEL" $(PYTHON) -m lab.evaluation.evaluator; \
	else \
		echo "Aviso: Nenhum modelo foi registrado para avaliacao."; \
	fi
