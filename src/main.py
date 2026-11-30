# ===== IMPORTS ==============================

from src.core.builder import build_mlp
from src.data.dataset_loader import DatasetLoader
from src.persistence.mlp_persister import MLPPersister
from src.training.config import TrainConfig
from src.training.orchestrator import Orchestrator

# =====


if __name__ == "__main__":
    cfg = TrainConfig.from_env()

    # == Carregamento formal: Treino, Validação e Teste (130 fixos) ====
    train_x, train_y, val_x, val_y, test_x, test_y, _ = (
        DatasetLoader.load_caracteres_completo(
            val_ratio=cfg.val_ratio,
            stratified=cfg.stratified,
            seed=cfg.seed if cfg.seed is not None else 42,
        )
    )
    train_x, train_y = cfg.augment.apply(
        train_x, train_y, seed=cfg.seed if cfg.seed is not None else 42
    )

    num_inputs = len(train_x[0])
    num_outputs = len(train_y[0])

    # == Construção do modelo ====
    mlp = build_mlp(
        num_inputs=num_inputs,
        num_outputs=num_outputs,
        hidden_neurons=cfg.hidden_neurons,
        learn_rate=cfg.learn_rate,
        momentum=cfg.momentum,
        seed=cfg.seed,
    )

    # == Preparação do orquestrador ====
    orch = Orchestrator(
        mlp=mlp,
        epochs=cfg.epochs,
        inputs=train_x,
        targets=train_y,
        val_inputs=val_x,
        val_targets=val_y,
        test_inputs=test_x,
        test_targets=test_y,
        target_mse=cfg.target_mse,
        patience=cfg.patience,
        seed=cfg.seed,
        noise_rate=cfg.augment.noise_rate,
        val_ratio=cfg.val_ratio,
    )

    # == Execução do treinamento com salvamento resiliente ====
    try:
        orch.run(print_epochs_interval=cfg.print_interval)
        print("")
        orch.print_results()
        print("")
    except KeyboardInterrupt:
        print("\n\nTreinamento interrompido manualmente (Ctrl+C). Salvando progresso...")
    finally:
        saved_path = MLPPersister.save_checkpoint(orch)
        if saved_path:
            with open("models/.latest_model.txt", "w", encoding="utf-8") as f:
                f.write(saved_path.strip())
