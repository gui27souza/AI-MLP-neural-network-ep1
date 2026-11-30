from src.core.funcs import sigmoide_bipolar, deriv_sigmoide_bipolar
from src.core.initial_weights import get_initial_weights
from src.core.models import Layer, MLP


def build_mlp(
    num_inputs: int,
    num_outputs: int,
    hidden_neurons: int,
    learn_rate: float,
    momentum: float = 0.0,
    seed: int | None = 42,
) -> MLP:
    """
    Monta a MLP de uma camada oculta usada no OCR (sigmoide bipolar nas duas camadas).

    Com `seed` definida, os pesos iniciais vêm de `get_initial_weights` (determinísticos
    por arquitetura). Com `seed=None`, cada camada sorteia seus próprios pesos.
    """
    hidden_layer = Layer(
        num_inputs=num_inputs,
        num_neurons=hidden_neurons,
        activation_func=sigmoide_bipolar,
        derivative_activation=deriv_sigmoide_bipolar,
    )

    init_weights = (
        get_initial_weights(
            hidden_neurons=hidden_neurons,
            num_inputs=num_inputs,
            num_outputs=num_outputs,
            seed=seed,
        )
        if seed is not None
        else None
    )

    return MLP(
        num_inputs=num_inputs,
        num_outputs=num_outputs,
        learn_rate=learn_rate,
        hidden_layers=[hidden_layer],
        output_activation=sigmoide_bipolar,
        output_deriv_activation=deriv_sigmoide_bipolar,
        momentum=momentum,
        initial_weights=init_weights,
    )
