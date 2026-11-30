# MLP from Scratch: OCR de Caracteres A–Z

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white)
![No DL frameworks](https://img.shields.io/badge/PyTorch%20%2F%20TF%20%2F%20sklearn-n%C3%A3o%20utilizados-lightgrey)
![Test accuracy](https://img.shields.io/badge/acur%C3%A1cia%20no%20teste-85%2C38%25-success)

Rede neural **Multilayer Perceptron** implementada **do zero**: feedforward, backpropagation, regra delta com momentum e early stopping escritos à mão em Python, sem PyTorch, TensorFlow ou scikit-learn. A rede classifica **26 letras tipográficas** a partir de imagens binárias de 120 pixels.

| | |
| :--- | :--- |
| **Acurácia no teste** | **85,38%** (111/130 caracteres de fontes nunca vistas) |
| **Acurácia na validação** | 87,09% |
| **Tempo de treino** | **21,5 s** · 27 épocas (melhor modelo na época 22) |
| **Momentum vs. GD puro** | convergência **4,4× mais rápida** (21,6 s vs. 95,0 s) |
| **Topologia** | `120 → 48 → 26` · 7.082 parâmetros treináveis |

> Toda a matemática (gradientes, atualização de pesos e critério de parada) está implementada explicitamente em [`src/core/models/`](src/core/models). NumPy aparece só na inicialização, na persistência e nas métricas. Os gráficos são gerados com matplotlib.

---

## Sumário

- [O problema](#o-problema)
- [Arquitetura e matemática](#arquitetura-e-matemática)
- [Resultados](#resultados)
- [Quickstart](#quickstart)
- [Validação da implementação](#validação-da-implementação)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Autores](#autores)

---

## O problema

Reconhecimento óptico de caracteres tipográficos (`data/CARACTERES COMPLETO/`):

- **1.326 amostras**: 51 alfabetos completos (A–Z), cada um em uma fonte diferente.
- **Entrada:** matriz de 10×12 pixels achatada em um vetor de **120 valores bipolares** $\{-1, +1\}$.
- **Saída:** **one-hot bipolar** de 26 posições ($+1$ na classe correta e $-1$ nas demais).

O particionamento é feito **por alfabeto**. Assim, o conjunto de teste contém só fontes que a rede nunca viu:

| Conjunto | Amostras | Alfabetos | Uso |
| :--- | ---: | ---: | :--- |
| Treino | 832 | 32 | Ajuste dos pesos |
| Validação | 364 | 14 | Early stopping e seleção de modelo |
| Teste (fixo) | 130 | 5 | Avaliação final (últimos 5 alfabetos) |

---

## Arquitetura e matemática

```mermaid
flowchart LR
    X["Entrada<br/>120 pixels bipolares"] -->|"V (121×48)<br/>pesos + bias"| Z["Camada oculta<br/>48 neurônios<br/>sigmoide bipolar"]
    Z -->|"W (49×26)<br/>pesos + bias"| Y["Saída<br/>26 neurônios<br/>sigmoide bipolar"]
    Y --> D{"argmax<br/>Winner-Takes-All"}
    D --> L["Letra prevista<br/>A … Z"]
```

**Ativação: sigmoide bipolar**, com derivada expressa em termos da própria saída:

$$f(x) = \frac{2}{1 + e^{-x}} - 1 \qquad f'(x) = \tfrac{1}{2}\,\big(1 + f(x)\big)\big(1 - f(x)\big)$$

**Feedforward**

$$z_j = f\Big(v_{0j} + \sum_i x_i\, v_{ij}\Big) \qquad y_k = f\Big(w_{0k} + \sum_j z_j\, w_{jk}\Big)$$

**Backpropagation**: termos de erro da saída e da camada oculta:

$$\delta_k = (t_k - y_k)\, f'(y_{in,k}) \qquad \delta_j = f'(z_{in,j}) \sum_k \delta_k\, w_{jk}$$

**Regra delta com momentum** (treino online, amostra a amostra):

$$\Delta w_{jk}(t) = \eta\, \delta_k\, z_j + \mu\, \Delta w_{jk}(t-1) \qquad w_{jk} \leftarrow w_{jk} + \Delta w_{jk}(t)$$

**Early stopping com rollback de pesos.** A cada época, o MSE de validação é comparado com o melhor já visto. Quando melhora, os pesos são salvos (`best_weights`). Após `patience` épocas sem melhora, o treino para e a rede **volta para os pesos do melhor ponto**, e não fica com os da última época.

| Hiperparâmetro | Valor do campeão |
| :--- | :--- |
| Neurônios ocultos ($p$) | 48 |
| Taxa de aprendizado ($\eta$) | 0,005 |
| Momentum ($\mu$) | 0,85 |
| Patience | 5 épocas |
| Inicialização | uniforme em $[-0{,}2,\ 0{,}2]$ · `SEED=42` (determinístico) |

---

## Resultados

### Comparativo de cenários

Partindo do campeão, cada cenário altera **uma única variável**:

| # | Cenário | O que muda | Acurácia no teste | Δ vs. campeão |
| :-: | :--- | :--- | :-: | :-: |
| 1 | **Campeão** | momentum 0,85 + early stopping | **85,38%** | — |
| 2 | GD puro | `MOMENTUM=0.0` | 83,85% | −1,53 pp · 119 épocas (**4,4× mais lento**) |
| 3 | Sem early stopping | 80 épocas fixas, sem validação | 80,00% | −5,38 pp · 99,16% no treino (overfitting) |
| 4 | Sem estratificação | split aleatório em vez de por alfabeto | 80,77% | −4,61 pp |
| 5 | Ruído bipolar 15% | 15% dos pixels de treino invertidos | 76,92% | −8,46 pp |

**Leitura:** o momentum acelera a convergência sem perder generalização. O early stopping com rollback é o que separa 85% de 80%, porque, sem ele, a rede memoriza o treino. E o split por alfabeto importa: com amostragem aleatória, letras da mesma fonte aparecem em treino e validação ao mesmo tempo, e a parada fica mal calibrada.

### Busca de hiperparâmetros

O campeão saiu de um funil de grid search em 4 etapas (topologia → patience → LR × momentum → zoom fino). O platô em torno de `LR=0.005, μ=0.85` é estável: no zoom fino, três configurações vizinhas empatam em 85,38%.

<table>
  <tr>
    <td width="50%"><img src="assets/heatmap_lr_momentum.png" alt="Heatmap de acurácia: learning rate × momentum"/></td>
    <td width="50%"><img src="assets/heatmap_zoom_fino.png" alt="Zoom fino no platô do campeão"/></td>
  </tr>
  <tr>
    <td align="center"><sub>Interação learning rate × momentum</sub></td>
    <td align="center"><sub>Zoom fino no platô do campeão</sub></td>
  </tr>
</table>

<p align="center">
  <img src="assets/custo_computacional_h16_h48_h64.png" alt="Custo computacional por topologia" width="80%"/><br/>
  <sub>Grid exploratório de topologia: H = 16 não passa de ~71% no teste, enquanto H = 48 e H = 64 chegam à mesma faixa (~84%).<br/>A etapa seguinte do funil seguiu com H = 48, que tem 25% menos parâmetros (7.082 vs. 9.434).</sub>
</p>

### Curvas de aprendizado

<table>
  <tr>
    <td width="50%"><img src="assets/curva_campeao_early_stopping.png" alt="Curva do campeão com early stopping"/></td>
    <td width="50%"><img src="assets/curva_sem_early_stopping.png" alt="Curva sem early stopping, 80 épocas"/></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Com</b> early stopping: para na época 27 e volta para os pesos da época 22</sub></td>
    <td align="center"><sub><b>Sem</b> early stopping: 80 épocas, o treino chega a 99% e o teste cai para 80%</sub></td>
  </tr>
</table>

<p align="center">
  <img src="assets/curva_gd_puro.png" alt="Curva do gradiente descendente puro" width="60%"/><br/>
  <sub>GD puro (μ = 0): precisa de 119 épocas para chegar a um resultado inferior</sub>
</p>

### Matriz de confusão (teste, 130 amostras)

<p align="center">
  <img src="assets/matriz_confusao_campeao.png" alt="Matriz de confusão 26×26 do campeão" width="70%"/>
</p>

Os erros se concentram em pares visualmente próximos em fontes estilizadas (`A→R`, `B→R`, `H→M`, `I→J`, `X→K`). Letras como `S`, `T`, `V`, `Y` e `Z` acertam 100%.

---

## Quickstart

```bash
git clone https://github.com/gui27souza/AI-MLP-neural-network-ep1.git
cd AI-MLP-neural-network-ep1

python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### Reproduzir o campeão (cerca de 25 s)

```bash
make full_pipeline NUM_EPOCHS=120 HIDDEN_NEURONS=48 LEARN_RATE=0.005 \
                   MOMENTUM=0.85 PATIENCE=5 VAL_RATIO=0.30 STRATIFIED=true SEED=42
```

O comando treina, restaura os melhores pesos e avalia nos 130 exemplos de teste. Em seguida grava em `results/<modelo>/` o relatório textual, as curvas de aprendizado, a matriz de confusão, os pesos iniciais e finais (CSV), o histórico por época e as predições.

Para reproduzir os outros cenários, altere uma variável por vez: `MOMENTUM=0.0 PATIENCE=10` (GD puro), `VAL_RATIO=0.0 NUM_EPOCHS=80` (sem early stopping), `STRATIFIED=false` ou `NOISE_RATE=0.15`.

### Comandos disponíveis

| Comando | O que faz |
| :--- | :--- |
| `make help` | Lista todos os comandos |
| `make full_pipeline …` | Treino e avaliação completa (relatório, gráficos e CSVs) |
| `make main …` | Só o treino (salva o checkpoint `.json` em `models/`) |
| `make evaluate MODEL=<path.json>` | Avalia um checkpoint salvo |
| `make full_grid_pipeline …` | Grid search e análise gráfica (heatmaps e sensibilidade) |
| `make lab_mesa_test` | Teste de mesa numérico, passo a passo |
| `make lab_logic_gates` | Convergência em AND, OR e XOR |

Exemplo de grid search:

```bash
make full_grid_pipeline MAX_EPOCHS=120 VAL_RATIOS=0.2,0.3 HIDDEN_NEURONS=16,48,64 \
                        LEARN_RATE=0.005,0.015,0.025 MOMENTUM=0.0,0.55,0.85 PATIENCE=5
```

<details>
<summary><b>Variáveis de configuração</b></summary>

| Variável | Descrição |
| :--- | :--- |
| `NUM_EPOCHS` | Máximo de épocas |
| `LEARN_RATE` | Taxa de aprendizado ($\eta$) |
| `HIDDEN_NEURONS` | Neurônios na camada oculta ($p$) |
| `MOMENTUM` | Fator de momentum ($\mu$). `0.0` = GD puro |
| `PATIENCE` | Épocas sem queda do MSE de validação até parar |
| `TARGET_MSE` | MSE de treino alvo para parada |
| `VAL_RATIO` | Fração das 1.196 amostras de desenvolvimento usada na validação. `0.0` desativa o early stopping |
| `STRATIFIED` | `true` corta em alfabetos inteiros; `false` sorteia sem estratificação |
| `NOISE_RATE` | Fração de pixels invertidos no data augmentation (`0.0` = limpo) |
| `AUGMENT_COPIES` | Cópias ruidosas por amostra de treino |
| `SEED` | Semente para pesos e embaralhamento (padrão `42`) |
| `PRINT_INTERVAL` | Intervalo de épocas no log do terminal |

No grid search, as listas são separadas por vírgula (`HIDDEN_NEURONS=16,48,64`) e há também `VAL_RATIOS`, `NOISE_RATES`, `MAX_EPOCHS` e `MIN_ACC_THRESHOLD`.

</details>

---

## Validação da implementação

Antes de qualquer experimento, a implementação é validada em dois níveis:

- **Teste de mesa (`make lab_mesa_test`).** Reproduz um exemplo numérico de referência (rede 2-3-2, sigmoide binária, $\eta = 0{,}5$) e compara $z$, $y$, $\delta_k$, $\delta_j$ e as matrizes $W$ e $V$ atualizadas, com 4 casas decimais. Todos os valores batem.
- **Portas lógicas (`make lab_logic_gates`).** AND e OR, que são linearmente separáveis, são resolvidos por uma única camada. **XOR** exige a camada oculta (rede 2-2-1) e chega a 100% de acerto em 1.000 épocas com a semente padrão (`SEED=42`). Algumas outras sementes prendem a rede num mínimo local, que é o comportamento clássico do XOR com só 2 neurônios ocultos.

O pipeline inteiro é **determinístico** (`SEED=42` para inicialização e embaralhamento), então os mesmos hiperparâmetros produzem exatamente os mesmos pesos e métricas.

---

## Estrutura do repositório

```
src/
├── core/
│   ├── models/          # Layer e MLP: feedforward, backprop, regra delta + momentum, argmax
│   ├── funcs/           # Sigmoides binária e bipolar (e derivadas)
│   ├── builder.py       # build_mlp(): monta a rede 120 → H → 26
│   └── initial_weights.py # Pesos iniciais determinísticos por arquitetura
├── training/            # Orchestrator (épocas, early stopping, rollback) e config via env vars
├── data/                # DatasetLoader (split estratificado ou aleatório) e ruído bipolar
├── experiments/         # Grid search e relatório consolidado
├── persistence/         # Checkpoints .json e exportação de pesos .csv
└── main.py
lab/
├── evaluation/          # Métricas, matriz de confusão, curvas e relatórios
├── analysis/            # Heatmaps e sensibilidade do grid search
├── logic_gates/         # AND / OR / XOR
└── mesa_test/           # Teste de mesa numérico
data/CARACTERES COMPLETO # X.txt (pixels), Y_letra.txt (rótulos), X_png.zip (imagens)
assets/                  # Gráficos usados neste README
```

---

## Autores

- **Guilherme Oliveira de Souza**
- **Paulo Rogerio Andrade de Oliveira**
- **Victor Hugo Antunes Valadares**

Desenvolvido originalmente como projeto da disciplina de Inteligência Artificial da EACH-USP (2026), com base no algoritmo de backpropagation descrito em *Fundamentals of Neural Networks* (Laurene Fausett). O estado exato da entrega acadêmica está preservado na tag [`v1.0-entrega-usp`](https://github.com/gui27souza/AI-MLP-neural-network-ep1/tree/v1.0-entrega-usp).
