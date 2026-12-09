# Trabalho 2 de Inteligência Artificial — Classificação e Verificação de Desempenho em MLP e Deep Learning

- **Equipe:**
  - Gustavo de Souza Borsatto — `2024101137`
  - Joan Cuauhtemoc Farias Alor — `2024101563`
  - Thales Queiroz Messias — `2024101013`
  - Vitor Silva Lourenço — `2024101354`
- **Link do GitHub (0,5 pt):** https://github.com/Th4lesz/trabalho-2-ia-mnist
- **Configuração Experimental:** MNIST (60.000 treino / 10.000 teste), `optimizer='adam'`, `loss='categorical_crossentropy'`, `batch_size=256`, `epochs=3`, `seed=42`

---

## 1. Sumário das Arquiteturas

### 1.1. LeNet (Referência — 1,256,080 parâmetros)
| Tipo de Camada | Descrição | Observação |
| --- | --- | --- |
| Entrada | 28 x 28 x 1 | Imagens MNIST em escala de cinza |
| CONV | 20 (5 x 5) | 20 filtros 5x5 com padding='same' |
| Activation | ReLU | Ativação não linear |
| MaxPool | (2 x 2), strides=2 | Redução espacial (28x28 -> 14x14) |
| CONV | 50 (5 x 5) | 50 filtros 5x5 com padding='same' |
| Activation | ReLU | Ativação não linear |
| MaxPool | (2 x 2), strides=2 | Redução espacial (14x14 -> 7x7) |
| Flatten | 2.450 | Achatamento dos mapas de características |
| Dense | 500 | Camada totalmente conectada com 500 neurônios |
| Activation | ReLU | Ativação não linear |
| Dense | 10 | Camada de saída (10 dígitos) |
| Activation | SoftMax | Distribuição de probabilidades das classes |

### 1.2. MLP (Definida pela Equipe — 567,434 parâmetros)
| Tipo de Camada | Descrição | Observação |
| --- | --- | --- |
| Entrada | 28 x 28 x 1 | Imagens MNIST em escala de cinza |
| Flatten | 784 | Vetorização direta dos 28x28 pixels |
| Dense | 512 | MLP totalmente ligada com 512 nós |
| Activation | ReLU | Função de ativação não linear |
| Dropout | 0.25 | Reduz 25% das conexões atuais (regularização) |
| Dense | 256 | MLP totalmente ligada com 256 nós |
| Activation | ReLU | Função de ativação não linear |
| Dropout | 0.25 | Reduz 25% das conexões atuais |
| Dense | 128 | MLP totalmente ligada com 128 nós |
| Activation | ReLU | Função de ativação não linear |
| Dense | 10 | MLP totalmente ligada com 10 nós (dígitos 0–9) |
| Activation | SoftMax | Distribuição de probabilidades das classes |

### 1.3. MiniVGGNet sem BatchNormalization (Enunciado — 1,676,266 parâmetros)
| Tipo de Camada | Descrição | Observação |
| --- | --- | --- |
| Entrada | 28 x 28 x 1* | Adaptado de 28x28x3 para 1 canal (MNIST grayscale) |
| CONV | 32 (3 x 3) | 32 filtros 3x3 com padding='same' |
| Activation | ReLU | Ativação não linear |
| CONV | 32 (3 x 3) | 32 filtros 3x3 com padding='same' |
| Activation | ReLU | Ativação não linear |
| MaxPool | (2 x 2) | Redução espacial (28x28 -> 14x14) |
| Dropout | 0.25 | Reduz 25% das conexões atuais |
| CONV | 64 (3 x 3) | 64 filtros 3x3 com padding='same' |
| Activation | ReLU | Ativação não linear |
| CONV | 64 (3 x 3) | 64 filtros 3x3 com padding='same' |
| Activation | ReLU | Ativação não linear |
| MaxPool | (2 x 2) | Redução espacial (14x14 -> 7x7) |
| Dropout | 0.25 | Reduz 25% das conexões atuais |
| Flatten | 3.136 | Achatamento dos mapas 7x7x64 |
| Dense | 512 | MLP totalmente ligada com 512 nós |
| Activation | ReLU | Ativação não linear |
| Dropout | 0.5 | Reduz 50% das conexões atuais |
| Dense | 10 | MLP totalmente ligada com 10 nós |
| Activation | SoftMax | Distribuição de probabilidades das classes |

### 1.4. MiniResNet — Arquitetura Clássica Escolhida (ResNet Adaptada — 85,962 parâmetros)
| Tipo de Camada | Descrição | Observação |
| --- | --- | --- |
| Entrada | 28 x 28 x 1 | Imagens MNIST em escala de cinza |
| CONV (Inicial / Stem) | 32 (3 x 3) | Extração inicial de características (padding='same') |
| Activation | ReLU | Ativação não linear |
| MaxPool (Stem) | (2 x 2) | Redução espacial inicial fiel à ResNet (28x28 -> 14x14) |
| Bloco Residual 1 — CONV | 32 (3 x 3) -> ReLU -> 32 (3 x 3) | Ramo principal com duas convoluções 3x3 em 14x14 |
| Add (Skip Connection) | Ramo principal + Entrada | Conexão residual identidade (facilita fluxo de gradientes) |
| Activation | ReLU | Ativação após soma residual |
| MaxPool | (2 x 2) | Redução espacial (14x14 -> 7x7) |
| Dropout | 0.25 | Reduz 25% das conexões atuais |
| Bloco Residual 2 — CONV | 64 (3 x 3) -> ReLU -> 64 (3 x 3) | Ramo principal com 64 filtros 3x3 em 7x7 |
| CONV (Projeção 1x1) | 64 (1 x 1) | Alinha a profundidade do atalho de 32 para 64 canais |
| Add (Skip Connection) | Ramo principal + Projeção 1x1 | Conexão residual do segundo bloco |
| Activation | ReLU | Ativação após soma residual |
| Dropout | 0.25 | Reduz 25% das conexões atuais |
| GlobalAveragePooling2D | 64 características | Média espacial de cada mapa (substitui Flatten + Dense grande) |
| Dense | 128 | Camada totalmente ligada intermediária |
| Activation | ReLU | Ativação não linear |
| Dropout | 0.30 | Reduz 30% das conexões atuais |
| Dense | 10 | Camada de saída (10 dígitos) |
| Activation | SoftMax | Distribuição de probabilidades das classes |

---

## 2. Tabela Comparativa de Métricas

| Classificador | Parâmetros | Tempo Treino (CPU) | Erros / 10.000 | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LeNet | 1,256,080 | 195.33s | 108 | 98.92% | 98.93% | 98.90% | 98.91% |
| MLP | 567,434 | 14.86s | 232 | 97.68% | 97.69% | 97.66% | 97.67% |
| MiniVGGNet | 1,676,266 | 401.24s | 79 | 99.21% | 99.21% | 99.20% | 99.21% |
| MiniResNet | 85,962 | 214.12s | 301 | 96.99% | 96.98% | 96.97% | 96.97% |

![Comparativo de Métricas](../results/comparativo_metricas.png)
![Curvas de Treinamento](../results/curvas_treinamento.png)
![Eficiência dos Modelos](../results/eficiencia_modelos.png)

---

## 3. Matrizes de Confusão (0,5 pt)

![Painel Comparativo de Matrizes de Confusão](../results/matrizes_confusao_comparativo.png)

### Matrizes Individuais
- **LeNet:** ![Matriz LeNet](../results/matriz_confusao_lenet.png)
- **MLP:** ![Matriz MLP](../results/matriz_confusao_mlp.png)
- **MiniVGGNet:** ![Matriz MiniVGGNet](../results/matriz_confusao_minivggnet.png)
- **MiniResNet:** ![Matriz MiniResNet](../results/matriz_confusao_miniresnet.png)

---

## 4. Conclusão — Vantagens e Desvantagens de Cada Classificador (1,0 pt)

### Visão Geral dos Resultados

Todos os quatro classificadores foram treinados sob condições rigorosamente idênticas no conjunto MNIST (60.000 imagens de treino e 10.000 de teste, batch_size=256, 3 épocas — mesma configuração do Colab de referência do professor — otimizador Adam e seed=42). O ranking final por Accuracy e F1-Score Macro foi: 1º MiniVGGNet (99.21% / F1 99.21%, 79 erros), 2º LeNet (98.92% / F1 98.91%, 108 erros), 3º MLP (97.68% / F1 97.67%, 232 erros) e 4º MiniResNet (96.99% / F1 96.97%, 301 erros). Como o MNIST é quase balanceado entre os 10 dígitos, Accuracy, Precision Macro, Recall Macro e F1-Score Macro mantêm-se muito próximos em todos os modelos, indicando ausência de viés severo contra classes específicas. As matrizes de confusão mostram que os erros remanescentes concentram-se majoritariamente em pares de dígitos visualmente ambíguos na escrita manuscrita (como 4↔9, 3↔5, 7↔2 e 8↔2).

### 1. LeNet (Referência) — Vantagens e Desvantagens

• Métricas: Accuracy = 98.92%, Precision Macro = 98.93%, Recall Macro = 98.90%, F1-Score Macro = 98.91% (108 erros; 1,256,080 parâmetros; treino em 195.33s).
• Vantagens em relação aos demais: Entrega excelente relação entre desempenho e tempo de treinamento em CPU (195.33s — cerca de 2.1x mais rápida que a MiniVGGNet e mais rápida que a MiniResNet). Supera claramente a MLP (+1.24 p.p. em acurácia, reduzindo os erros de 232 para 108) e a MiniResNet em 3 épocas (+1.93 p.p.), pois seus filtros convolucionais 5×5 capturam rapidamente traços espaciais locais dos dígitos.
• Desvantagens em relação aos demais: Por não possuir camadas de Dropout, apresenta menor regularização que MiniVGGNet e MiniResNet (tendência maior a overfitting se treinada por muitas épocas). Além disso, a transição Flatten(2450) -> Dense(500) concentra 97,6% de seus 1,256,080 parâmetros, tornando-a 14.6x maior em memória do que a MiniResNet e 2.2x maior que a MLP. Também comete mais erros residuais (108 vs. 79 da MiniVGGNet; principais confusões: 5→3 (7x), 7→2 (7x), 9→4 (7x)).

### 2. MLP (Perceptron Multicamadas) — Vantagens e Desvantagens

• Métricas: Accuracy = 97.68%, Precision Macro = 97.69%, Recall Macro = 97.66%, F1-Score Macro = 97.67% (232 erros; 567,434 parâmetros; treino em 14.86s).
• Vantagens em relação aos demais: É disparadamente o classificador mais rápido de treinar (14.86s — 13x mais rápido que a LeNet e 27x mais rápido que a MiniVGGNet) e de inferir (0.375s), exigindo custo computacional mínimo em CPU. Possui menos da metade dos parâmetros da LeNet e um terço dos da MiniVGGNet, e sua convergência imediata em apenas 3 épocas permitiu inclusive superar a MiniResNet sem BatchNormalization em +0.69 p.p. no cenário de treino curto.
• Desvantagens em relação aos demais: Fica significativamente abaixo das CNNs bem convergidas — LeNet (98.92%) e MiniVGGNet (99.21%) — acumulando mais que o dobro de erros (232 vs. 108 da LeNet e 79 da MiniVGGNet). Ao vetorizar os pixels logo na entrada (Flatten), a MLP perde a informação espacial 2D e a invariância a pequenas translações/deformações dos dígitos, refletindo-se em confusões mais frequentes na matriz (7→2 (13x), 5→3 (11x), 7→9 (11x)).

### 3. MiniVGGNet (Sem BatchNormalization) — Vantagens e Desvantagens

• Métricas: Accuracy = 99.21%, Precision Macro = 99.21%, Recall Macro = 99.20%, F1-Score Macro = 99.21% (79 erros; 1,676,266 parâmetros; treino em 401.24s).
• Vantagens em relação aos demais: O empilhamento de pares de convoluções 3×3 (32 e 64 filtros) amplia o campo receptivo com maior profundidade não linear, enquanto o Dropout (0.25 nos blocos convolucionais e 0.50 na camada densa) evita overfitting e favorece generalização superior. Isso se traduz nos melhores índices (ou no topo do ranking) em Accuracy, Precision, Recall e F1-Score, com expressiva redução de erros fora da diagonal principal (79 erros; principais confusões: 7→2 (6x), 3→5 (5x), 5→3 (5x)).
• Desvantagens em relação aos demais: É a arquitetura mais custosa tanto em memória (1,676,266 parâmetros — 19.5x mais pesada que a MiniResNet, com 1,6 milhão de pesos concentrados na camada Flatten(3136) -> Dense(512)) quanto em tempo de treinamento em CPU (401.24s — a mais lenta entre os quatro modelos). Em cenários sem GPU ou com restrição de memória, seu custo operacional é elevado.

### 4. MiniResNet (Arquitetura Clássica Escolhida — ResNet Adaptada sem BatchNormalization) — Vantagens e Desvantagens

• Métricas: Accuracy = 96.99%, Precision Macro = 96.98%, Recall Macro = 96.97%, F1-Score Macro = 96.97% (301 erros; 85,962 parâmetros; treino em 214.12s).
• Vantagens em relação aos demais: Apresenta eficiência paramétrica incomparável — utiliza apenas 85,962 parâmetros (~336 KB), representando apenas 5.1% do tamanho da MiniVGGNet, 6.8% da LeNet e 15.1% da MLP, graças à substituição de Flatten+Dense grande por GlobalAveragePooling2D. As conexões residuais (skip connections) mantêm o gradiente estável e evitam overfitting (val_accuracy supera train_accuracy em todas as épocas), além de treinar quase 1.9x mais rápido que a MiniVGGNet.
• Desvantagens em relação aos demais: No regime curto de apenas 3 épocas e sem camadas BatchNormalization (omitidas conforme restrição didática do enunciado), a combinação de blocos residuais, GlobalAveragePooling2D e três camadas de Dropout converge de forma mais lenta (evoluindo rapidamente de 92.40% na 1ª época para 96.99% na 3ª época, ainda em clara trajetória ascendente). Como consequência, registrou 301 erros em 3 épocas (principais confusões: 7→9 (26x), 4→9 (21x), 7→2 (16x)), demonstrando na prática por que arquiteturas ResNet modernas dependem fortemente de BatchNormalization e maior número de épocas para atingir seu potencial máximo. Também exige implementação estrutural mais elaborada (API Funcional com ramificações e projeção 1×1).

### Síntese Recomendada por Cenário de Uso

• Máxima acurácia, precisão, recall e F1-Score: MiniVGGNet (99.21%, apenas 79 erros em 10.000 dígitos).
• Melhor equilíbrio entre desempenho preditivo e custo computacional em CPU: LeNet (98.92% em 195.33s).
• Modelo mais compacto (menor pegada de memória / dispositivos embarcados): MiniResNet (apenas 85,962 parâmetros — ~20× menor que a MiniVGGNet — com alto potencial de ganho ao adicionar mais épocas ou BatchNormalization).
• Baseline ultrarrápido de prototipação: MLP (14.86s de treino e 97.68% de acurácia), porém limitado pela perda da estrutura espacial 2D frente às CNNs.
