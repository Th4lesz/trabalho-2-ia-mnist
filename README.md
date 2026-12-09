# Trabalho 2 de IA — Classificação e Verificação de Desempenho em MLP e Deep Learning (MNIST)

Repositório com os códigos, notebook Google Colab, resultados experimentais, matrizes de confusão e relatório final comparando **4 arquiteturas de redes neurais** no dataset **MNIST**:

1. **LeNet** — Implementação de referência fornecida no enunciado
2. **MLP** — Arquitetura Perceptron Multicamadas definida pela equipe
3. **MiniVGGNet** — Arquitetura VGG simplificada (sem `BatchNormalization`, conforme enunciado)
4. **MiniResNet** — Adaptação da clássica **ResNet** (He et al., 2015) com conexões residuais (*skip connections*) e `GlobalAveragePooling2D` (sem `BatchNormalization`)

---

## Resultados Comparativos (`epochs=3`, `batch_size=256`, `optimizer='adam'`, `seed=42`)

| Classificador | Parâmetros | Tempo Treino (CPU) | Erros / 10.000 | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LeNet | 1,256,080 | 195.33s | 108 | 98.92% | 98.93% | 98.90% | 98.91% |
| MLP | 567,434 | 14.86s | 232 | 97.68% | 97.69% | 97.66% | 97.67% |
| MiniVGGNet | 1,676,266 | 401.24s | 79 | 99.21% | 99.21% | 99.20% | 99.21% |
| MiniResNet | 85,962 | 214.12s | 301 | 96.99% | 96.98% | 96.97% | 96.97% |

### Painel das Matrizes de Confusão
![Matrizes de Confusão](results/matrizes_confusao_comparativo.png)

### Comparativo das Métricas
![Comparativo de Métricas](results/comparativo_metricas.png)

### Curvas de Aprendizado
![Curvas de Treinamento](results/curvas_treinamento.png)

---

## Estrutura do Repositório

```text
trabalho-2-ia-mnist/
├── README.md                                       # Documentação principal do projeto
├── requirements.txt                                # Dependências Python
├── src/
│   └── treinar_e_comparar.py                       # Script reproduzível que treina e avalia os 4 modelos
├── notebooks/
│   └── Trabalho_2_IA_MNIST_Classificadores.ipynb   # Notebook pronto para execução no Google Colab / Jupyter
├── results/
│   ├── metricas_comparativas.json                  # Métricas completas em JSON
│   ├── metricas_comparativas.csv                   # Tabela resumida em CSV
│   ├── matriz_confusao_lenet.png                   # Matriz de confusão — LeNet
│   ├── matriz_confusao_mlp.png                     # Matriz de confusão — MLP
│   ├── matriz_confusao_minivggnet.png              # Matriz de confusão — MiniVGGNet
│   ├── matriz_confusao_miniresnet.png              # Matriz de confusão — MiniResNet
│   ├── matrizes_confusao_comparativo.png           # Painel 2x2 com todas as matrizes
│   ├── comparativo_metricas.png                    # Gráfico comparativo de métricas
│   ├── curvas_treinamento.png                      # Curvas de acurácia e loss por época
│   └── eficiencia_modelos.png                      # Acurácia vs. parâmetros e tempo de treino
└── docs/
    ├── Trabalho_2_IA_Relatorio_Entrega.docx        # Documento final pronto para entrega no NEAD
    └── Trabalho_2_IA_Relatorio_Entrega.md          # Versão Markdown do relatório
```

---

## Como Reproduzir Localmente

```bash
# 1. Criar ambiente virtual (opcional)
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate  # Windows

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Executar treinamento, avaliação e geração dos gráficos
python3 src/treinar_e_comparar.py --epochs 3 --batch-size 256 --output-dir results
```

Você também pode abrir diretamente o arquivo `notebooks/Trabalho_2_IA_MNIST_Classificadores.ipynb` no **Google Colab** e executar todas as células (*Runtime → Run all*).

---

## Equipe

- **Gustavo de Souza Borsatto** — `2024101137`
- **Joan Cuauhtemoc Farias Alor** — `2024101563`
- **Thales Queiroz Messias** — `2024101013`
- **Vitor Silva Lourenço** — `2024101354`
