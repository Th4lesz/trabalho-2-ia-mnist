#!/usr/bin/env python3
"""
Trabalho 2 de Inteligência Artificial
Tema: Classificação e Verificação de Desempenho em MLP e Deep Learning (MNIST)

Implementa, treina e compara 4 arquiteturas no dataset MNIST:
1. LeNet (baseada no notebook de referência fornecido pelo professor)
2. MLP (Perceptron Multicamadas definido pela equipe)
3. MiniVGGNet (sem BatchNormalization, conforme especificação do enunciado)
4. MiniResNet (arquitetura clássica ResNet adaptada para MNIST, sem BatchNormalization)

Gera métricas comparativas (Accuracy, Precision, Recall, F1-Score),
matrizes de confusão individuais e comparativas, curvas de aprendizado e relatórios.
"""

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras import Input, Model, Sequential
from tensorflow.keras.layers import (
    Activation,
    Add,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling2D,
    MaxPooling2D,
)
from tensorflow.keras.utils import to_categorical

SEED = 42


def set_seeds(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_mnist_data():
    """Carrega e pré-processa o dataset MNIST conforme especificado no enunciado."""
    (x_train, y_train_raw), (x_test, y_test_raw) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Adiciona dimensão de canal (28, 28, 1) — imagens em escala de cinza
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    y_train = to_categorical(y_train_raw, num_classes=10)
    y_test = to_categorical(y_test_raw, num_classes=10)

    return (x_train, y_train, y_train_raw), (x_test, y_test, y_test_raw)


def build_lenet(input_shape=(28, 28, 1), num_classes=10) -> Model:
    """
    1. LeNet — Reprodução fiel da arquitetura fornecida no Colab de referência.
    """
    model = Sequential(name="LeNet")
    model.add(Input(shape=input_shape))
    model.add(Conv2D(20, (5, 5), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=2))
    model.add(Conv2D(50, (5, 5), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=2))
    model.add(Flatten())
    model.add(Dense(500))
    model.add(Activation("relu"))
    model.add(Dense(num_classes))
    model.add(Activation("softmax"))
    return model


def build_mlp(input_shape=(28, 28, 1), num_classes=10) -> Model:
    """
    2. MLP — Arquitetura Perceptron Multicamadas definida pela equipe.
    """
    model = Sequential(name="MLP")
    model.add(Input(shape=input_shape))
    model.add(Flatten())
    model.add(Dense(512))
    model.add(Activation("relu"))
    model.add(Dropout(0.25))
    model.add(Dense(256))
    model.add(Activation("relu"))
    model.add(Dropout(0.25))
    model.add(Dense(128))
    model.add(Activation("relu"))
    model.add(Dense(num_classes))
    model.add(Activation("softmax"))
    return model


def build_minivgg(input_shape=(28, 28, 1), num_classes=10) -> Model:
    """
    3. MiniVGGNet (Sem BatchNormalization) — Conforme tabela especificada no enunciado.
    Nota: O enunciado indica 28x28x3 para imagens coloridas; adaptamos a entrada
    para 28x28x1 por o MNIST ser composto por imagens em tons de cinza.
    """
    model = Sequential(name="MiniVGGNet")
    model.add(Input(shape=input_shape))

    # Bloco 1: CONV => RELU => CONV => RELU => POOL => DROPOUT
    model.add(Conv2D(32, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(Conv2D(32, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # Bloco 2: CONV => RELU => CONV => RELU => POOL => DROPOUT
    model.add(Conv2D(64, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(Conv2D(64, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # Classificador totalmente conectado: FLATTEN => DENSE => RELU => DROPOUT => DENSE => SOFTMAX
    model.add(Flatten())
    model.add(Dense(512))
    model.add(Activation("relu"))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes))
    model.add(Activation("softmax"))
    return model


def build_miniresnet(input_shape=(28, 28, 1), num_classes=10) -> Model:
    """
    4. MiniResNet (Adaptada da clássica ResNet — He et al., 2015 — sem BatchNormalization).
    Emprega conexões residuais (skip connections) e GlobalAveragePooling2D,
    reduzindo drasticamente o número de parâmetros frente a LeNet e MiniVGGNet.
    """
    inputs = Input(shape=input_shape, name="entrada")

    # Camada convolucional inicial (Stem — redução inicial fiel à ResNet original)
    x = Conv2D(32, (3, 3), padding="same", name="conv_inicial")(inputs)
    x = Activation("relu", name="relu_inicial")(x)
    x = MaxPooling2D(pool_size=(2, 2), name="stem_pool")(x)

    # Bloco Residual 1 (32 filtros em 14x14 — atalho identidade)
    shortcut_1 = x
    y = Conv2D(32, (3, 3), padding="same", name="res1_conv1")(x)
    y = Activation("relu", name="res1_relu1")(y)
    y = Conv2D(32, (3, 3), padding="same", name="res1_conv2")(y)
    x = Add(name="res1_add")([y, shortcut_1])
    x = Activation("relu", name="res1_relu_out")(x)
    x = MaxPooling2D(pool_size=(2, 2), name="res1_pool")(x)
    x = Dropout(0.25, name="res1_dropout")(x)

    # Bloco Residual 2 (64 filtros em 7x7 — atalho com projeção 1x1)
    shortcut_2 = Conv2D(64, (1, 1), padding="same", name="res2_proj")(x)
    y = Conv2D(64, (3, 3), padding="same", name="res2_conv1")(x)
    y = Activation("relu", name="res2_relu1")(y)
    y = Conv2D(64, (3, 3), padding="same", name="res2_conv2")(y)
    x = Add(name="res2_add")([y, shortcut_2])
    x = Activation("relu", name="res2_relu_out")(x)
    x = Dropout(0.25, name="res2_dropout")(x)

    # Pooling Global e Cabeça Classificadora
    x = GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = Dense(128, name="dense_128")(x)
    x = Activation("relu", name="relu_dense")(x)
    x = Dropout(0.3, name="dropout_dense")(x)
    x = Dense(num_classes, name="dense_saida")(x)
    outputs = Activation("softmax", name="softmax_saida")(x)

    return Model(inputs=inputs, outputs=outputs, name="MiniResNet")


def top_confusions(cm: np.ndarray, top_k: int = 5):
    """Retorna os pares (classe_real, classe_predita, quantidade) com mais erros."""
    errors = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                errors.append({"real": int(i), "predito": int(j), "qtd": int(cm[i, j])})
    errors.sort(key=lambda d: d["qtd"], reverse=True)
    return errors[:top_k]


def plot_single_confusion_matrix(cm: np.ndarray, model_name: str, acc: float, save_path: Path):
    plt.figure(figsize=(8.2, 6.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=0.4,
        linecolor="#e2e8f0",
        annot_kws={"size": 9.5},
    )
    plt.title(f"Matriz de Confusão — {model_name}\n(Acurácia no Teste: {acc * 100:.2f}%)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Classe Predita", fontsize=11, fontweight="bold")
    plt.ylabel("Classe Real", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def plot_all_confusion_matrices(results: dict, save_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(15, 13))
    axes = axes.flatten()
    for idx, (name, data) in enumerate(results.items()):
        cm = np.array(data["confusion_matrix"])
        acc = data["metrics"]["accuracy"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            square=True,
            linewidths=0.35,
            linecolor="#e2e8f0",
            annot_kws={"size": 8.5},
            ax=axes[idx],
        )
        axes[idx].set_title(
            f"{name} — Acurácia: {acc * 100:.2f}% | F1-Macro: {data['metrics']['f1_macro'] * 100:.2f}%",
            fontsize=11.5,
            fontweight="bold",
            pad=8,
        )
        axes[idx].set_xlabel("Classe Predita", fontsize=10)
        axes[idx].set_ylabel("Classe Real", fontsize=10)

    fig.suptitle("Comparativo das Matrizes de Confusão — MNIST (Conjunto de Teste: 10.000 imagens)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=220)
    plt.close()


def plot_metrics_comparison(results: dict, save_path: Path):
    model_names = list(results.keys())
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"]
    colors = ["#2563eb", "#0891b2", "#059669", "#7c3aed"]

    x = np.arange(len(model_names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    all_vals = []
    for i, (mkey, mlabel, color) in enumerate(zip(metric_keys, metric_labels, colors)):
        vals = [results[m]["metrics"][mkey] * 100 for m in model_names]
        all_vals.extend(vals)
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=mlabel, color=color, edgecolor="white", linewidth=0.6)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                rotation=0,
            )

    ymin = max(0.0, np.floor(min(all_vals) - 1.2))
    ax.set_ylim(ymin, 100.6)
    ax.set_ylabel("Desempenho (%)", fontsize=11, fontweight="bold")
    ax.set_title("Comparativo de Métricas dos 4 Classificadores no MNIST", fontsize=13, fontweight="bold", pad=28)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=True, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def plot_training_curves(results: dict, save_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    palette = {"LeNet": "#2563eb", "MLP": "#ea580c", "MiniVGGNet": "#059669", "MiniResNet": "#7c3aed"}

    num_epochs = 1
    for name, data in results.items():
        hist = data["history"]
        num_epochs = len(hist["val_accuracy"])
        epochs = list(range(1, num_epochs + 1))
        color = palette.get(name, None)
        ax1.plot(epochs, [v * 100 for v in hist["val_accuracy"]], marker="o", linewidth=2.2, label=f"{name} (Val)", color=color)
        ax1.plot(epochs, [v * 100 for v in hist["accuracy"]], linestyle="--", alpha=0.45, linewidth=1.4, color=color)

        ax2.plot(epochs, hist["val_loss"], marker="s", linewidth=2.2, label=f"{name} (Val)", color=color)
        ax2.plot(epochs, hist["loss"], linestyle="--", alpha=0.45, linewidth=1.4, color=color)

    epoch_ticks = list(range(1, num_epochs + 1))
    ax1.set_xticks(epoch_ticks)
    ax2.set_xticks(epoch_ticks)

    ax1.set_title("Evolução da Acurácia por Época (Linha cheia: Val | Tracejada: Treino)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Época", fontsize=10)
    ax1.set_ylabel("Acurácia (%)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=9)

    ax2.set_title("Evolução da Perda (Loss) por Época (Linha cheia: Val | Tracejada: Treino)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Época", fontsize=10)
    ax2.set_ylabel("Categorical Crossentropy Loss", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9)

    fig.suptitle("Curvas de Aprendizado — Comparativo entre Arquiteturas", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=220)
    plt.close()


def plot_efficiency_tradeoff(results: dict, save_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    palette = {"LeNet": "#2563eb", "MLP": "#ea580c", "MiniVGGNet": "#059669", "MiniResNet": "#7c3aed"}

    for name, data in results.items():
        acc = data["metrics"]["accuracy"] * 100
        params_k = data["total_params"] / 1000.0
        train_s = data["train_time_sec"]
        color = palette[name]

        ax1.scatter(params_k, acc, s=220, color=color, edgecolors="black", linewidth=0.9, zorder=4)
        ax1.annotate(
            f"{name}\n({params_k:.0f}k params)",
            (params_k, acc),
            textcoords="offset points",
            xytext=(0, -28 if name == "MiniVGGNet" else 12),
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

        ax2.scatter(train_s, acc, s=220, color=color, edgecolors="black", linewidth=0.9, zorder=4)
        ax2.annotate(
            f"{name}\n({train_s:.1f}s)",
            (train_s, acc),
            textcoords="offset points",
            xytext=(0, -28 if name == "MiniVGGNet" else 12),
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    ax1.margins(x=0.18, y=0.18)
    ax2.margins(x=0.18, y=0.18)
    ax1.set_title("Acurácia vs. Quantidade de Parâmetros", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Parâmetros Treináveis (milhares)", fontsize=10)
    ax1.set_ylabel("Acurácia no Teste (%)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.set_title("Acurácia vs. Tempo Total de Treinamento (CPU)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Tempo de Treinamento (segundos)", fontsize=10)
    ax2.set_ylabel("Acurácia no Teste (%)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Treina e compara LeNet, MLP, MiniVGGNet e MiniResNet no MNIST.")
    parser.add_argument("--epochs", type=int, default=3, help="Número de épocas de treinamento (padrão: 3, igual ao Colab de referência)")
    parser.add_argument("--batch-size", type=int, default=256, help="Tamanho do lote (padrão: 256)")
    parser.add_argument("--output-dir", type=str, default="results", help="Diretório de saída dos resultados")
    parser.add_argument(
        "--models",
        type=str,
        default="LeNet,MLP,MiniVGGNet,MiniResNet",
        help="Lista separada por vírgula dos modelos a treinar",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Mantém modelos já salvos em metricas_comparativas.json e pula os já concluídos",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "metricas_comparativas.json"

    print("============================================================")
    print("Trabalho 2 de IA — Comparativo de Classificadores no MNIST")
    print(f"Hiperparâmetros: epochs={args.epochs}, batch_size={args.batch_size}, optimizer=adam, seed={SEED}")
    print("============================================================")

    set_seeds(SEED)
    (x_train, y_train, _), (x_test, y_test, y_test_raw) = load_mnist_data()
    print(f"Treino: {x_train.shape} | Teste: {x_test.shape}")

    all_builders = [
        ("LeNet", build_lenet),
        ("MLP", build_mlp),
        ("MiniVGGNet", build_minivgg),
        ("MiniResNet", build_miniresnet),
    ]
    selected = {m.strip() for m in args.models.split(",") if m.strip()}

    results = {}
    if args.resume and json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
            results = prev.get("models", {})
        print(f"Checkpoint carregado com modelos já concluídos: {list(results.keys())}")

    def save_checkpoint():
        ordered = {name: results[name] for name, _ in all_builders if name in results}
        summary_payload = {
            "config": {
                "dataset": "MNIST",
                "train_samples": int(x_train.shape[0]),
                "test_samples": int(x_test.shape[0]),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "optimizer": "adam",
                "loss": "categorical_crossentropy",
                "seed": SEED,
            },
            "models": ordered,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, ensure_ascii=False)
        return ordered

    for name, builder in all_builders:
        if name not in selected:
            continue
        if args.resume and name in results:
            print(f"\n[SKIP] {name} já presente no checkpoint.")
            continue

        print(f"\n-------------------- Treinando: {name} --------------------")
        set_seeds(SEED)
        model = builder(input_shape=(28, 28, 1), num_classes=10)
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
        model.summary()

        t0 = time.perf_counter()
        history = model.fit(
            x_train,
            y_train,
            batch_size=args.batch_size,
            epochs=args.epochs,
            validation_data=(x_test, y_test),
            verbose=2,
        )
        train_time = time.perf_counter() - t0

        t_inf0 = time.perf_counter()
        y_prob = model.predict(x_test, batch_size=args.batch_size, verbose=0)
        infer_time = time.perf_counter() - t_inf0
        y_pred = np.argmax(y_prob, axis=1)

        acc = float(accuracy_score(y_test_raw, y_pred))
        prec_macro = float(precision_score(y_test_raw, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test_raw, y_pred, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_test_raw, y_pred, average="macro", zero_division=0))
        prec_weighted = float(precision_score(y_test_raw, y_pred, average="weighted", zero_division=0))
        rec_weighted = float(recall_score(y_test_raw, y_pred, average="weighted", zero_division=0))
        f1_weighted = float(f1_score(y_test_raw, y_pred, average="weighted", zero_division=0))
        cm = confusion_matrix(y_test_raw, y_pred)
        report_dict = classification_report(y_test_raw, y_pred, digits=4, output_dict=True)
        total_errors = int(np.sum(y_pred != y_test_raw))

        print(
            f"[{name}] Accuracy={acc:.4f} | Precision(macro)={prec_macro:.4f} | "
            f"Recall(macro)={rec_macro:.4f} | F1(macro)={f1_macro:.4f} | "
            f"Erros={total_errors}/10000 | Params={model.count_params():,} | "
            f"Treino={train_time:.2f}s | Inferência={infer_time:.2f}s"
        )

        slug = name.lower()
        plot_single_confusion_matrix(cm, name, acc, out_dir / f"matriz_confusao_{slug}.png")

        results[name] = {
            "total_params": int(model.count_params()),
            "train_time_sec": round(train_time, 2),
            "infer_time_sec": round(infer_time, 3),
            "total_errors": total_errors,
            "metrics": {
                "accuracy": round(acc, 6),
                "precision_macro": round(prec_macro, 6),
                "recall_macro": round(rec_macro, 6),
                "f1_macro": round(f1_macro, 6),
                "precision_weighted": round(prec_weighted, 6),
                "recall_weighted": round(rec_weighted, 6),
                "f1_weighted": round(f1_weighted, 6),
            },
            "top_confusions": top_confusions(cm, top_k=5),
            "confusion_matrix": cm.tolist(),
            "classification_report": report_dict,
            "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        }
        save_checkpoint()

    ordered_results = save_checkpoint()

    # Salva gráficos comparativos quando os 4 modelos estiverem concluídos
    if len(ordered_results) == 4:
        plot_all_confusion_matrices(ordered_results, out_dir / "matrizes_confusao_comparativo.png")
        plot_metrics_comparison(ordered_results, out_dir / "comparativo_metricas.png")
        plot_training_curves(ordered_results, out_dir / "curvas_treinamento.png")
        plot_efficiency_tradeoff(ordered_results, out_dir / "eficiencia_modelos.png")

    # Salva tabela CSV resumida
    csv_path = out_dir / "metricas_comparativas.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Classificador",
                "Parametros",
                "Tempo_Treino_s",
                "Tempo_Inferencia_s",
                "Erros_em_10000",
                "Accuracy",
                "Precision_Macro",
                "Recall_Macro",
                "F1_Macro",
                "Precision_Weighted",
                "Recall_Weighted",
                "F1_Weighted",
            ]
        )
        for name, d in ordered_results.items():
            m = d["metrics"]
            writer.writerow(
                [
                    name,
                    d["total_params"],
                    d["train_time_sec"],
                    d["infer_time_sec"],
                    d["total_errors"],
                    f"{m['accuracy']:.4f}",
                    f"{m['precision_macro']:.4f}",
                    f"{m['recall_macro']:.4f}",
                    f"{m['f1_macro']:.4f}",
                    f"{m['precision_weighted']:.4f}",
                    f"{m['recall_weighted']:.4f}",
                    f"{m['f1_weighted']:.4f}",
                ]
            )

    print(f"\nConcluído! Modelos no checkpoint: {list(ordered_results.keys())}. Saída: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
