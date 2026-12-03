"""Combined residual adapter training pipeline converted from the notebook.

Run this file or call ``train_combined_adapter()`` to train, save the model,
evaluate validation/test splits, and display the loss/PCA plots.
"""

import time
import ast
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

# Keep this import if functions.py is in the project root.
# If running from another working directory, install the project as a package
# or adjust PYTHONPATH rather than relying on this absolute path.
sys.path.insert(0, "/home/kpanag/vscode/cta_full_pipeline")
from functions import get_config


class ResidualAdapter(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.net1 = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

        self.net2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
 
        # Keep the identity initialization
        nn.init.zeros_(self.net1[-1].weight)
        nn.init.zeros_(self.net1[-1].bias)

        nn.init.zeros_(self.net2[-1].weight)
        nn.init.zeros_(self.net2[-1].bias)

    def forward(self, x):
        x = x + self.net1(x)
        x = x + self.net2(x)
        return x

def train_combined_adapter():
    start_time = time.time()

    """Run the full two-stage adapter training and evaluation pipeline."""
    config = get_config()
    ROUND = config["ROUND"]
    BASE_PATH = Path(config["BASE_PATH"])
    EMBEDDING_MODEL = config["EMBEDDING_MODEL"]
    AVG = config["AVG"]

    GT_DIR = BASE_PATH / f"CTA-SCH-R{ROUND}/gt"
    EMBEDDINGS_DIR = GT_DIR / "supplementary_files"
    PROTOTYPES_DIR = BASE_PATH / f"CTA-SCH-R{ROUND}/supplementary_files"
    PROTOTYPES_JSON = PROTOTYPES_DIR / f"prototype_embeddings{EMBEDDING_MODEL}_AVG-{AVG}.json"
    ADAPTER_PATH = BASE_PATH / "adapter/combined_residual_adapter.pt"

    # print("Round:", ROUND)
    # print("Embedding model:", EMBEDDING_MODEL)
    # print("Prototype file:", PROTOTYPES_JSON)
    # print("Prototype file exists:", PROTOTYPES_JSON.exists())

    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


    set_seed(42)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    # print("Device:", DEVICE)

    def embedding_csv(split):
        return EMBEDDINGS_DIR / f"{split}_{EMBEDDING_MODEL}_AVG:{AVG}.csv"


    def load_embedding_split(split):
        path = embedding_csv(split)
        frame = pd.read_csv(path)
        required = {"table", "col", "header", "embedding"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing columns in {path}: {missing}")

        frame = frame.dropna(subset=["header", "embedding"]).reset_index(drop=True)
        values = [
            ast.literal_eval(value) if isinstance(value, str) else value
            for value in frame["embedding"]
        ]
        embeddings = np.asarray(values, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] < 2:
            raise ValueError(f"Invalid embedding shape for {path}: {embeddings.shape}")

        return frame, embeddings[:, :-1]


    train_df, train_embeddings = load_embedding_split("train")
    val_df, val_embeddings = load_embedding_split("val")
    test_df, test_embeddings = load_embedding_split("test")

    with PROTOTYPES_JSON.open() as file:
        prototype_dict = json.load(file)

    prototype_labels = list(prototype_dict)
    prototype_embeddings = np.asarray(
        [prototype_dict[label] for label in prototype_labels],
        dtype=np.float32,
    )
    if prototype_embeddings.ndim != 2:
        raise ValueError(f"Invalid prototype shape: {prototype_embeddings.shape}")
    if prototype_embeddings.shape[1] != train_embeddings.shape[1]:
        raise ValueError(
            f"Dimension mismatch: prototypes={prototype_embeddings.shape}, "
            f"train={train_embeddings.shape}"
        )

    prototype_by_label = dict(zip(prototype_labels, prototype_embeddings))
    # print("Train embeddings:", train_embeddings.shape)
    # print("Validation embeddings:", val_embeddings.shape)
    # print("Test embeddings:", test_embeddings.shape)
    # print("Prototype embeddings:", prototype_embeddings.shape)

    contrastive_labels = train_df["header"].astype(str).tolist()
    label_counts = pd.Series(contrastive_labels).value_counts()
    valid_labels = set(label_counts[label_counts >= 2].index)
    keep = np.asarray([label in valid_labels for label in contrastive_labels])

    contrastive_embeddings = train_embeddings[keep]
    contrastive_labels = [label for label, keep_row in zip(contrastive_labels, keep) if keep_row]
    label_names = sorted(set(contrastive_labels))
    label_to_idx = {label: index for index, label in enumerate(label_names)}
    encoded_labels = np.asarray([label_to_idx[label] for label in contrastive_labels], dtype=np.int64)

    X_contrastive = torch.tensor(contrastive_embeddings, dtype=torch.float32)
    y_contrastive = torch.tensor(encoded_labels, dtype=torch.long)
    EMB_DIM = X_contrastive.shape[1]
    # print("Contrastive examples:", len(X_contrastive))
    # print("Contrastive classes:", len(label_names))
    # print("Embedding dimension:", EMB_DIM)

    class PKSampler:
        def __init__(self, labels, P=8, K=4):
            self.labels = np.asarray(labels)
            self.P = P
            self.K = K
            self.indices_by_class = defaultdict(list)
            for index, label in enumerate(self.labels):
                self.indices_by_class[int(label)].append(index)
            self.classes = list(self.indices_by_class)

        def sample(self):
            selected_classes = random.sample(
                self.classes, min(self.P, len(self.classes))
            )
            batch_indices = []
            for class_id in selected_classes:
                batch_indices.extend(
                    random.choices(self.indices_by_class[class_id], k=self.K)
                )
            random.shuffle(batch_indices)
            return batch_indices


    # class ResidualAdapter(nn.Module):
    #     def __init__(self, dimension, hidden_multiplier=1.0):
    #         super().__init__()
    #         hidden_dimension = max(1, int(dimension * hidden_multiplier))
    #         self.network = nn.Sequential(
    #             nn.Linear(dimension, hidden_dimension),
    #             nn.ReLU(),
    #             nn.Linear(hidden_dimension, dimension),
    #         )
    #         nn.init.zeros_(self.network[-1].weight)
    #         nn.init.zeros_(self.network[-1].bias)

    #     def forward(self, embeddings):
    #         return embeddings + self.network(embeddings)
    def supervised_contrastive_loss(embeddings, labels, temperature=0.07):
        embeddings = F.normalize(embeddings, dim=1)
        logits = embeddings @ embeddings.T / temperature
        batch_size = embeddings.shape[0]
        self_mask = torch.eye(batch_size, device=embeddings.device, dtype=torch.bool)
        logits = logits.masked_fill(self_mask, -1e9)
        labels = labels.view(-1, 1)
        positive_mask = torch.eq(labels, labels.T) & ~self_mask
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        positive_count = positive_mask.sum(dim=1)
        valid_rows = positive_count > 0
        if not valid_rows.any():
            raise ValueError("Every sampled class must have at least two examples.")
        mean_log_prob = (positive_mask * log_prob).sum(dim=1)[valid_rows] / positive_count[valid_rows]
        return -mean_log_prob.mean()


    P = min(8, len(label_names))
    K = 4
    TEMPERATURE = 0.07
    sampler = PKSampler(encoded_labels, P=P, K=K)
    adapter = ResidualAdapter(EMB_DIM).to(DEVICE)
    # print(adapter)

    CONTRASTIVE_EPOCHS = 300
    CONTRASTIVE_LEARNING_RATE = 1e-4
    CONTRASTIVE_WEIGHT_DECAY = 1e-5

    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=CONTRASTIVE_LEARNING_RATE,
        weight_decay=CONTRASTIVE_WEIGHT_DECAY,
    )
    contrastive_loss_history = []

    for epoch in range(1, CONTRASTIVE_EPOCHS + 1):
        adapter.train()
        batch_indices = sampler.sample()
        batch_x = X_contrastive[batch_indices].to(DEVICE)
        batch_y = y_contrastive[batch_indices].to(DEVICE)
        loss = supervised_contrastive_loss(adapter(batch_x), batch_y, TEMPERATURE)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        contrastive_loss_history.append(loss.item())

    plt.figure(figsize=(8, 4))
    plt.plot(contrastive_loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Supervised contrastive loss")
    plt.title("Stage 1: contrastive adapter training")
    plt.grid(alpha=0.2)
    plt.show()

    def make_prototype_targets(frame, embeddings, split):
        labels = frame["header"].astype(str).to_numpy()
        known = np.asarray([label in prototype_by_label for label in labels])
        kept_labels = labels[known]
        targets = np.asarray([prototype_by_label[label] for label in kept_labels], dtype=np.float32)
        return embeddings[known], kept_labels, targets


    train_x, train_labels, train_targets = make_prototype_targets(train_df, train_embeddings, "train")
    val_x, val_labels, val_targets = make_prototype_targets(val_df, val_embeddings, "validation")
    test_x, test_labels, test_targets = make_prototype_targets(test_df, test_embeddings, "test")

    X_train = torch.tensor(train_x, dtype=torch.float32, device=DEVICE)
    Y_train = torch.tensor(train_targets, dtype=torch.float32, device=DEVICE)
    # print("Prototype-training examples:", len(X_train))

    def cosine_distance_loss(predictions, targets):
        return (1 - F.cosine_similarity(predictions, targets, dim=1)).mean()


    PROTOTYPE_EPOCHS = 300
    PROTOTYPE_BATCH_SIZE = 128
    PROTOTYPE_LEARNING_RATE = 1e-4
    PROTOTYPE_WEIGHT_DECAY = 1e-5

    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=PROTOTYPE_LEARNING_RATE,
        weight_decay=PROTOTYPE_WEIGHT_DECAY,
    )
    prototype_loss_history = []

    for epoch in range(1, PROTOTYPE_EPOCHS + 1):
        adapter.train()
        order = torch.randperm(len(X_train), device=DEVICE)
        epoch_losses = []
        for start in range(0, len(order), PROTOTYPE_BATCH_SIZE):
            indices = order[start:start + PROTOTYPE_BATCH_SIZE]
            loss = cosine_distance_loss(adapter(X_train[indices]), Y_train[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        mean_loss = float(np.mean(epoch_losses))
        prototype_loss_history.append(mean_loss)

    plt.figure(figsize=(8, 4))
    plt.plot(prototype_loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Cosine distance loss")
    plt.title("Stage 2: prototype-matching adapter training")
    plt.grid(alpha=0.2)
    plt.show()


    # ADAPTER_PATH = BASE_PATH / "adapter/combined_adapter.pt"
    ADAPTER_PATH = config["BASE_PATH"] / f"CTA-SCH-R{config['ROUND']}/supplementary_files/combined_adapter_{config['EMBEDDING_MODEL']}_AVG-{config['AVG']}.pt"
    #ADAPTER_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": adapter.state_dict(),
            "embedding_dimension": EMB_DIM,
            "label_to_idx": label_to_idx,
            "prototype_labels": prototype_labels,
            "config": config,
            "training": {
                "contrastive_epochs": CONTRASTIVE_EPOCHS,
                "prototype_epochs": PROTOTYPE_EPOCHS,
                "temperature": TEMPERATURE,
            },
        },
        ADAPTER_PATH,
    )

    # print("Saved combined adapter to:", ADAPTER_PATH)

    adapter.eval()
    prototype_tensor = F.normalize(torch.tensor(prototype_embeddings, dtype=torch.float32, device=DEVICE), dim=1)

    def adapt_embeddings(embeddings):
        tensor = torch.tensor(embeddings, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            return adapter(tensor).cpu().numpy().astype(np.float32)


    def evaluate_split(frame, embeddings, split):
        adapted = adapt_embeddings(embeddings)
        normalized = F.normalize(torch.tensor(adapted, dtype=torch.float32, device=DEVICE), dim=1)
        similarities = normalized @ prototype_tensor.T
        scores, indices = similarities.max(dim=1)
        predictions = np.asarray([prototype_labels[index] for index in indices.cpu().tolist()])
        labels = frame["header"].astype(str).to_numpy()
        known = np.asarray([label in prototype_by_label for label in labels])
        accuracy = float(np.mean(predictions[known] == labels[known])) if known.any() else float("nan")
        # print(f"{split}: rows={len(labels)}, known={known.sum()}, accuracy={accuracy:.4f}, mean similarity={scores.mean().item():.4f}")
        return adapted, predictions, scores.cpu().numpy(), labels, known


    val_adapted, val_predictions, val_scores, val_all_labels, val_known = evaluate_split(val_df, val_embeddings, "validation")
    test_adapted, test_predictions, test_scores, test_all_labels, test_known = evaluate_split(test_df, test_embeddings, "test")

    plot_count = min(len(test_embeddings), 2000)
    plot_indices = np.arange(plot_count)
    combined = np.vstack([test_embeddings[plot_indices], test_adapted[plot_indices], prototype_embeddings])
    projection = PCA(n_components=2, random_state=42).fit_transform(combined)
    original_2d = projection[:plot_count]
    adapted_2d = projection[plot_count:2 * plot_count]
    prototype_2d = projection[2 * plot_count:]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for axis, points, title in zip(axes, [original_2d, adapted_2d], ["Original test embeddings", "Combined-adapter embeddings"]):
        axis.scatter(points[:, 0], points[:, 1], s=12, alpha=0.5, label="test")
        axis.scatter(prototype_2d[:, 0], prototype_2d[:, 1], s=30, marker="x", label="prototype")
        axis.set_title(title)
        axis.set_xlabel("PCA 1")
        axis.set_ylabel("PCA 2")
        axis.grid(alpha=0.2)
        axis.legend()
    plt.tight_layout()
    plt.show()

    end_time = time.time()
    print(f"Total execution time for data pre_processing: {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    train_combined_adapter()
