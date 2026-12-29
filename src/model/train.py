import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import file_digest
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from diameter_ruler import NATIVE_SIDE, diameter_mm
from encoders3d import DIAMETER_ENCODERS, NeuralDiameterFusionClassifier


ROOT = Path(__file__).resolve().parent
SEED = 20261224
FOLDS = 3
ACCURACY_THRESHOLD = 0.5
CROP_SIZES = tuple(range(24, 45, 4))
NEURAL_DIAMETER_MODEL = "neural-diameter-fusion"
LIDC_WEIGHTS = ("lidc.model", "93fbac6ff0766d88ee894bf4e379acbedb7a53f242254eca84fdca7e54e723b4")


@dataclass(frozen=True)
class Settings:
    lr: float = 0.00019086772034580533
    dropout: float = 0.31957128451385886
    epochs: int = 8
    smoothing: float = 0.04
    first_weight: float = 0.5
    diameter_model: str = "lidc3d"
    batch_size: int = 8
    weight_decay: float = 0.02
    crop_size: int = 36


def arguments() -> Settings:
    defaults = Settings()
    parser = argparse.ArgumentParser(prog="train.sh", description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--lr", type=float, default=defaults.lr, help="initial AdamW learning rate")
    parser.add_argument("--dropout", type=float, default=defaults.dropout, help="head dropout in [0, 1)")
    parser.add_argument("--epochs", type=int, default=defaults.epochs, help="positive number of epochs per fold")
    parser.add_argument("--smoothing", type=float, default=defaults.smoothing, help="label smoothing in [0, 1)")
    parser.add_argument("--first-weight", type=float, default=defaults.first_weight,
                        help="weight on first observations in [0, 1]; 1 excludes follow-ups")
    parser.add_argument("--diameter-model", choices=tuple(DIAMETER_ENCODERS), default=defaults.diameter_model,
                        help="3D encoder for the diameter ruler only; the CT feature encoder stays lidc3d")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size,
                        help="even integer >= 2; each training batch has equally many positive and negative draws")
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay,
                        help="finite nonnegative AdamW weight decay; 0 disables it")
    parser.add_argument("--crop-size", type=int, choices=CROP_SIZES, default=defaults.crop_size,
                        help="CT feature crop side in voxels on the 0.75 mm grid; the ruler always uses 48")
    args = parser.parse_args()
    if not (math.isfinite(args.lr) and args.lr > 0 and args.epochs > 0
            and 0 <= args.dropout < 1 and 0 <= args.smoothing < 1 and 0 <= args.first_weight <= 1):
        parser.error("hyperparameter out of range; see --help")
    if args.batch_size < 2 or args.batch_size % 2:
        parser.error("--batch-size must be an even integer >= 2")
    if not (math.isfinite(args.weight_decay) and args.weight_decay >= 0):
        parser.error("--weight-decay must be finite and nonnegative")
    return Settings(**vars(args))


@dataclass(frozen=True)
class Dataset:
    images: np.ndarray
    clinical: np.ndarray
    labels: np.ndarray
    first: np.ndarray
    weights: np.ndarray
    split: np.ndarray
    diameter_mm: np.ndarray


def load_data(folder: Path) -> Dataset:
    with np.load(folder / "rows.npz", allow_pickle=False) as rows:
        labels, first, weights, split = (rows[k] for k in ("label", "first", "weight", "fold"))
        patient, nodule = rows["patient"], rows["nodule"]
    images = np.load(folder / "native.npy", allow_pickle=False, mmap_mode="r")
    clinical = np.load(folder / "clinical.npy", allow_pickle=False, mmap_mode="r")
    n = len(labels)
    if (clinical.shape != (n, 5) or not ((1 <= clinical[:, 0]) & (clinical[:, 0] <= 120)).all()
            or not np.isin(clinical[:, 1], (0, 1)).all()):
        raise ValueError("Diameter fusion expects age and binary sex in the first two clinical columns")
    if (any(a.shape != (n,) for a in (labels, first, weights, split, patient, nodule))
            or set(np.unique(labels)) != {0, 1} or first.dtype != np.bool_
            or not np.isfinite(weights).all() or not (weights > 0).all()
            or set(np.unique(split)) != set(range(FOLDS))
            or len(np.unique(np.column_stack((patient, split)), axis=0)) != len(np.unique(patient))
            or set(nodule[first]) != set(nodule) or first.sum() != len(np.unique(nodule))
            or images.dtype != np.int16 or images.shape != (n, NATIVE_SIDE, NATIVE_SIDE, NATIVE_SIDE)):
        raise ValueError("Training inputs are misaligned or patient folds are invalid")
    if any(set(labels[first & (split == j)]) != {0, 1} for j in range(FOLDS)):
        raise ValueError("Each validation fold must have both classes")
    sizes = np.fromiter(map(diameter_mm, images), dtype=np.float32, count=n)
    return Dataset(images, clinical[:, :2], labels, first, weights, split, sizes)


def initial_weights(folder: Path) -> Path:
    filename, expected = LIDC_WEIGHTS
    path = folder / filename
    with path.open("rb") as source:
        if not file_digest(source, "sha256").hexdigest().startswith(expected):
            raise ValueError(f"Initialization weights failed integrity check: {path}")
    return path


def build_model(config: Settings, initial: Path, auxiliary: int) -> NeuralDiameterFusionClassifier:
    return NeuralDiameterFusionClassifier(initial, auxiliary, config.dropout, config.crop_size, config.diameter_model)


@dataclass(frozen=True)
class FinalFold:
    indices: np.ndarray
    scores: np.ndarray
    loss: float
    lr: float
    predicted_diameter: np.ndarray
    checkpoint: dict
    val_accuracies: tuple[float, ...]


def accuracy(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(np.mean((scores >= ACCURACY_THRESHOLD) == labels))


@torch.inference_mode()
def validate_fold(model: NeuralDiameterFusionClassifier, images: np.ndarray, indices: np.ndarray,
                  extra: torch.Tensor, batch_size: int, prior_logit: float) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores, predicted_sizes = [], []
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start+batch_size]
        hu = torch.from_numpy(images[ids]).to(device=extra.device, dtype=torch.float32)
        outputs = [model(hu.rot90(k, (2, 3)), extra[ids]) for k in range(4)]
        logits = torch.stack([out[0] for out in outputs]).mean(0)
        predicted_sizes.append(torch.stack([out[1] for out in outputs]).mean(0).cpu().numpy())
        scores.append((logits + prior_logit).sigmoid().cpu().numpy())
    return np.concatenate(scores), np.concatenate(predicted_sizes)


def train_fold(data: Dataset, config: Settings, fold: int, initial: Path,
               device: torch.device) -> FinalFold:
    seed = SEED + 1000*fold
    torch.manual_seed(seed)
    train = np.flatnonzero(data.split != fold)
    test = np.flatnonzero((data.split == fold) & data.first)
    if not np.isfinite(data.diameter_mm[train]).any():
        raise ValueError("The training fold needs available diameter teacher readings")
    clinical_scaler = StandardScaler().fit(data.clinical[train])
    extra = torch.as_tensor(clinical_scaler.transform(data.clinical).clip(-5, 5),
                            dtype=torch.float32, device=device)
    diameter_targets = torch.as_tensor(data.diameter_mm, dtype=torch.float32, device=device)
    model = build_model(config, initial, extra.shape[1]).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config.lr, weight_decay=config.weight_decay)
    weights = (1-config.first_weight)*data.weights[train] + config.first_weight*data.first[train]
    y = data.labels[train]
    prior = float(np.average(y, weights=weights))
    prior_logit = math.log(prior/(1-prior))
    pools = [np.flatnonzero(y == label) for label in (0, 1)]
    targets = torch.as_tensor(y, dtype=torch.float32, device=device)
    batch_size = config.batch_size
    batches = math.ceil(len(train)/batch_size)
    mean_loss = lr = float("nan")
    val_accuracies = []
    last_validation = None
    for epoch in range(config.epochs):
        rng = np.random.default_rng(seed + epoch + 1)
        torch.manual_seed(seed + epoch + 1)
        model.train()
        lr = config.lr * (.55 + .45*math.cos(math.pi*epoch/config.epochs))
        for group in optimizer.param_groups:
            group["lr"] = lr
        draws = np.column_stack([rng.choice(pool, (batches, batch_size//2),
                                            p=weights[pool]/weights[pool].sum()) for pool in pools])
        total = torch.zeros((), device=device)
        for batch in draws:
            ids = train[batch]
            optimizer.zero_grad(set_to_none=True)
            hu = torch.from_numpy(data.images[ids]).to(device=device, dtype=torch.float32)
            hu = hu.rot90(int(rng.integers(4)), (2, 3))
            for axis in (1, 3):
                if rng.random() < .5:
                    hu = hu.flip(axis)
            logits, predicted_mm = model(hu, extra[ids])
            truth = targets[batch]*(1-config.smoothing) + .5*config.smoothing
            loss = F.binary_cross_entropy_with_logits(logits, truth)
            teacher = diameter_targets[ids]
            valid = torch.isfinite(teacher)
            if valid.any():
                loss = loss + F.smooth_l1_loss(predicted_mm[valid] / 10, teacher[valid] / 10, beta=.1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
        mean_loss = total.item()/batches
        last_validation = validate_fold(model, data.images, test, extra, batch_size, prior_logit)
        scores, _ = last_validation
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite validation scores for fold {fold+1}, epoch {epoch+1}")
        val_accuracy = accuracy(data.labels[test], scores)
        val_accuracies.append(val_accuracy)
        print(f"Fold {fold+1}/{FOLDS} · epoch {epoch+1}/{config.epochs} · "
              f"loss {mean_loss:.6f} · val_acc {val_accuracy:.8f}")
    if last_validation is None:
        raise ValueError("At least one training epoch is required")
    checkpoint = {
        "model": NEURAL_DIAMETER_MODEL, "image_encoder": model.image_encoder, "settings": asdict(config),
        "fold": fold + 1,
        "state_dict": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
        "clinical_mean": torch.as_tensor(clinical_scaler.mean_),
        "clinical_scale": torch.as_tensor(clinical_scaler.scale_),
        "prior_logit": prior_logit,
    }
    scores, predicted_sizes = last_validation
    return FinalFold(test, scores, mean_loss, lr, predicted_sizes, checkpoint, tuple(val_accuracies))


def export(folder: Path, data: Dataset, config: Settings, results: list[FinalFold]) -> Path:
    n = len(data.labels)
    all_scores = np.full(n, np.nan)
    if len(results) != FOLDS:
        raise ValueError("All validation folds must finish before export")
    for j, result in enumerate(results):
        indices = np.flatnonzero(data.first & (data.split == j))
        if (not np.array_equal(indices, result.indices) or result.scores.shape != indices.shape
                or not np.isfinite(result.scores).all() or np.any((result.scores < 0) | (result.scores > 1))
                or not math.isfinite(result.loss) or not math.isfinite(result.lr)):
            raise ValueError(f"Invalid final-epoch output for fold {j+1}")
        if (result.predicted_diameter.shape != indices.shape or not np.isfinite(result.predicted_diameter).all()
                or not (result.predicted_diameter > 0).all() or not result.checkpoint):
            raise ValueError(f"Invalid neural diameter output for fold {j+1}")
        if (len(result.val_accuracies) != config.epochs or not result.val_accuracies
                or not all(0 <= value <= 1 for value in result.val_accuracies)
                or result.val_accuracies[-1] != accuracy(data.labels[indices], result.scores)):
            raise ValueError(f"Invalid validation accuracy history for fold {j+1}")
        all_scores[indices] = result.scores
    labels, scores = data.labels[data.first], all_scores[data.first]
    pooled = roc_auc_score(labels, scores)
    pooled_accuracy = accuracy(labels, scores)
    fold_aucs = [roc_auc_score(data.labels[result.indices], result.scores) for result in results]
    mean_val_accuracies = np.mean([result.val_accuracies for result in results], axis=0)
    average_accuracy = float(mean_val_accuracies[-1])
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}.csv"
    fields = ("kind", "fold", "epoch", "train_loss", "epoch_lr", "auc", "accuracy", "row_index",
              "label", "score", "fpr", "tpr", "threshold", "seed", "model", "image_encoder",
              *asdict(config), "diameter_mm", "diameter_available", "predicted_diameter_mm", "ruler_mae_mm")
    writing = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=folder, delete=False)
    staged = Path(writing.name)
    try:
        with writing as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            common = dict(epoch=config.epochs, seed=SEED, model=NEURAL_DIAMETER_MODEL,
                          image_encoder=NeuralDiameterFusionClassifier.image_encoder, **asdict(config))
            writer.writerow(dict(common, kind="auc", fold="pooled", auc=pooled, accuracy=pooled_accuracy))
            writer.writerow(dict(common, kind="accuracy", fold="average", accuracy=average_accuracy))
            for epoch, mean_accuracy in enumerate(mean_val_accuracies, 1):
                epoch_fields = dict(common, kind="val_accuracy", epoch=epoch)
                for j, result in enumerate(results, 1):
                    writer.writerow(dict(epoch_fields, fold=j, accuracy=result.val_accuracies[epoch-1]))
                writer.writerow(dict(epoch_fields, fold="average", accuracy=mean_accuracy))
            for j, result in enumerate(results, 1):
                fold_labels = data.labels[result.indices]
                fold_row = dict(common, kind="auc", fold=j, train_loss=result.loss,
                                epoch_lr=result.lr, auc=fold_aucs[j-1], accuracy=result.val_accuracies[-1])
                teacher = data.diameter_mm[result.indices]
                valid = np.isfinite(teacher)
                if valid.any():
                    fold_row["ruler_mae_mm"] = float(np.abs(result.predicted_diameter[valid] - teacher[valid]).mean())
                writer.writerow(fold_row)
                for k, (i, label, score) in enumerate(zip(result.indices, fold_labels, result.scores, strict=True)):
                    reading = float(teacher[k])
                    available = bool(valid[k])
                    row = dict(common, kind="prediction", fold=j, row_index=i, label=label, score=score,
                               diameter_mm=reading if available else "", diameter_available=int(available),
                               predicted_diameter_mm=float(result.predicted_diameter[k]))
                    writer.writerow(row)
            curves = [(str(j), data.labels[result.indices], result.scores) for j, result in enumerate(results, 1)]
            curves.append(("pooled", labels, scores))
            for fold, curve_labels, curve_scores in curves:
                fpr, tpr, thresholds = roc_curve(curve_labels, curve_scores, drop_intermediate=False)
                for x, y, threshold in zip(fpr, tpr, thresholds, strict=True):
                    writer.writerow(dict(common, kind="roc", fold=fold, fpr=x, tpr=y, threshold=threshold))
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    for j, result in enumerate(results, 1):
        checkpoint_path = path.with_suffix(f".fold{j}.pt")
        torch.save(result.checkpoint, checkpoint_path)
        print(f"Fold {j} checkpoint: {checkpoint_path}")
    print(f"AVG accuracy (threshold >= {ACCURACY_THRESHOLD}): {average_accuracy:.8f}")
    for j, auc in enumerate(fold_aucs, 1):
        print(f"Fold {j} AUROC: {auc:.8f}")
    print(f"Main pooled OOF AUROC: {pooled:.8f}")
    return path


def main() -> None:
    config = arguments()
    initial = initial_weights(ROOT / "pretrained")
    data = load_data(ROOT / "data")
    measured = np.isfinite(data.diameter_mm)
    print(f"Geometric ruler: {measured.sum()}/{len(measured)} measurements available; "
          f"{measured[data.first].sum()}/{data.first.sum()} on first observations. Unavailable readings are flagged.")
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {NEURAL_DIAMETER_MODEL} on {device} with {config.diameter_model} ruler and "
          f"{NeuralDiameterFusionClassifier.image_encoder} CT encoder; {int(data.first.sum())} index nodules.")
    with threadpool_limits(limits=3):
        results = [train_fold(data, config, j, initial, device) for j in range(FOLDS)]
    print("CSV:", export(ROOT / "log", data, config, results))


if __name__ == "__main__":
    main()
