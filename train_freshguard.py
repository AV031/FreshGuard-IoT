"""
FreshGuard MobileNetV2 training script.
Run from the project folder:
    python train_freshguard.py --data dataset --epochs 8 --batch-size 16

Dataset must have one subfolder per combined produce/freshness class, e.g.
dataset/Fresh_Apple/*.jpg, dataset/Semi-Fresh_Apple/*.jpg,
dataset/Rotten_Apple/*.jpg, etc. The script searches nested folders for the
best directory whose immediate child folders contain images.
"""
import argparse, json, os
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SIZE = (224, 224)
SEED = 42

def find_class_root(data_dir):
    candidates = []
    folders = [data_dir] + [p for p in data_dir.rglob("*") if p.is_dir()]
    for folder in folders:
        children = []
        try:
            for child in folder.iterdir():
                if child.is_dir():
                    n = sum(1 for f in child.rglob("*") if f.is_file() and f.suffix.lower() in EXTS)
                    if n:
                        children.append((child, n))
        except PermissionError:
            continue
        if len(children) >= 2:
            candidates.append((len(children), sum(n for _, n in children), folder, children))
    if not candidates:
        raise RuntimeError(
            "No class-folder structure found. Arrange images as dataset/ClassName/image.jpg, "
            "with one folder per label (e.g. Fresh_Apple, Semi-Fresh_Apple, Rotten_Apple)."
        )
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2], candidates[0][3]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--output", default="models")
    args = ap.parse_args()

    data = Path(args.data).resolve()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not data.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data}")

    root, counts = find_class_root(data)
    print(f"\nSelected dataset root: {root}\n")
    for folder, n in sorted(counts, key=lambda x: x[0].name.lower()):
        print(f"{folder.name}: {n} images")

    train_ds = keras.utils.image_dataset_from_directory(
        root, validation_split=0.20, subset="training", seed=SEED,
        image_size=SIZE, batch_size=args.batch_size, label_mode="int"
    )
    val_ds = keras.utils.image_dataset_from_directory(
        root, validation_split=0.20, subset="validation", seed=SEED,
        image_size=SIZE, batch_size=args.batch_size, label_mode="int"
    )
    labels = train_ds.class_names
    with (out / "class_names.json").open("w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)

    augment = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
    ])
    base = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = keras.Input(shape=(224, 224, 3))
    x = augment(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(len(labels), activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    checkpoint = out / "freshguard_mobilenetv2.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_accuracy", save_best_only=True),
    ]
    print("\nTraining MobileNetV2 transfer-learning model...")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    model.save(checkpoint)
    loss, acc = model.evaluate(val_ds, verbose=0)

    report = {
        "architecture": "MobileNetV2 transfer learning",
        "image_size": [224, 224],
        "classes": labels,
        "validation_accuracy": float(acc),
        "validation_loss": float(loss),
        "note": "Validation metric only; not an independent test-set result."
    }
    with (out / "training_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nTRAINING COMPLETE")
    print(f"Model: {checkpoint}")
    print(f"Labels: {out / 'class_names.json'}")
    print(f"Validation accuracy: {acc:.4f}")
    print("Do not report this validation score as real-world accuracy without independent testing.")

if __name__ == "__main__":
    main()
