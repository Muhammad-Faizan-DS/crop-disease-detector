"""
Evaluate the crop disease classifier model.

Usage:
    python evaluate_model.py                        # Sanity check with synthetic data
    python evaluate_model.py --data path/to/test/   # Evaluate on real test dataset
                                                    # (expects class-name subfolders)
"""

import os
import sys
import argparse
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from cnn_classifier import CLASS_NAMES, IMG_SIZE


def load_model(model_path=None):
    if model_path is None:
        model_path = os.path.join(os.path.dirname(__file__), "models", "crop_disease_model.h5")
    print(f"Loading model from {model_path}")
    return tf.keras.models.load_model(model_path)


def evaluate_on_directory(model, data_dir):
    """Evaluate model on a directory with class-name subfolders."""
    from sklearn.metrics import classification_report, confusion_matrix

    datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255)
    test_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=32,
        class_mode="categorical",
        shuffle=False,
        classes=CLASS_NAMES,
    )

    print(f"\nFound {test_gen.samples} images in {len(test_gen.class_indices)} classes")
    print(f"Classes: {list(test_gen.class_indices.keys())}")

    predictions = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes

    report = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        digits=3,
        zero_division=0,
    )

    accuracy = np.mean(y_pred == y_true)
    print(f"\n{'='*60}")
    print(f"Overall Accuracy: {accuracy:.1%}")
    print(f"{'='*60}")
    print(f"\nPer-class report:\n{report}")

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix:")
    print(cm)

    return accuracy


def sanity_check(model):
    """Quick sanity check — verify model loads and produces valid outputs."""
    print("\nRunning sanity check (no test data)...")
    print(f"  Model input shape:  {model.input_shape}")
    print(f"  Model output shape: {model.output_shape}")
    print(f"  Expected classes:   {len(CLASS_NAMES)}")

    assert model.output_shape[-1] == len(CLASS_NAMES), (
        f"Model outputs {model.output_shape[-1]} classes but CLASS_NAMES has {len(CLASS_NAMES)}"
    )

    # Generate random images and verify outputs are valid probabilities
    batch = np.random.rand(5, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
    preds = model.predict(batch, verbose=0)

    assert preds.shape == (5, len(CLASS_NAMES)), f"Unexpected output shape: {preds.shape}"

    for i, p in enumerate(preds):
        assert abs(p.sum() - 1.0) < 0.01, f"Probabilities don't sum to 1: {p.sum()}"
        assert all(v >= 0 for v in p), "Negative probability found"

    print(f"  Output shape:       {preds.shape} (correct)")
    print(f"  Probabilities sum:  {preds[0].sum():.4f} (should be ~1.0)")
    print(f"  Sample prediction:  {CLASS_NAMES[np.argmax(preds[0])]} ({preds[0].max():.1%})")
    print("\n  Sanity check PASSED")


def main():
    parser = argparse.ArgumentParser(description="Evaluate crop disease classifier")
    parser.add_argument("--data", help="Path to test dataset (class-name subfolders)")
    parser.add_argument("--model", help="Path to .h5 model file")
    args = parser.parse_args()

    model = load_model(args.model)

    if args.data:
        if not os.path.isdir(args.data):
            print(f"Error: {args.data} is not a directory")
            sys.exit(1)
        evaluate_on_directory(model, args.data)
    else:
        sanity_check(model)
        print("\n  To evaluate on real data:")
        print("  python evaluate_model.py --data path/to/test/")
        print("  (expects subfolders named after each class)")


if __name__ == "__main__":
    main()
