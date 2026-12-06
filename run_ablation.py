"""Measure how the test performance changes when PageValues is removed."""

import pandas as pd

import config
import data
import evaluate
import train_ms


def main() -> None:
    train_ms.init_context()
    sessions, _ = data.load_dataset()
    train, validation, test, _ = data.split_holdout(sessions)
    without_page_values = [name for name in config.NUMERIC_FEATURES if name != "PageValues"]
    variants = {
        "all_features": config.NUMERIC_FEATURES,
        "without_PageValues": without_page_values,
    }

    rows = []
    for variant, numeric_features in variants.items():
        X_train, y_train, X_val, y_val, X_test, y_test, names, _ = data.fit_transform(
            train, validation, test, numeric_features=numeric_features,
        )
        net, _, val_scores, info = train_ms.train_mlp(X_train, y_train, X_val, y_val)
        threshold, val_f1 = evaluate.find_best_threshold(y_val, val_scores)
        test_scores = train_ms.predict_proba(net, X_test)
        rows.append({
            "variant": variant,
            "raw_features": len(numeric_features) + len(config.CATEGORICAL_FEATURES),
            "encoded_features": len(names),
            "best_epoch": info["best_epoch"],
            "validation_f1": val_f1,
            **evaluate.metrics_at_threshold(y_test, test_scores, threshold),
        })

    results = pd.DataFrame(rows)
    output = config.RESULTS_DIR / "pagevalues_ablation.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(results[["variant", "encoded_features", "threshold", "f1", "roc_auc", "pr_auc"]]
          .round(4).to_string(index=False))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
