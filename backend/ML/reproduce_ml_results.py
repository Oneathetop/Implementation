"""Rebuild the feature data, reproduce cross-validation results, and train the deployed model."""

from ml import build_features, cross_validate_models, preprocess, train_RF_model


def main():
    print("=" * 60)
    print("Reproducing the ML pipeline")
    print("=" * 60)

    preprocess.main()
    build_features.main()
    cross_validate_models.main()
    train_RF_model.main()

    print("\nML reproduction completed.")


if __name__ == "__main__":
    main()
