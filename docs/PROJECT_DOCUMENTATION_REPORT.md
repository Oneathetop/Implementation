# Project Documentation Report

## 1. Prototype Logic / Backend Implementation

The prototype accepts a URL either typed by the user or decoded from a QR code, derives URL-based features, classifies the URL with a Random Forest model, and returns a phishing probability with a human-readable explanation and recommendation. QR image decoding happens in the Flutter client; the backend receives the decoded URL, not the QR image.

### 1.1 Chosen dataset and justification

The project uses the **PhiUSIIL Phishing URL Dataset**, stored as `backend/datasets/raw/PhiUSIIL_Phishing_URL_Dataset.xlsx`. The workbook contains 235,795 data rows and 56 columns, including a URL and binary label. It is an appropriate starting point because the application’s prediction target is the destination URL embedded in a QR code, and the dataset supplies labeled URLs for supervised phishing classification.

Although the source workbook contains many precomputed URL and page-content attributes, this pipeline intentionally keeps only `URL` and `label`. Features are recomputed from the URL by the project’s own extractor, so the classifier’s inference-time inputs can also be generated from a URL submitted by the mobile app. The dataset is not a collection of QR images and does not model QR-specific visual or placement cues.

### 1.2 Dataset shape, feature types, and label

The raw workbook has **235,795 rows × 56 columns**. After selecting and cleaning the URL/label data and incorporating the optional curated URLs file, the current clean dataset has **235,383 rows × 2 columns**. The engineered dataset has **235,383 rows × 32 columns**: 31 features plus the label.

The target is an integer binary label:

| Label | Meaning | Clean rows |
|---|---|---:|
| `0` | Phishing / malicious | 100,525 |
| `1` | Legitimate / safe | 134,858 |

The 31 engineered features are numeric:

| Type | Count | Examples |
|---|---:|---|
| Integer counts (`int64`) | 14 | URL/domain/path lengths, dots, digits, query parameters, keyword count |
| Binary indicators (`int64`, 0/1) | 15 | HTTPS, IP address, suspicious extension/TLD, URL shortener, brand indicators |
| Continuous values (`float64`) | 2 | Suspicious-character ratio and Shannon entropy |

The features cover URL structure, domain and protocol characteristics, character statistics, and phishing/brand indicators. The complete feature order is defined in [`config.py`](../backend/ml/config.py); extraction logic is in [`feature_extractor.py`](../backend/ml/feature_extractor.py).

### 1.3 Data preprocessing

The preprocessing and feature-generation steps are implemented in [`preprocess.py`](../backend/ml/preprocess.py) and [`build_features.py`](../backend/ml/build_features.py):

1. Load the Excel dataset. If `curated_urls.csv` exists, curated rows replace raw rows with the same URL, then are appended.
2. Verify that `URL` and `label` are present, then discard all other source columns.
3. Remove rows missing either retained field and deduplicate by URL.
4. Save the resulting URL/label records as `datasets/processed/clean_urls.csv`.
5. Extract the configured 31 features from each URL, append the label, and save `datasets/processed/feature_dataset.csv`.

The feature-generation step checks that all configured features are present. It does not use or scale the source workbook’s precomputed features. Logistic Regression scales its inputs inside its model pipeline; Random Forest uses the numeric features directly.

### 1.4 ML model training

Both training approaches use `RANDOM_STATE = 42`, an 80/20 stratified train/test split, and labels from the engineered dataset.

#### 1.4.1 Logistic Regression: baseline model

Logistic Regression is the interpretable baseline. The implementation uses a `StandardScaler` followed by scikit-learn `LogisticRegression(max_iter=1000, random_state=42)` in a pipeline. Scaling is applied as part of the pipeline, so it is fitted with the training data rather than separately before the split. See [`train_LogReg_model.py`](../backend/ml/train_LogReg_model.py).

#### 1.4.2 Random Forest classification model

The Random Forest uses 200 trees (`n_estimators=200`), `random_state=42`, and `n_jobs=-1`. It is trained on the same feature set and split strategy, then saved as `backend/models/random_forest_model.joblib`. See [`train_RF_model.py`](../backend/ml/train_RF_model.py).

### 1.5 Model selection via evaluation

The current 31-feature dataset was evaluated with the project’s shuffled, stratified 5-fold cross-validation implementation. The results below are the mean and standard deviation across folds; precision, recall, and F1 use **label 0 (phishing)** as the positive class.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.9942 ± 0.0005 | **0.9954 ± 0.0004** |
| Phishing precision | **0.9991 ± 0.0003** | 0.9974 ± 0.0003 |
| Phishing recall | 0.9874 ± 0.0011 | **0.9919 ± 0.0010** |
| Phishing F1 | 0.9932 ± 0.0006 | **0.9946 ± 0.0004** |
| ROC-AUC | 0.9968 ± 0.0002 | **0.9970 ± 0.0004** |

Random Forest is the deployed model: it has higher mean accuracy, phishing recall, F1, and ROC-AUC, while Logistic Regression has slightly higher phishing precision. This is a metric-based selection, not evidence that the model will achieve the same performance on future traffic.

The cross-validation is row-stratified rather than grouped by root domain. URLs from the same domain may therefore appear in both training and validation folds, which can make generalization to entirely unseen domains look better than it is. The repository includes a separate root-domain grouped evaluation script; its results should be reviewed before making claims about unseen-domain performance. Older evaluation notes may describe earlier feature sets and should not be substituted for measurements on the current 31-feature pipeline.

### 1.6 API design

The FastAPI application is in [`app.py`](../backend/app.py), with prediction logic in [`predictor.py`](../backend/services/predictor.py).

| Method and route | Purpose |
|---|---|
| `GET /` | Health/status response indicating that the API is running |
| `POST /predict` | Accepts a JSON request with a `url` string and returns the classification |

Example request:

```json
{
  "url": "https://example.com"
}
```

The response includes the submitted URL, `prediction` (the model's binary class, `Malicious` or `Safe`), `risk_category`, `decision_source`, phishing `risk_score`, `risk_level`, `risk_color`, a list of explanations, `detected_file_extensions`, and a recommended action. `detected_file_extensions` is a separate observation containing suspicious extensions found at the end of the URL path (or an empty list); it does not change the model prediction. `risk_category` is the user-facing score-based assessment: **Likely Phishing** at 0.70 or above, **Suspicious** from 0.40 to below 0.70, and **No Strong Indicators** below 0.40. The category is independent of the binary class so a medium score can be surfaced as Suspicious even when the model's binary class is Safe. The score is the model's class-0 output rounded to four decimal places; it is not calibrated and should not be interpreted as a guaranteed real-world probability.

The predictor extracts features in the configured order, checks that the saved model’s feature names match that order, then predicts. The API enables permissive CORS (`*`), which is convenient for a prototype but should be restricted to trusted client origins before production use. Empty URLs are rejected in prediction logic, but the route does not translate that exception into a dedicated client-error response.

### 1.7 Explainable AI (XAI) integration

For suspicious and high-risk scores, [`explainer.py`](../backend/services/explainer.py) uses SHAP’s `TreeExplainer` with the Random Forest, regardless of the model's binary class. It selects the explanation values for the phishing class (label 0), ranks positive local contributions, and returns up to five feature-based reasons, including each observed feature value and its contribution toward phishing. The explanation also includes the model phishing score.

For scores below 0.40, the API returns a generic explanation that says no strong indicators were identified and cautions that this does not guarantee safety. Risk bands are derived from the thresholds described above; scores are not calibrated by a separate calibration step, so these thresholds should be validated against a representative held-out dataset before production use.

## 2. Frontend UI Integration of the Flutter Mobile Application

The Flutter client in [`main.dart`](../mobile_app/lib/main.dart) provides three URL-input flows:

- **Manual entry:** a URL text field and an Analyze action.
- **Live QR scan:** camera scanning via `mobile_scanner`; the decoded value is submitted as the URL.
- **QR image upload:** select an image from the gallery with `image_picker`, then decode its QR code on-device before submitting the URL.

The client sends `POST /predict` with JSON containing the URL, waits up to 30 seconds, and presents the response on a results screen. The result view displays the score-based risk category, model phishing score, color-coded risk level, analyzed URL, any detected suspicious file extension, explanation list, and recommendation. The file-extension notice is separate from SHAP reasons and does not by itself claim that the URL is malicious. Loading states and user-facing messages cover empty input, scan/image errors, invalid responses, and backend connection failures.

The backend base URL is supplied through the `API_BASE_URL` Dart define. If omitted, the current default is `http://192.168.1.3:8000`; that address must be reachable from the device and should be replaced for another development network or deployment.

## 3. Implementation Setup in Brief

From PowerShell, prepare and start the backend from the `backend` directory:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ml.preprocess
python -m ml.build_features
python -m ml.train_RF_model
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

The preprocessing command expects `datasets/raw/PhiUSIIL_Phishing_URL_Dataset.xlsx`; `curated_urls.csv` is optional and is merged when present. To rebuild the clean and feature datasets, print the current 5-fold cross-validation results for both classifiers, and retrain the deployed Random Forest model in one run, use this from `backend`:

```powershell
python -m ml.reproduce_ml_results
```

This runs the existing preprocessing, feature extraction, cross-validation, and Random Forest training implementations in sequence. It overwrites `datasets/processed/clean_urls.csv`, `datasets/processed/feature_dataset.csv`, and `models/random_forest_model.joblib`. Install the pinned dependencies in `requirements.txt` first for the closest repeatability; the input workbook and optional curated URLs must also match.

In another terminal, prepare and run the Flutter app:

```powershell
cd mobile_app
flutter pub get
flutter run --dart-define=API_BASE_URL=http://<backend-host>:8000
```

Use an address reachable from the phone/emulator, not an inaccessible loopback address. For an Android release APK, the README documents:

```powershell
flutter build apk --release `
  --dart-define=API_BASE_URL=https://your-backend.example.com
```

The backend’s pinned Python dependencies are listed in [`requirements.txt`](../backend/requirements.txt); Flutter dependencies and SDK constraints are in [`pubspec.yaml`](../mobile_app/pubspec.yaml).
