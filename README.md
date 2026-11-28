# Phishing-Email-Detection-Model
#!/usr/bin/env python3
"""
Phishing Email Detection using Scikit-learn.
Classifies emails as Phishing (1) or Safe (0).
"""

import re
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)


# ---------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------
def load_data(path="phishing_emails.csv"):
    """
    CSV must contain two columns:
        text  - email body
        label - 1 for phishing, 0 for safe
    """
    try:
        df = pd.read_csv(path)
        print(f"[+] Loaded {len(df)} emails from {path}")
        return df
    except FileNotFoundError:
        print("[!] Dataset not found. Using built-in sample data.")
        return pd.DataFrame(SAMPLE_DATA)


# ---------------------------------------------------------
# 2. Feature engineering
# ---------------------------------------------------------
SUSPICIOUS_KEYWORDS = [
    "verify", "account", "urgent", "click", "password",
    "login", "suspend", "confirm", "bank", "prize",
    "winner", "free", "limited", "security", "update",
]


def extract_features(text):
    """Extract URL, keyword, and formatting features from an email."""
    text = str(text)
    urls = re.findall(r"https?://\S+|www\.\S+", text)

    return {
        "url_count": len(urls),
        "has_ip_url": int(any(
            re.search(r"https?://\d{1,3}(\.\d{1,3}){3}", url)
            for url in urls
        )),
        "has_suspicious_tld": int(any(
            re.search(r"\.(zip|xyz|top|club|ru|tk|ml|ga|cf|gq)(/|$)", url)
            for url in urls
        )),
        "max_url_length": max((len(url) for url in urls), default=0),
        "uses_https": int(any(url.startswith("https://") for url in urls)),
        "keyword_count": sum(
            text.lower().count(keyword) for keyword in SUSPICIOUS_KEYWORDS
        ),
        "exclamation_count": text.count("!"),
        "uppercase_ratio": sum(1 for c in text if c.isupper()) / max(len(text), 1),
    }


def add_features(df):
    features = df["text"].apply(extract_features).apply(pd.Series)
    return pd.concat([df, features], axis=1)


# ---------------------------------------------------------
# 3. Build and train the model
# ---------------------------------------------------------
def build_model(numeric_features):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    stop_words="english",
                    max_features=5000,
                ),
                "text",
            ),
            ("numeric", MinMaxScaler(), numeric_features),
        ]
    )

    return Pipeline(
        steps=[
            ("features", preprocessor),
            ("classifier", MultinomialNB()),
        ]
    )


def main():
    df = load_data()
    df = add_features(df)

    numeric_features = [
        "url_count",
        "has_ip_url",
        "has_suspicious_tld",
        "max_url_length",
        "uses_https",
        "keyword_count",
        "exclamation_count",
        "uppercase_ratio",
    ]

    X = df[["text"] + numeric_features]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model(numeric_features)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n[+] Accuracy: {accuracy:.2%}\n")
    print("[+] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

    cm = confusion_matrix(y_test, y_pred)
    print("[+] Confusion Matrix:")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Safe", "Phishing"],
    )
    display.plot(cmap="Blues")
    plt.title("Phishing Email Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()

    return model


# ---------------------------------------------------------
# 4. Sample dataset for quick testing
# ---------------------------------------------------------
SAMPLE_DATA = {
    "text": [
        "Dear customer, your account has been suspended. Click http://secure-login.xyz to verify now!",
        "Congratulations! You are a winner. Claim your prize at http://192.168.1.5/claim",
        "Urgent: verify your bank password immediately at http://bank-update.top/login",
        "Your PayPal account needs confirmation. Login at http://paypal-verify.ru",
        "Final notice: update your security details or your account will be closed.",
        "You have won a free iPhone! Click http://free-prize.club now!!!",
        "Meeting scheduled for tomorrow at 10 AM in conference room B.",
        "Please find the attached report for last quarter.",
        "Hi team, the project deadline has been moved to Friday.",
        "Your order has been shipped and will arrive on Monday.",
        "Reminder: submit your timesheet before end of day.",
        "Lunch with the client is confirmed for Thursday.",
        "The server maintenance window is scheduled for Saturday night.",
        "Please review the attached invoice and let me know if you have questions.",
        "Your subscription renewal is due next week.",
        "Thank you for attending the workshop. Slides are attached.",
        "Verify your account now at http://account-secure.xyz or lose access!",
        "You have a pending refund. Confirm your card details at http://refund.top",
        "Security alert: unusual login detected. Reset password at http://reset-password.tk",
        "Exclusive offer! Click http://limited-offer.ga to claim your reward.",
    ],
    "label": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
}


if __name__ == "__main__":
    main()
