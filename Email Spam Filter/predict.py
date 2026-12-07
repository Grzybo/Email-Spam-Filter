import argparse
import joblib
from fuzzy_network import build_fuzzy, fuzzy_risk

parser = argparse.ArgumentParser(description="Email Spam Filter from provided txt file.")
parser.add_argument("file", help="Path to txt file.")
args = parser.parse_args()

if not args.file.lower().endswith(".txt"):
    parser.error("Please provide file with .txt extension.")

try:
    with open(args.file, encoding="utf-8", errors="replace") as f:
        text = f.read()
except FileNotFoundError:
    parser.error(f"File not found: {args.file}")

if not text.strip():
    parser.error("File is empty.")

vectorizer, nn = joblib.load("model_email_spam_filter2.pkl")
sim = build_fuzzy()

prediction = nn.predict_proba(vectorizer.transform([text]))[0, 1]
risk = fuzzy_risk(sim, prediction, text)

if risk < 35:
    verdict = "NOT SPAM"
elif risk <= 65:
    verdict = "SUSPICIOUS"
else:
    verdict = "SPAM"

print(f"Neural Network: {prediction:.2f}")
print(f"Risk: {risk:.1f} / 100")
print(f"Verdict: {verdict}")