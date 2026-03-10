from flask import Flask, render_template, request
import joblib
import re
import urllib.parse
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ---------------- LOAD MODELS ----------------

model = joblib.load("model.pkl")

semantic_model = SentenceTransformer("all-MiniLM-L6-v2")

scam_patterns = [
    "you won a reward",
    "claim your prize now",
    "verify your bank account",
    "your account will be blocked",
    "urgent action required",
    "click the link to receive money",
    "confirm your banking details",
    "update your kyc immediately",
    "send money to receive reward",
    "limited time prize offer"
]

pattern_embeddings = semantic_model.encode(scam_patterns)

trusted_domains = [
    "google.com","microsoft.com","amazon.com","paypal.com",
    "facebook.com","instagram.com","apple.com","linkedin.com","netflix.com"
]


# ---------------- DOMAIN EXTRACT ----------------

def extract_domain(url):

    if not url.startswith("http"):
        url = "http://" + url

    parsed = urllib.parse.urlparse(url)

    domain = parsed.netloc.lower()

    if domain.startswith("www."):
        domain = domain[4:]

    return domain


# ---------------- ANALYSIS FUNCTION ----------------

def analyze_sms(text):

    text_lower = text.lower()

    prob = model.predict_proba([text])[0][1]

    risk = int(prob * 70)

    reasons = []
    detected_urls = []

    # ---------- Semantic scam detection ----------

    msg_embedding = semantic_model.encode([text])
    similarity = cosine_similarity(msg_embedding, pattern_embeddings)

    if similarity.max() > 0.65:
        risk += 25
        reasons.append("Message similar to known scam patterns")

    # ---------- URL detection ----------

    urls = re.findall(r'https?://\S+|www\.\S+', text)

    for url in urls:

        detected_urls.append(url)

        domain = extract_domain(url)

        if any(td in domain for td in trusted_domains):

            risk = max(risk - 40, 0)
            reasons.append("Trusted domain detected")

        else:

            risk += 20
            reasons.append("Suspicious link detected")

    # ---------- Suspicious domains ----------

    suspicious_domains = [".xyz",".top",".club",".online",".site",".live",".info"]

    for d in suspicious_domains:

        if d in text_lower:

            risk += 20
            reasons.append("Suspicious domain extension")

    # ---------- Brand impersonation ----------

    fake_brands = ["g00gle","micros0ft","paypa1","amaz0n"]

    for brand in fake_brands:

        if brand in text_lower:

            risk += 40
            reasons.append("Brand impersonation detected")

    # ---------- Financial fraud detection ----------

    if re.search(r'(rs\.?\s?\d+|₹\s?\d+)', text_lower):

        risk += 20
        reasons.append("Financial transaction mentioned")

    # ---------- Urgency detection ----------

    urgency_words = ["urgent","immediately","act now"]

    for word in urgency_words:

        if word in text_lower:

            risk += 10
            reasons.append("Urgency language detected")

    # ---------- Limit risk ----------

    risk = max(0, min(risk, 100))

    if risk >= 70:

        result = "High Risk Scam"

    elif risk >= 40:

        result = "Suspicious Message"

    else:

        result = "Safe Message"

    reasons = list(set(reasons))

    return result, risk, reasons, detected_urls


# ---------------- HOME PAGE ----------------

@app.route("/")
def home():

    return render_template("index.html")


# ---------------- SCAN PAGE ----------------

@app.route("/scan", methods=["GET","POST"])
def scan():

    if request.method == "POST":

        msg = request.form["message"]

        result, risk, reasons, urls = analyze_sms(msg)

        return render_template(
            "scan.html",
            result=result,
            risk=risk,
            reasons=reasons,
            urls=urls
        )

    return render_template("scan.html")


# ---------------- RUN SERVER ----------------

if __name__ == "__main__":

    app.run(debug=True)