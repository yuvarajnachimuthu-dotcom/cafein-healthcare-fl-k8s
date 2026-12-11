import os
import ssl
import torch
from flask import Flask, request, jsonify
from sklearn.metrics import roc_auc_score, f1_score
import pandas as pd
from sklearn.preprocessing import StandardScaler
from werkzeug.serving import WSGIRequestHandler
from model import ClinicalNet
from privacy_utils import fed_avg

app = Flask(__name__)

ALLOWED_CLIENTS = {"hospital_a", "hospital_b", "hospital_c"}
EXPECTED_CLIENTS_PER_ROUND = int(os.getenv("MIN_CLIENTS", "3"))

global_model = ClinicalNet()
current_round = 1
round_submissions = {}

def evaluate_global_model():
    df = pd.read_csv("data/global_healthcare.csv")
    X = StandardScaler().fit_transform(df.drop(columns=["outcome"]).values)
    y = df["outcome"].values
    global_model.eval()
    with torch.no_grad():
        logits = global_model(torch.tensor(X, dtype=torch.float32)).squeeze()
        probs = torch.sigmoid(logits).numpy()
        preds = (probs > 0.5).astype(int)
    return roc_auc_score(y, probs), f1_score(y, preds)

def get_client_cn():
    peercert = request.environ.get("peercert")
    if not peercert:
        return None
    for sub in peercert.get("subject", ()):
        for key, value in sub:
            if key == "commonName":
                return value
    return None

@app.route("/healthz", methods=["GET"])
def healthz():
    return jsonify({"status": "healthy", "round": current_round}), 200

@app.route("/global-model", methods=["GET"])
def get_global_model():
    state = {k: v.tolist() for k, v in global_model.state_dict().items()}
    return jsonify({"round": current_round, "weights": state})

@app.route("/submit-update", methods=["POST"])
def submit_update():
    global current_round, round_submissions

    payload = request.json
    claimed_id = payload.get("client_id")
    cert_cn = get_client_cn()

    if cert_cn and (cert_cn not in ALLOWED_CLIENTS or cert_cn != claimed_id):
        return jsonify({"error": f"Unauthorized client identity: {cert_cn}"}), 403

    round_submissions[claimed_id] = {
        "weights": payload["weights"],
        "samples": payload["num_samples"]
    }
    print(f"[Round {current_round}] Received update from {claimed_id} ({len(round_submissions)}/{EXPECTED_CLIENTS_PER_ROUND})")

    if len(round_submissions) >= EXPECTED_CLIENTS_PER_ROUND:
        weights_list = [v["weights"] for v in round_submissions.values()]
        sizes_list = [v["samples"] for v in round_submissions.values()]
        new_state = fed_avg(weights_list, sizes_list)
        global_model.load_state_dict(new_state)

        auc, f1 = evaluate_global_model()
        print(f"=== Round {current_round} Aggregated | Global AUC: {auc:.4f} | F1: {f1:.4f} ===")

        os.makedirs("models", exist_ok=True)
        torch.save(global_model.state_dict(), f"models/global_round_{current_round}.pt")
        round_submissions = {}
        current_round += 1

    return jsonify({"status": "accepted", "next_round": current_round})

class MTLSRequestHandler(WSGIRequestHandler):
    def make_environ(self):
        environ = super().make_environ()
        if hasattr(self.connection, "getpeercert"):
            environ["peercert"] = self.connection.getpeercert()
        return environ

if __name__ == "__main__":
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_cert_chain(certfile="certs/server.crt", keyfile="certs/server.key")
    context.load_verify_locations(cafile="certs/ca.crt")

    app.run(host="0.0.0.0", port=8443, ssl_context=context, request_handler=MTLSRequestHandler)
