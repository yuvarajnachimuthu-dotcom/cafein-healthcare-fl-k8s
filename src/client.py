import os
import time
import requests
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from model import ClinicalNet
from privacy_utils import add_differential_privacy

CLIENT_ID = os.getenv("CLIENT_ID", "hospital_a")
SERVER_URL = os.getenv("SERVER_URL", "https://localhost:8443")
ROUNDS = int(os.getenv("FL_ROUNDS", "3"))
LOCAL_EPOCHS = int(os.getenv("LOCAL_EPOCHS", "5"))
CERT = (f"certs/{CLIENT_ID}.crt", f"certs/{CLIENT_ID}.key")
CA_CERT = "certs/ca.crt"
def load_local_data():
df = pd.read_csv(f"data/partitions/{CLIENT_ID}.csv")
X = StandardScaler().fit_transform(df.drop(columns=["outcome"]).values)
y = df["outcome"].values
return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32).unsqueeze(1)
def train_local(model, X, y):
model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.BCEWithLogitsLoss()
for _ in range(LOCAL_EPOCHS):
optimizer.zero_grad()
out = model(X)
loss = criterion(out, y)
loss.backward()
optimizer.step()
return model.state_dict()
def run_federated_client():
X, y = load_local_data()
model = ClinicalNet()
for r in range(1, ROUNDS + 1):
resp = requests.get(f"{SERVER_URL}/global-model", cert=CERT, verify=CA_CERT)
resp.raise_for_status()
data = resp.json()
state_dict = {k: torch.tensor(v) for k, v in data["weights"].items()}
model.load_state_dict(state_dict)
updated_weights = train_local(model, X, y)
dp_weights = add_differential_privacy(updated_weights, clip_norm=1.5, noise_multiplier=0.02)
post_resp = requests.post(
f"{SERVER_URL}/submit-update",
json={"client_id": CLIENT_ID, "num_samples": len(X), "weights": dp_weights},
cert=CERT,
verify=CA_CERT
)
print(f"[{CLIENT_ID}] Round {r} submitted -> Server response: {post_resp.json()}")
time.sleep(2)
if name == "main":
run_federated_client()
