import argparse
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from model import ClinicalNet

def predict_patient(age, bmi, glucose, blood_pressure, insulin, pedigree, model_path="models/global_round_3.pt"):
    # Fit scaler on training feature distribution
    df = pd.read_csv("data/global_healthcare.csv")
    scaler = StandardScaler().fit(df.drop(columns=["outcome"]).values)

    raw_features = [[age, bmi, glucose, blood_pressure, insulin, pedigree]]
    scaled_features = scaler.transform(raw_features)

    model = ClinicalNet()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    with torch.no_grad():
        tensor_in = torch.tensor(scaled_features, dtype=torch.float32)
        risk_prob = torch.sigmoid(model(tensor_in)).item()

    return risk_prob

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference using the trained CAFEIN FL clinical model.")
    parser.add_argument("--age", type=float, default=55.0)
    parser.add_argument("--bmi", type=float, default=34.2)
    parser.add_argument("--glucose", type=float, default=165.0)
    parser.add_argument("--bp", type=float, default=82.0)
    parser.add_argument("--insulin", type=float, default=140.0)
    parser.add_argument("--pedigree", type=float, default=0.85)
    parser.add_argument("--model", type=str, default="models/global_round_3.pt")
    args = parser.parse_args()

    prob = predict_patient(args.age, args.bmi, args.glucose, args.bp, args.insulin, args.pedigree, args.model)
    print(f"Patient Clinical Risk Probability: {prob:.2%}")
