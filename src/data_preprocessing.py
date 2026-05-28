import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path):
    return pd.read_csv(path)

def preprocess(df):
    df = df.dropna()
    gender = df["gender"]
    X = df.drop("diabetesMed", axis=1)
    y = df["diabetesMed"]
    X = pd.get_dummies(X, drop_first=True)
    return train_test_split(X, y, gender, test_size=0.2, random_state=42)
