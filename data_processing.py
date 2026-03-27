import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Modular function to prepare data for any level
def prepare_data(data_path, features, labels):
    data = pd.read_csv(data_path)
    X = data[features].values
    y = data[labels].values  # labels is now a list for multi-label

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    return X_train, X_val, y_train, y_val, scaler
