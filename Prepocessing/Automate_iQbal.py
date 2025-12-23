import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    return df

def clean_data(df):
    df = df.copy()
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges'])
    return df

def encode_and_scale(df):
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    df = pd.get_dummies(df, drop_first=True)
    scaler = StandardScaler()
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    df[num_cols] = scaler.fit_transform(df[num_cols])
    return df

def split_data(df, target_col='Churn'):
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test

def save_result(X_train, X_test, y_train, y_test, output_folder='namadataset_preprocessing/'):
    import os
    os.makedirs(output_folder, exist_ok=True)
    X_train.to_csv(output_folder + 'X_train.csv', index=False)
    X_test.to_csv(output_folder + 'X_test.csv', index=False)
    y_train.to_csv(output_folder + 'y_train.csv', index=False)
    y_test.to_csv(output_folder + 'y_test.csv', index=False)
    print("✅ Preprocessing complete. All files saved.")

def preprocess_pipeline(data_path):
    df = load_data(data_path)
    df = clean_data(df)
    df = encode_and_scale(df)
    X_train, X_test, y_train, y_test = split_data(df)
    save_result(X_train, X_test, y_train, y_test)
    return X_train, X_test, y_train, y_test

if __name__ == '__main__':
    data_path = '/content/drive/MyDrive/Asah ML 2025/Submission Sistem Machine Learning/Eksperimen_SML_iQbal/Telco-Customer-Churn.csv'  # sesuaikan path‑nya
    preprocess_pipeline(data_path)