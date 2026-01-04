import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import matplotlib.pyplot as plt

class HeartDiseasePredictor:
    def __init__(self):
        self.model_file = 'models/model.pkl'
        self.train_data_file = 'data/train_data.csv'
        self.test_data_file = 'data/test_data.csv'
        self.target_dist_file = 'images/target_distribution.png'
        if os.path.exists(self.model_file):
            self.model = joblib.load(self.model_file)
        else:
            self.model = self._train_model()

    def _train_model(self):
        # Load the dataset
        file_path = 'data/updated_data_with_heart_disease_risk.csv'  # Adjust the path if needed
        df = pd.read_csv(file_path)

        # Fill missing values in "CIGS PER DAY" when both "IS_SMOKING" and "CIGS PER DAY" are missing
        df.loc[(df["IS_SMOKING"].isnull()) & (df["CIGS PER DAY"].isnull()), "CIGS PER DAY"] = df["CIGS PER DAY"].mean()

        # Fill missing values in "IS_SMOKING" based on "CIGS PER DAY"
        df.loc[(df["CIGS PER DAY"] > 0) & (df["IS_SMOKING"].isnull()), "IS_SMOKING"] = "YES"
        df.loc[(df["CIGS PER DAY"] == 0) & (df["IS_SMOKING"].isnull()), "IS_SMOKING"] = "NO"

        # Fill missing values in "CIGS PER DAY" based on "IS_SMOKING"
        df.loc[(df["IS_SMOKING"] == "YES") & (df["CIGS PER DAY"].isnull()), "CIGS PER DAY"] = df[df["IS_SMOKING"] == "YES"]["CIGS PER DAY"].mean()
        df.loc[(df["IS_SMOKING"] == "NO") & (df["CIGS PER DAY"].isnull()), "CIGS PER DAY"] = 0

        # Features and target variable
        X = df.drop("Has Heart Disease", axis=1)
        y = df["Has Heart Disease"]

        # Check the distribution of the target variable
        if not os.path.exists(self.target_dist_file):
            fig, ax = plt.subplots()  # Create a new figure with a subplot
            y.value_counts().plot(kind='bar', ax=ax)  # Plot the data on the subplot
            fig.savefig(self.target_dist_file)  # Save the figure as an image
            plt.close(fig)  # Close the figure

        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

        # Add the target variable back to the training and testing feature sets
        X_train = X_train.join(y_train)
        X_test = X_test.join(y_test)

        # Save the training and testing data to separate CSV files
        if not os.path.exists(self.train_data_file):
            X_train.to_csv(self.train_data_file, index=False)
        if not os.path.exists(self.test_data_file):
            X_test.to_csv(self.test_data_file, index=False)

        # Preprocessing pipeline
        numeric_features = ["AGE", "CIGS PER DAY", "TOTAL CHOL", "BMI", "FASTING BLOOD SUGAR"]
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler())
        ])

        categorical_features = ["SEX", "IS_SMOKING", "PRESURER"]
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_features),
                ("cat", categorical_transformer, categorical_features)
            ]
        )

        # Model pipeline
        model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=42))
        ])

        # Fit the model on the training data
        model.fit(X_train.drop("Has Heart Disease", axis=1), y_train)

        # Predict on the training data and calculate accuracy
        y_train_pred = model.predict(X_train.drop("Has Heart Disease", axis=1))
        train_accuracy = accuracy_score(y_train, y_train_pred)
        print(f'Training Accuracy: {train_accuracy}')

        # Predict on the testing data and calculate accuracy
        y_test_pred = model.predict(X_test.drop("Has Heart Disease", axis=1))
        test_accuracy = accuracy_score(y_test, y_test_pred)
        print(f'Testing Accuracy: {test_accuracy}')

        # Save the trained model to a file
        joblib.dump(model, self.model_file)

        return model

    def predict_proba(self, input_data):
        return self.model.predict_proba(input_data)
