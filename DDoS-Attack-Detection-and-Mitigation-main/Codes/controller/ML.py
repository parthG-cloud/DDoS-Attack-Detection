from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler

class MachineLearning():

    def __init__(self):
        print("Loading dataset ...")

        # Load dataset
        self.flow_dataset = pd.read_csv('FlowStatsfile.csv')

        # Clean columns with dots
        self.flow_dataset.iloc[:, 2] = self.flow_dataset.iloc[:, 2].str.replace('.', '')
        self.flow_dataset.iloc[:, 3] = self.flow_dataset.iloc[:, 3].str.replace('.', '')
        self.flow_dataset.iloc[:, 5] = self.flow_dataset.iloc[:, 5].str.replace('.', '')

        # Convert to float
        self.X_flow = self.flow_dataset.iloc[:, :-1].astype('float64')
        self.y_flow = self.flow_dataset.iloc[:, -1]

        # Scale features for Isolation Forest
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(self.X_flow)

        print("\nRunning Isolation Forest for anomaly detection...")
        iso = IsolationForest(contamination=0.10, random_state=0)
        iso_pred = iso.fit_predict(X_scaled)

        # Keep only inliers (value = 1)
        mask = iso_pred == 1
        self.X_clean = self.X_flow[mask]
        self.y_clean = self.y_flow[mask]

        print(f"Original samples: {len(self.X_flow)}")
        print(f"After Isolation Forest (clean samples): {len(self.X_clean)}")

        # Split cleaned data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_clean, self.y_clean, test_size=0.25, random_state=0
        )

    def RF(self):
        print("------------------------------------------------------------------------------")
        print("RANDOM FOREST AFTER ISOLATION FOREST CLEANING ...")

        self.classifier = RandomForestClassifier(
            n_estimators=50,
            criterion="entropy",
            random_state=0
        )

        self.evaluate()

    def evaluate(self):
        model = self.classifier.fit(self.X_train, self.y_train)
        y_pred = model.predict(self.X_test)

        print("Confusion matrix")
        cm = confusion_matrix(self.y_test, y_pred)
        print(cm)

        acc = accuracy_score(self.y_test, y_pred)
        print("success accuracy = {0:.2f} %".format(acc * 100))
        print("fail accuracy = {0:.2f} %".format((1 - acc) * 100))
        print("------------------------------------------------------------------------------")

def main():

    start_time = datetime.now()
    ml = MachineLearning()

    start = datetime.now()
    ml.RF()
    end = datetime.now()
    print("LEARNING and PREDICTING Time: ", (end - start))

    print("Script Time: ", (datetime.now() - start_time))

if __name__ == "__main__":
    main()
