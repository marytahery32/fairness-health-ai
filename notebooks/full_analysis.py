import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.data_preprocessing import load_data, preprocess
from src.model import train_model, evaluate
from src.fairness import demographic_parity, equal_opportunity
from src.explainability import explain
from src.visualization import plot_confusion_matrix

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
data_path = os.path.join(BASE_DIR, 'data', 'diabetes.csv')

df = load_data(data_path)

X_train, X_test, y_train, y_test, gender_train, gender_test = preprocess(df)
model = train_model(X_train, y_train)

acc, preds = evaluate(model, X_test, y_test)
print("Accuracy:", acc)

gender = gender_test.values

print("Demographic Parity:", demographic_parity(preds, gender))
print("Equal Opportunity:", equal_opportunity(y_test.values, preds, gender))


explain(model, X_test)
plot_confusion_matrix(y_test, preds)



