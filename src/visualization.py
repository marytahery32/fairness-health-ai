import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os


def plot_confusion_matrix(y_test, preds):

    cm = confusion_matrix(y_test, preds)

    plt.figure(figsize=(6,5))

    sns.heatmap(cm, annot=True, fmt='d')

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    save_dir = os.path.join(BASE_DIR, "visuals", "fairness_plots")

    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "confusion_matrix.png")

    plt.savefig(save_path, bbox_inches='tight', dpi=300)

    plt.show()