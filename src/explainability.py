import shap
import matplotlib.pyplot as plt
import os

def explain(model, X_test):

    # SHAP explainer
    explainer = shap.TreeExplainer(model)

    # SHAP values
    shap_values = explainer.shap_values(X_test)

    # ساخت figure جدید
    fig = plt.figure(figsize=(10, 6))

    # رسم
    shap.summary_plot(
        shap_values,
        X_test,
        show=False
    )

    # مسیر ذخیره
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    save_dir = os.path.join(BASE_DIR, "visuals", "shap_plots")

    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "summary.png")

    # ذخیره واقعی figure
    fig = plt.gcf()
    fig.savefig(save_path, bbox_inches='tight', dpi=300)

    print("Saved SHAP plot to:")
    print(save_path)

    plt.show()

    #plt.close(fig)
