"""Fit the two final models of the notebook once and save them to webapp/models/.

Same data (train + validation channels), same preprocessing and hyperparameters as the notebook.
Run from the project folder:   python -m webapp.scripts.build_models
"""
from webapp.backend.model_service import MODEL_DIR, build_models, save_models

if __name__ == "__main__":
    reg, clf, meta = build_models()
    save_models(reg, clf, meta)
    print("Saved to", MODEL_DIR)
    for k, v in meta.items():
        print(f"  {k}: {v}")
