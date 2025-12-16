import os, shutil
import mlflow
import mlflow.sklearn
from dotenv import load_dotenv
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, log_loss
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

load_dotenv()  # той, який у вас завжди в курсі. Головне там - креди до МінІО
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
PUSHGATEWAY  = os.getenv("PUSHGATEWAY_URL", "http://localhost:9091")
EXPERIMENT   = os.getenv("MLFLOW_EXPERIMENT", "iris-train")

lrs = [0.001, 0.01]
epochs_list = [5, 20]

def push_metrics(run_id: str, acc: float, loss: float):
    reg = CollectorRegistry()
    g_acc  = Gauge("mlflow_accuracy", "Accuracy", ["run_id"], registry=reg)
    g_loss = Gauge("mlflow_loss", "Log loss", ["run_id"], registry=reg)
    g_acc.labels(run_id=run_id).set(acc)
    g_loss.labels(run_id=run_id).set(loss)
    push_to_gateway(PUSHGATEWAY, job="train_and_push", registry=reg)

def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    best = {"acc": -1.0, "run_id": None, "model_uri": None}

    for lr in lrs:
        for epochs in epochs_list:
            with mlflow.start_run() as run:
                run_id = run.info.run_id

                clf = Pipeline([
                    ("scaler", StandardScaler()),
                    ("sgd", SGDClassifier(
                        loss="log_loss",
                        learning_rate="constant",
                        eta0=lr,
                        max_iter=epochs,
                        tol=None,
                        random_state=42,
                    )),
                ])

                clf.fit(Xtr, ytr)
                proba = clf.predict_proba(Xte)
                pred = proba.argmax(axis=1)

                acc = float(accuracy_score(yte, pred))
                loss = float(log_loss(yte, proba))

                mlflow.log_param("learning_rate", lr)
                mlflow.log_param("epochs", epochs)
                mlflow.log_metric("accuracy", acc)
                mlflow.log_metric("loss", loss)
                mlflow.sklearn.log_model(clf, artifact_path="model")

                push_metrics(run_id, acc, loss)

                if acc > best["acc"]:
                    best.update(acc=acc, run_id=run_id, model_uri=f"runs:/{run_id}/model")

    os.makedirs("best_model", exist_ok=True)
    local_dir = mlflow.artifacts.download_artifacts(best["model_uri"])
    shutil.rmtree("best_model", ignore_errors=True)
    shutil.copytree(local_dir, "best_model")


if __name__ == "__main__":
    main()
