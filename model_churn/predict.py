import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://127.0.0.1:5000/")

# Não precisa subir um arquivo pkl no diretório
# É possível pegar direto do mlflow
# Se houver mais de uma versão dentro de um modelo, basta mudar a versão
# model = mlflow.sklearn.load_model("models:/churn-tmw/1") -> Exemplo
# model = mlflow.sklearn.load_model("models:/churn-tmw/2")

# O código acima funciona, porém seria preciso alterar sempre que um modelo novo fosse colocado em produção
# É possível automatizar isso

# Para isso usa-se a o client do mlflow para acessar sua respectiva api, para consumir algumas informações que o servidor pode entregar
client = mlflow.client.MlflowClient()
versions = max((i.version) for i in client.get_latest_versions("churn-tmw"))

model = mlflow.sklearn.load_model(f"models:/churn-tmw/{versions}")

df = pd.read_csv("model_churn/data/abt.csv", sep=",")

X = df.head()[model.feature_names_in_]

proba = model.predict_proba(X)
print(proba)