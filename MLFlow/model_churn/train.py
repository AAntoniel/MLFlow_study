# %%
import pandas as pd
from sklearn import model_selection
from sklearn import tree
from sklearn import metrics
from sklearn import ensemble

# Neste caso, não será subido um servidor do mlflow, e sim será usada a biblioteca para fazer a integração com o servidor
import mlflow

# Não é preciso alterar nada do raciocínio do código com o mlflow

# A primeira coisa é definir onde está o servidor do mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000/")

# Também é necessário passar qual é o experimento
mlflow.set_experiment(experiment_id='1')

# %%
df = pd.read_csv("model_churn/data/abt.csv", sep=",")

features = df.columns[2:-1]
target = "flag_churn"

X = df[features]
y = df[target]

df.head()
# %%
X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y,
                                                                    test_size=0.2,
                                                                    random_state=42)

print("Taxa de resposta train:", y_train.mean())
print("Taxa de resposta test:", y_test.mean())

# %%

# Registrar o modelo no mlflow
# Se deixar somente assim, ele apenas registra a run, mas não guarda nenhuma informação sobre o modelo
# Por isso é necessário colocar o autolog()
with mlflow.start_run():

    # loga as coisas básicas de um modelo do sklearn
    mlflow.sklearn.autolog()

    # clf = tree.DecisionTreeClassifier(min_samples_leaf=100,
    #                                   min_samples_split=10,
    #                                   random_state=42)

    clf = ensemble.RandomForestClassifier(n_estimators=500,
                                           min_samples_leaf=35,
                                           random_state=42)


    clf.fit(X_train, y_train)

    y_train_predict = clf.predict(X_train)
    y_test_predict = clf.predict(X_test)

    acc_train = metrics.accuracy_score(y_train, y_train_predict)
    acc_test = metrics.accuracy_score(y_test, y_test_predict)

    # Adicionando logs personalizados
    # Adicionando um dict de métricas, que serve para comparar rodadas dos modelos
    mlflow.log_metrics({"acc_train": acc_train, "acc_test": acc_test})

# %%
print("Acurácia train:", acc_train)
print("Acurácia test:", acc_test)
# %%
