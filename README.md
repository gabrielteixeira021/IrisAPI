# API de Classificação de Íris

Este projeto é uma API simples, desenvolvida com **FastAPI** e **Scikit-learn**, que utiliza um modelo de machine learning para classificar a espécie da flor de íris. O modelo é treinado offline e a API serve como um ponto de acesso para outras aplicações.

## 🚀 Tecnologias

- **Python**
- **FastAPI**: Framework web para construção de APIs.
- **Scikit-learn**: Biblioteca de machine learning (modelo KNN).
- **Uvicorn**: Servidor ASGI para rodar a aplicação.
- **Joblib**: Para salvar e carregar o modelo treinado.

## 📝 Como Usar

### 1. Preparação do Ambiente

Certifique-se de ter o Python instalado. É altamente recomendado usar o **Conda** para gerenciar o ambiente e as dependências:

```bash
conda create -n fastapi-iris python=3.10 -y
conda activate fastapi-iris
pip install scikit-learn pandas fastapi "uvicorn[standard]"
```

### 2. Treinamento do Modelo

O modelo de classificação (KNN) é treinado com o dataset Iris e salvo em um arquivo .pkl.

Execute o script de treinamento:
```bash
python train_model.py
```

isso irá gerar o arquivo 'knn_iris_model.pkl'.

3. Execução da API

Inicie o servidor da API com o Uvicorn:

```Bash
uvicorn main:app --reload
```

A API estará disponível em http://127.0.0.1:8000.

4. Endpoints

A documentação interativa da API está disponível em http://127.0.0.1:8000/docs.

POST /predict

    Descrição: Classifica a espécie da íris com base nos atributos fornecidos.

Corpo da Requisição (JSON):
```JSON
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Resposta (JSON):
``` JSON
{
  "prediction": "setosa",
  "input_data": {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }
}
```