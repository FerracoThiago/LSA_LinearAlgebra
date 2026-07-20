import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords')

# Metodo da Potência para encontrar o maior autovalor e autovetor
def metodo_da_potencia(A, num_iteracoes=1000, erro=1e-6):
    n = A.shape[0]  # Pega a quantidade de linhas da matriz A
    v = np.random.rand(n)   # Cria um vetor de tamanho n com valores aleatórios entre 0 e 1
    v = v / np.linalg.norm(v)   # Normaliza o vetor para ter norma 1
    autovalor_antigo = 0
    
    for i in range(num_iteracoes):          #LOOPING do metodo da potência
        Av = np.dot(A, v)   # Av = A * v
        autovalor = np.dot(v, Av)   # Autovalor = v^T * Av | v^T * (A*v) = v^T * (lambda*v)
        v = Av / np.linalg.norm(Av)     
        if np.abs(autovalor - autovalor_antigo) < erro: #Se a diferença for menor que o erro 
            break                                       #É porque ele convergiu e sai do loop
        autovalor_antigo = autovalor
    return autovalor, v #Retorna o maior autovalor e o autovetor v associado

def extrai_Componentes(A, k):   # Retorna matriz de autovalores e autovetores

    print(f"Extraindo os {k} principais eixos de contexto...")
    autovalores = []
    autovetores = []
    A_atual = A.copy()
    
    for i in range(k):
        val, vec = metodo_da_potencia(A_atual)
        autovalores.append(val)
        autovetores.append(vec)
        # Subtrai o maior autovalor e autovetor encontrados da matriz original
        A_atual = A_atual - val * np.outer(vec, vec) # A = A - lambda * (vec * vec^T)
        
    return np.array(autovalores), np.array(autovetores)


def exportar_para_gephi():
    print("Carregando o dataset")
    df = pd.read_csv("../Datasets/dataset_final.csv")
    
    # Prepara a Tabela de NÓS para o Gephi
    print("Gerando tabela de Nós...")
    nos = pd.DataFrame({
        'Id': df.index,
        'Label': df['titulo'].apply(lambda x: x[:40] + "..." if len(x) > 40 else x), # Título encurtado
        'Categoria': df['categoria'].str.upper()
    })
    nos.to_csv("../Datasets/gephi_nos.csv", index=False, encoding="utf-8")
    
    # Processo de TF-IDF e redução de dimensionalidade
    print("Vetorizando textos e montando a matriz...")
    stopwords_pt = stopwords.words('portuguese')
    vectorizer = TfidfVectorizer(stop_words=stopwords_pt, max_features=2500, strip_accents='unicode')
    X_tfidf = vectorizer.fit_transform(df['texto']).toarray()
    
    medias = np.mean(X_tfidf, axis=0)
    X_centrado = X_tfidf - medias
    
    print("Calculando a Matriz de Covariância")
    C = np.dot(X_centrado.T, X_centrado) / (X_centrado.shape[0] - 1)
    
    # Extrai os componentes
    k_contextos = 20
    _, V_k = extrai_Componentes(C, k=k_contextos)
    
    print("Projetando os documentos no novo espaço vetorial")
    documentos_projetados = np.dot(X_centrado, V_k.T)
    
    # Calcula a proximidade geométrica entre todos os documentos
    matriz_similaridade = cosine_similarity(documentos_projetados)  #Calculamos a similaridade
    
    # Prepara a Tabela de ARESTAS para o Gephi
    arestas = []
    num_docs = matriz_similaridade.shape[0]
    
    # limita a similaridade mínima para criar uma aresta
    LIMITE_SIMILARIDADE = 0.7
    
    # Varre a metade superior da matriz para não criar conexões duplicadas (A-B e B-A)
    for i in range(num_docs):
        for j in range(i + 1, num_docs):
            peso = matriz_similaridade[i, j]
            if peso >= LIMITE_SIMILARIDADE:
                arestas.append({
                    'Source': i,
                    'Target': j,
                    'Type': 'Undirected',
                    'Weight': round(peso, 4)
                })
                
    df_arestas = pd.DataFrame(arestas)
    df_arestas.to_csv("../Datasets/gephi_arestas.csv", index=False, encoding="utf-8")
    
    print(f"\nExportação concluída.")
    print(f"Arquivo de Nós: 'gephi_nos.csv' ({len(nos)} nós)")
    print(f"Arquivo de Arestas: 'gephi_arestas.csv' ({len(df_arestas)} conexões)")

if __name__ == "__main__":
    exportar_para_gephi()