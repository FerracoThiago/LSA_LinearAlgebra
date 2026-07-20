import numpy as np
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
import nltk
from collections import Counter

nltk.download('stopwords')


# Função que retorna o PCA = autovetor, autovalor, matriz M (melhor matriz com 1 pincel)
def pca1(C, erro=1e-10):
    
    n_features = C.shape[0]
    v_atual = np.random.rand(n_features)    # CHUTE V_0
    v_atual = v_atual / np.linalg.norm(v_atual) 
    
    v_prox = np.dot(C, v_atual) # V_1
    v_prox = v_prox / np.linalg.norm(v_prox)
    
    # Looping enquanto V_K for menor que V_K+1 -> Convergência do autovetor
    while min(np.linalg.norm(v_atual - v_prox), np.linalg.norm(v_atual + v_prox)) > erro:
        v_atual = v_prox
        v_prox = np.dot(C, v_atual)
        v_prox = v_prox / np.linalg.norm(v_prox)
        
    autovetor = v_prox  # Autovetor vai ser o vetor final que convergiu
    
    # Calculando os Ingredientes
    ingredientes = np.dot(C, autovetor)
    
    # Calculando a Matriz M 
    M = np.outer(ingredientes, autovetor)
    
    # O Maior Autovalor = autovetor^T * C * autovetor
    maior_autovalor = np.dot(autovetor.T, np.dot(C, autovetor))
    
    return autovetor, maior_autovalor, M


def extrair_componentes(A, k):

    C = np.dot(A.T, A)

    autovalores = []
    autovetores = []
    
    # Copia para não alterar a matriz original
    C_atual = C.copy() 
    
    for i in range(k):
        # Chama o PCA1
        autovetor, autovalor, M = pca1(C_atual)
        
        autovalores.append(autovalor)
        autovetores.append(autovetor)
        
        # Tira a matriz do PCA1 da matriz original para o próximo loop
        C_atual = C_atual - M
        
    return np.array(autovalores), np.array(autovetores)

def criaEspacoVetorial():

    print("Carregando o dataset")
    df = pd.read_csv("../Datasets/dataset_final.csv")
    df = df[df['texto'].apply(lambda x: len(str(x).split()) > 100)] #limpeza de textos curtos demais
    df = df.reset_index(drop=True)
    titulos = df['titulo'].values
    categorias = df['categoria'].values
    
    print("Construindo o vocabulário")

    # O strip_accents='unicode' garante que o input do usuário também será limpo
    stopwords_pt = stopwords.words('portuguese')
    stopwords_extra = ['durante', 'após', 'sobre', 'sob', 'desde', 'contra', 'ante','aliás', 'através', 'perante', 'mediante', 'apesar']
    stopwords_pt = list(set(stopwords_pt + stopwords_extra))
    vectorizer = TfidfVectorizer(stop_words=stopwords_pt, max_features=3000, strip_accents='unicode', min_df=2, max_df=0.85)
    dados = vectorizer.fit_transform(df['texto']).toarray() #Ele vai fazer uma matriz de documentos x palavras

    A = dados.copy() # Matriz de dados (documentos x palavras)
    
    print("Calculando os componentes")
    componentes = 35
    _, matriz_componentes = extrair_componentes(A, k=componentes)
    
    print("Projetando os documentos no novo espaço...")
    # projeta os documentos no novo espaço
    documentos_projetados = np.dot(A, matriz_componentes.T)
    
    return vectorizer, matriz_componentes, documentos_projetados, titulos, categorias

# Função para projetar um novo documento no espaço vetorial
def projetar_e_buscar(texto_input, vectorizer, matriz_componentes, documentos_projetados, titulos, categorias):
    # Transforma o input do usuário usando o MESMO vocabulário
    query_tfidf = vectorizer.transform([texto_input]).toarray()
    
    # Projeta o input no subespaço de dimensão K
    query_projetada = np.dot(query_tfidf, matriz_componentes.T)
    
    # Calcula similaridade geométrica
    similaridades = cosine_similarity(query_projetada, documentos_projetados)[0]
    
    # Retorna os índices dos 3 melhores resultados
    top_3_indices = np.argsort(similaridades)[-3:][::-1]
    
    print("\nRESULTADOS DA ANÁLISE")
    
    # A categoria "vencedora" será a da matéria mais próxima
    top_k = 7
    top_k_indices = np.argsort(similaridades)[-top_k:][::-1]
    categoria_predita = Counter(categorias[top_k_indices]).most_common(1)[0][0]
    print(f"Categoria analisada para o texto: {categoria_predita.upper()} \n") # Printa a categoria esperada para o texto
    
    #printa os 3 resultados mais próximos
    print("\nTop 3 resultados mais próximos:\n")
    for i, idx in enumerate(top_3_indices):
        print(f" {i+1}º {similaridades[idx]:.2f} - {titulos[idx]} (Origem: {categorias[idx].upper()})")
    print("\n")

def main():
    # Cria o espaço vetorial e projeta os documentos
    vec, V, docs_proj, tits, cats = criaEspacoVetorial()
    print("\nEspaço vetorial criado")
    
    while True:
        print("\nEscolha uma opção:")
        print("1 - Digitar uma frase")
        print("2 - Analisar um arquivo .txt")
        print("0 - Sair")
        
        escolha = input("Opção: ").strip()
        
        if escolha == '0':
            break
            
        elif escolha == '1':
            frase = input("\nDigite uma frase para análise: ").strip()
            if frase:
                projetar_e_buscar(frase, vec, V, docs_proj, tits, cats)
                
        elif escolha == '2':
            caminho_arquivo = input("\nDigite o caminho/nome do arquivo .txt: ").strip()
            # Tratamento de caminhos de arquivos para evitar erros de leitura
            if os.path.exists(caminho_arquivo):
                try:
                    with open(caminho_arquivo, "r", encoding="utf-8") as f:
                        texto_arquivo = f.read()
                    print(f"\nArquivo lido com sucesso ({len(texto_arquivo)} caracteres).")
                    projetar_e_buscar(texto_arquivo, vec, V, docs_proj, tits, cats)
                except Exception as e:
                    print(f"Erro ao ler o arquivo: {e}")
            else:
                print(f"O arquivo '{caminho_arquivo}' não foi encontrado.")
                
        else:
            print("Opção inválida.")

if __name__ == "__main__":
    main()