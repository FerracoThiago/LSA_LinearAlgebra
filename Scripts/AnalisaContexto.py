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
def pca1(A, erro=1e-10):
    
    C = np.dot(A.T, A)
    
    # 2. Método da Potência (com as correções do loop)
    n_features = C.shape[0]
    v_atual = np.random.rand(n_features)
    v_atual = v_atual / np.linalg.norm(v_atual)
    
    v_prox = np.dot(C, v_atual)
    v_prox = v_prox / np.linalg.norm(v_prox)
    
    # O loop roda ENQUANTO a diferença for MAIOR que o erro estipulado
    while min(np.linalg.norm(v_atual - v_prox), np.linalg.norm(v_atual + v_prox)) > erro:
        v_atual = v_prox
        v_prox = np.dot(C, v_atual)
        v_prox = v_prox / np.linalg.norm(v_prox)
        
    autovetor = v_prox
    
    # 3. Calculando os "Ingredientes" (Projeção dos dados no autovetor)
    # Equivalente ao: ingredientes = autovetor' * A
    ingredientes = np.dot(A, autovetor)
    
    # 4. Calculando a Matriz M (Reconstrução do PCA 1)
    # Equivalente ao: M = autovetor * ingredientes'
    M = np.outer(ingredientes, autovetor)
    
    # 5. O Maior Autovalor (Quociente de Rayleigh)
    maior_autovalor = np.dot(autovetor.T, np.dot(C, autovetor))
    
    return autovetor, maior_autovalor, M


def extrair_componentes(A, k):
    """
    Roda o PCA múltiplas vezes, aplicando a deflação A = A - M
    diretamente na matriz de textos, conforme a teoria do professor.
    """
    print(f"Extraindo {k} eixos deflacionando a Matriz de dados (Estilo SVD)...")
    autovalores = []
    autovetores = []
    
    # Cópia para não destruir o dataset original na memória
    A_atual = A.copy() 
    
    for i in range(k):
        # Chama a sua função base
        autovetor, autovalor, M = pca1(A_atual)
        
        autovalores.append(autovalor)
        autovetores.append(autovetor)
        
        # A Mágica da Deflação do Professor
        # Subtraímos a matriz M (o contexto recém-descoberto) da base de textos!
        A_atual = A_atual - M
        
    return np.array(autovalores), np.array(autovetores)
# ==========================================
# 2. INICIALIZAÇÃO DO ESPAÇO LATENTE
# ==========================================
def inicializar_motor():
    print("Iniciando Motor de Busca Semântica...")
    print("1. Carregando base de conhecimento...")
    df = pd.read_csv("../Datasets/dataset_final_computacao_cientifica.csv")
    df = df[df['texto'].apply(lambda x: len(str(x).split()) > 100)] #limpeza de textos curtos demais
    df = df.reset_index(drop=True)
    titulos = df['titulo'].values
    categorias = df['categoria'].values
    
    print("2. Construindo o vocabulário base (TF-IDF)...")
    # O strip_accents='unicode' garante que o input do usuário também será limpo
    stopwords_pt = stopwords.words('portuguese')
    stopwords_extra = ['durante', 'após', 'sobre', 'sob', 'desde', 'contra', 'ante','aliás', 'através', 'perante', 'mediante', 'apesar']
    stopwords_pt = list(set(stopwords_pt + stopwords_extra))
    vectorizer = TfidfVectorizer(stop_words=stopwords_pt, max_features=3000, strip_accents='unicode', min_df=2, max_df=0.85)
    dados = vectorizer.fit_transform(df['texto']).toarray() #Ele vai fazer uma matriz de documentos x palavras

    ##########################
    palavras_teste = ['processador', 'hardware', 'chip', 'software', 'smartphone', 
                   'inteligencia', 'artificial', 'algoritmo', 'aplicativo', 
                   'computador', 'internet', 'robo', 'ciberataque', 'nuvem']
    print(f"Vocabulário total: {len(vectorizer.vocabulary_)} palavras\n")
    for palavra in palavras_teste:
        existe = palavra in vectorizer.vocabulary_
        print(f"{'✓' if existe else '✗'} '{palavra}': {'no vocabulário' if existe else 'AUSENTE'}")
    ##########################
    print("3. Centralizando dados e calculando Covariância...")
    A = dados.copy() # Matriz de dados (documentos x palavras)
    C = np.dot(A.T, A) # Matriz de covariancia -> C = A^T * A (palavras x palavras)
    
    print("4. Mapeando o Espaço Latente...")
    componentes = 35
    _, matriz_componentes = extrair_componentes(C, k=componentes)
    
    print("5. Projetando os documentos históricos no novo espaço...")
    # Operação matricial de projeção: Documentos * Matriz de Autovetores Transposta
    documentos_projetados = np.dot(A, matriz_componentes.T)
    
    return vectorizer, matriz_componentes, documentos_projetados, titulos, categorias

# ==========================================
# 3. INTERFACE DE BUSCA (PROJEÇÃO DE INPUT)
# ==========================================
def projetar_e_buscar(texto_input, vectorizer, matriz_componentes, documentos_projetados, titulos, categorias):
    # Transforma o input do usuário usando o MESMO vocabulário do treinamento
    query_tfidf = vectorizer.transform([texto_input]).toarray()
    nomes_das_colunas = vectorizer.get_feature_names_out()
    #################
    # Encontra quais colunas do vetor não estão zeradas
    if np.sum(query_tfidf) == 0:
        print("\n[ALERTA] O seu texto não contém palavras válidas para o modelo.")
        print("Digite uma frase mais longa e com mais substância!")
        return
    
    indices_palavras_ativas = query_tfidf[0].nonzero()[0]
    palavras_reconhecidas = [nomes_das_colunas[i] for i in indices_palavras_ativas]
    
    print("\n[RAIO-X DO VETORIZADOR]")
    print(f"O modelo só conseguiu ler estas palavras: {palavras_reconhecidas}")
    print("==============================================\n")

    
    #################
    
    # Projeta o input no subespaço de dimensão K
    query_projetada = np.dot(query_tfidf, matriz_componentes.T)
    
    # Calcula similaridade geométrica
    similaridades = cosine_similarity(query_projetada, documentos_projetados)[0]
    
    # Retorna os índices dos 3 melhores resultados
    top_3_indices = np.argsort(similaridades)[-3:][::-1]
    
    print("\n--- RESULTADOS DA ANÁLISE ---")
    
    # A categoria "vencedora" será a da matéria mais próxima
    top_k = 7
    top_k_indices = np.argsort(similaridades)[-top_k:][::-1]
    categoria_predita = Counter(categorias[top_k_indices]).most_common(1)[0][0]
    print(f"Categoria analisada para o texto: {categoria_predita.upper()} \n")
    
    #print("Contextos mais próximos encontrados na base:")
    for i, idx in enumerate(top_3_indices):
        print(f" {i+1}º {similaridades[idx]:.2f} - {titulos[idx]} (Origem: {categorias[idx].upper()})")
    print("\n")

def main():
    # Inicializa o motor uma única vez
    vec, V, docs_proj, tits, cats = inicializar_motor()
    print("\nMotor pronto! Bem-vindo ao Identificador de Contextos.")
    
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
                print(f"[ERRO] O arquivo '{caminho_arquivo}' não foi encontrado.")
                
        else:
            print("Opção inválida.")

if __name__ == "__main__":
    main()