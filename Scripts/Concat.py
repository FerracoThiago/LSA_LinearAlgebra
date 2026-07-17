import os
import pandas as pd

# Define o teto máximo de matérias que queremos por categoria no dataset final
LIMITE_POR_CATEGORIA = 250

def unificar_e_padronizar_csvs():
    print("=== Iniciando a Unificação e Balanceamento dos Datasets ===")
    
    # 1. Carregar e tratar o dataset antigo
    arquivo_antigo = "Historico_de_materias.csv"
 
    
    if os.path.exists(arquivo_antigo):
        print(f"Carregando dataset antigo gigante: {arquivo_antigo}")
        df_antigo = pd.read_csv(arquivo_antigo)
        
        # Selecionamos apenas as colunas úteis e que têm equivalência
        df_antigo_filtrado = df_antigo[['titulo', 'conteudo_noticia', 'assunto', 'url_noticia']].copy()
        df_antigo_filtrado.columns = ['titulo', 'texto', 'categoria', 'url']
    else:
        print(f"[Aviso] Arquivo antigo '{arquivo_antigo}' não encontrado.")
        df_antigo_filtrado = pd.DataFrame(columns=['titulo', 'texto', 'categoria', 'url'])

    # 2. Lista de arquivos novos e misturados que você gerou
    arquivos_novos = [
        "dataset_expansao_topicos1.csv",
        "dataset_expansao_topicos.csv",
        "dataset_expansao_topicos2.csv",
        "dataset_expansao_topicos_TENCOLOGIA.csv",
        "dataset_expansao_topicos_SAUDE.csv",
        "dataset_expansao_topicos_CIENCIA.csv",
        "dataset_expansao_topicos_CIENCIA2.csv",
        "dataset_expansao_topicos_EDUeAGRO.csv",
        "dataset_expansao_topicos_SAUDE2.csv"
    ]
    
    lista_dfs = [df_antigo_filtrado]
    
    for arquivo in arquivos_novos:
        if os.path.exists(arquivo):
            print(f"Carregando dataset novo/misturado: {arquivo}")
            df_novo = pd.read_csv(arquivo)
            df_novo = df_novo[['titulo', 'texto', 'categoria', 'url']]
            lista_dfs.append(df_novo)
        else:
            print(f"[Erro] Arquivo novo '{arquivo}' não encontrado. Pulando...")

    # 3. Concatena todo mundo em um blocão bruto na memória
    df_bruto = pd.concat(lista_dfs, ignore_index=True)
    
    # Limpezas básicas de segurança (remover nulos, duplicados e padronizar escrita)
    df_bruto.dropna(subset=['texto', 'categoria'], inplace=True)
    df_bruto['categoria'] = df_bruto['categoria'].str.lower().str.strip()
    df_bruto.drop_duplicates(subset=['texto'], inplace=True)
    df_bruto.drop_duplicates(subset=['url'], inplace=True)
    
    # 4. O Coração da Solução: Limitação e Amostragem Balanceada
    print(f"\n=== Balanceando os dados (Teto máximo: {LIMITE_POR_CATEGORIA} por categoria) ===")
    
    dfs_balanceados = []
    # Agrupa por categoria para tratar cada uma isoladamente
    for cat, sub_df in df_bruto.groupby('categoria'):
        total_disponivel = sub_df.shape[0]
        
        if total_disponivel > LIMITE_POR_CATEGORIA:
            # Se estourou a cota, faz um sorteio aleatório sem repetição das 250 linhas
            print(f"   -> Categoria '{cat}': Reduzindo de {total_disponivel} para {LIMITE_POR_CATEGORIA} (Aostragem aleatória)")
            sub_df_limitado = sub_df.sample(n=LIMITE_POR_CATEGORIA, random_state=42) # random_state garante o mesmo sorteio se rodar de novo
        else:
            print(f"   -> Categoria '{cat}': Mantendo todas as {total_disponivel} matérias disponíveis")
            sub_df_limitado = sub_df
            
        dfs_balanceados.append(sub_df_limitado)
        
    # Junta as partes já podadas e equilibradas
    df_final = pd.concat(dfs_balanceados, ignore_index=True)
    
    # Embaralha o dataset final para que os blocos de categorias não fiquem colados
    df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)

    # 5. Salva a base perfeitamente lapidada
    arquivo_saida = "dataset_final_computacao_cientifica.csv"
    df_final.to_csv(arquivo_saida, index=False, encoding="utf-8")
    
    print(f"\n Unificação e balanceamento concluídos com sucesso!")
    print(f"Arquivo gerado prontinho para o PCA: '{arquivo_saida}'")
    print(f"Total geral de matérias na base: {df_final.shape[0]}")
    
    # Mostra a contagem real final por categoria para conferência
    print("\nDistribuição final das categorias:")
    print(df_final['categoria'].value_counts())

if __name__ == "__main__":
    unificar_e_padronizar_csvs()