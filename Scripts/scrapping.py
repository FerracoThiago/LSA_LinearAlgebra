import json
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup

# Parâmetros de busca histórica (Adaptado do Script em R)
DATA_INICIO = "20260101"        # Formato: aaaammdd
DATA_FIM = "20260630"           # Pegando dados históricos consolidados
MAX_NOTICIAS_POR_DIA = 8       # Evita baixar dados repetidos do mesmo dia

# Mapeamento de contextos, URLs e filtros (Extraído e adaptado do df_assuntos do R)
CATEGORIAS = {
    # As suas adaptações
    "agro": {"url": "g1.globo.com/economia/agronegocios/", "padrao": "/economia/agronegocios/"},
    
}

def consultar_web_archive(url_alvo):
    """Consulta a API CDX do Web Archive para obter o histórico de salvamentos da página."""
    api_url = (
        f"http://web.archive.org/cdx/search/cdx?url={url_alvo}"
        f"&output=txt&from={DATA_INICIO}&to={DATA_FIM}"
        f"&fl=timestamp,original&collapse=timestamp:08" # Uma captura por dia (MMDD)
    )
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    
    try:
        response = requests.get(api_url, headers=headers, timeout=30)
        if response.status_code == 200 and response.text.strip():
            linhas = response.text.strip().split("\n")
            urls_salvas = []
            for linha in linhas:
                partes = linha.split(" ")
                if len(partes) >= 2:
                    timestamp, url_original = partes[0], partes[1]
                    # Reconstrói a URL apontando para o cache do Web Archive
                    url_archive = f"https://web.archive.org/web/{timestamp}/{url_original}"
                    urls_salvas.append(url_archive)
            return urls_salvas
    except Exception as e:
        print(f"Erro ao consultar Web Archive para {url_alvo}: {e}")
    return []

def extrair_links_noticias(url_portal_salvo, padrao_filtro):
    """Varre a página do portal salva no Archive e extrai os links das notícias."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    links_noticias = []
    try:
        response = requests.get(url_portal_salvo, headers=headers, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            for tag_a in soup.find_all('a', href=True):
                href = tag_a['href']
                # Filtra links que batem com o padrão da editoria (esportes, política, etc)
                if padrao_filtro in href:
                    # Limpa o prefixo do Web Archive se ele vier duplicado no href
                    if "web.archive.org/web/" in href:
                        # Extrai a URL real da notícia cortando o prefixo do archive
                        partes_url = href.split("/http")
                        if len(partes_url) > 1:
                            href = "http" + partes_url[1]
                    links_noticias.append(href)
    except Exception:
        pass # Ignora falhas pontuais de carregamento do Archive
    return list(set(links_noticias)) # Remove duplicados imediatos

def extrair_conteudo(url_noticia):
    """Acessa a notícia real e extrai Título e Conteúdo usando os seletores dinâmicos (Ponto 5 do R)."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    try:
        response = requests.get(url_noticia, headers=headers, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Lógica dos Seletores CSS Dinâmicos (.html tradicional vs .ghtml moderno)
            if ".ghtml" in url_noticia:
                css_titulo = '.content-head__title'
                css_conteudo = '.content-text__container'
            else:
                css_titulo = '.entry-title'
                css_conteudo = '#materia-letra p'
                
            titulo_tag = soup.select_one(css_titulo)
            paragrafos = soup.select(css_conteudo)
            
            # Fallback caso os layouts antigos da Globo quebrem os seletores padrão
            if not paragrafos:
                paragrafos = soup.find_all('p')
            if not titulo_tag:
                titulo_tag = soup.find('h1')
                
            if titulo_tag and paragrafos:
                titulo = titulo_tag.get_text().strip()
                conteudo = " ".join([p.get_text().strip() for p in paragrafos])
                return titulo, conteudo
    except Exception:
        pass
    return None, None

def main():
    dataset_final = []
    print("=== Iniciando Scraper Híbrido Avançado (Python + Lógica R) ===")
    
    for categoria, info in CATEGORIAS.items():
        print(f"\n>> Identificando histórico no Web Archive para: {categoria.upper()}")
        paginas_salvas = consultar_web_archive(info["url"])
        print(f"Foram encontrados {len(paginas_salvas)} dias arquivados para esta categoria.")
        
        # Limitando a amostragem de dias para o projeto não ficar massivo (ex: primeiras 15 capturas)
        for url_dia in paginas_salvas[:45]: 
            links_noticias = extrair_links_noticias(url_dia, info["padrao"])
            
            contagem_dia = 0
            for link in links_noticias:
                if contagem_dia >= MAX_NOTICIAS_POR_DIA:
                    break
                    
                # Se o link coletado não começar com http (links relativos), corrige
                if not link.startswith("http"):
                    link = "https://" + info["url"].split("/")[0] + link

                titulo, conteudo = extrair_conteudo(link)
                
                if titulo and conteudo and len(conteudo) > 400:
                    dataset_final.append({
                        "titulo": titulo,
                        "texto": conteudo,
                        "categoria": categoria,
                        "url": link
                    })
                    contagem_dia += 1
                    print(f"   [Sucesso] {categoria.upper()} -> {titulo[:40]}...")
                    time.sleep(0.05) # Pausa amigável de requisições

    # Salva o arquivo JSON final unificado
    with open("dataset_multitopicos_historico.json", "w", encoding="utf-8") as f:
        json.dump(dataset_final, f, ensure_ascii=False, indent=4)
        
    print(f"\n Pipeline concluído! {len(dataset_final)} matérias históricas salvas com sucesso.")
    df = pd.DataFrame(dataset_final)
    
    nome_arquivo_csv = "dataset_expansao_topicos.csv"
    df.to_csv(nome_arquivo_csv, index=False, encoding="utf-8")

if __name__ == "__main__":
    main()