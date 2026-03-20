## Visão Geral
Este projeto implementa um agente de Inteligência Artificial para WhatsApp Business focado na automação do atendimento ao cliente. Utilizando a arquitetura RAG, o sistema consulta documentos internos da empresa para fornecer respostas precisas, mitigando o tempo gasto pela equipe com dúvidas recorrentes.

## O Problema
O atendimento digital via WhatsApp frequentemente consome horas de trabalho dos funcionários com perguntas repetitivas. Isso gera um gargalo operacional, aumentando o tempo de resposta on-line e desviando o foco da equipe de vendas do atendimento presencial.

## Impacto no Negócio
A implementação desta solução gera os seguintes resultados diretos para a operação:
* **Otimização de custo e tempo:** Direcionado para o empreendedor através da melhora expressiva no atendimento, tanto no ambiente on-line quanto no presencial.
* **Aumento na conversão presencial:** Com o atendimento on-line feita pela IA, a atenção dos funcionários fica 100% direcionada ao cliente físico.
* **Fidelidade dos leads:** Garantida por conta do atendimento imediato e da extrema agilidade nas respostas, eliminando frustrações com tempo de espera.

## Arquitetura e Fluxo de Dados

O fluxo de processamento das mensagens ocorre da seguinte forma:
1. Utiliza uma API (WAHA) para capturar as mensagens do WhatsApp em tempo real e enviá-las para uma API Flask, que serve como porta de entrada do backend.
2. Depois de processar a mensagem, o orquestrador de IA é acionado (LangChain).
3. O LangChain utiliza a ferramenta HuggingFace para transformar a mensagem em vetores e faz uma busca no banco de dados vetorial (ChromaDB). 
4. Por fim, os dados recuperados da empresa (estoque, preço, etc.) são enviados junto com a pergunta ao LLM, que gera a resposta sem alucinações, respondendo ao cliente.

## Vantagens Técnicas
* **Zero alucinação:** Respostas geradas estritamente com base no banco de dados interno da empresa.
* **Atendimento 24h:** Suporte automatizado em tempo integral, garantindo atendimento mesmo com a loja física fechada.
* **Infraestrutura via Docker:** Toda a arquitetura (WAHA, Flask, LangChain e ChromaDB) foi conteinerizada utilizando Docker. Isso faz com que o projeto possa ser replicado facilmente em qualquer máquina, além de garantir que manutenções e atualizações sejam implementadas sem problemas.

## Tecnologias Utilizadas
* Python (Flask, LangChain)
* WAHA (WhatsApp HTTP API)
* ChromaDB (Base de dados vetoriais)
* HuggingFace (Embeddings)
* LLM (GPT-OSS)
* Docker & Docker Compose

## Como Executar o Projeto

1. Clone o repositório:
   ```bash
   git clone [https://github.com/luc916/nome-do-repositorio.git](https://github.com/luc916/nome-do-repositorio.git)

2. Crie um arquivo .env na raiz do projeto e configure suas variáveis de ambiente (como a chave da API do LLM).

3. Insira os arquivos de contexto da empresa (PDFs, CSVs) no diretório /data.

4. Construa e inicie os containers:
    Bash
    docker-compose up -d
