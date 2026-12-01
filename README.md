🍔 Delivery Review Classifier with BERTimbau & FastAPI

[PT] Projeto de Engenharia de IA e Processamento de Linguagem Natural (PLN) que realiza o fine-tuning de um modelo Transformer em português para triagem automatizada de avaliações de delivery, publicado no Hugging Face Hub e exposto via API REST. [EN] AI Engineering and Natural Language Processing (NLP) project featuring the fine-tuning of a Portuguese Transformer model for automated triage of delivery customer reviews, published on Hugging Face Hub and served via REST API.

🇧🇷 Português
📌 Sobre o Projeto
Este projeto aplica técnicas modernas de Engenharia de IA e PLN para classificar automaticamente feedbacks de clientes de delivery e priorizar reclamações críticas. Utilizando a arquitetura BERTimbau (`neuralmind/bert-base-portuguese-cased`), a solução abrange desde o pipeline de treinamento e publicação automatizada no Hugging Face Hub até a disponibilização de um microsserviço de inferência em tempo real com FastAPI.
- Modelo publicado no Hugging Face: `nwor1958/food-delivery-sentiment-bertimbau`

🚀 Funcionalidades e Diferenciais
- Fine-Tuning de Transformer em Português: Especialização do modelo pré-treinado BERTimbau para análise de sentimentos e detecção de urgência em avaliações reais de delivery.
- Pipeline Automatizado de Treinamento: Fluxo estruturado para preparação de dados, tokenização, ajuste fino e versionamento automático no Hugging Face Hub.
- Inferência em Tempo Real via REST API: Serviço backend leve e de alta performance construído com FastAPI, pronto para integração com sistemas de atendimento e triagem.
- Arquitetura Desacoplada: Separação clara entre o pipeline de treinamento (`treinar.py`) e a camada de serviço/inferência (`app.py`), facilitando manutenção e deploy.

📂 Estrutura do Projeto
- `treinar.py`: Pipeline de preparação de dados, tokenização, fine-tuning e publicação automática no Hugging Face Hub.
- `app.py`: API REST em FastAPI que consome o modelo diretamente do Hugging Face para inferência em tempo real.
- `requirements.txt`: Dependências e bibliotecas do projeto.

🛠️ Stack Tecnológica
- Linguagem: Python 3.10+
- Arquitetura de IA / NLP: PyTorch, Hugging Face Transformers (`neuralmind/bert-base-portuguese-cased`), Hugging Face Hub
- API & Backend: FastAPI, Uvicorn, Pydantic
  
**Modelo publicado no Hugging Face:** https://huggingface.co/nwor1958/food-delivery-sentiment-bertimbau

---

🇺🇸 English
📌 About the Project
This project applies modern AI Engineering and NLP techniques to automatically classify delivery customer feedback and prioritize urgent complaints. Leveraging the BERTimbau architecture (`neuralmind/bert-base-portuguese-cased`), the solution covers the entire lifecycle from the fine-tuning and automated Hugging Face Hub publishing pipeline to a real-time inference microservice built with FastAPI.
- Published Model on Hugging Face: `nwor1958/food-delivery-sentiment-bertimbau`

🚀 Key Features & Differentiators
- Portuguese Transformer Fine-Tuning: Domain adaptation of the pre-trained BERTimbau model for sentiment analysis and urgency triage in delivery reviews.
- Automated Training Pipeline: Structured workflow handling data preprocessing, tokenization, fine-tuning, and automated model versioning on Hugging Face Hub.
- Real-Time REST API Inference: Lightweight, high-performance backend service built with FastAPI, ready for seamless integration into customer support workflows.
- Decoupled Architecture: Clean separation of concerns between the training pipeline (`treinar.py`) and the inference service layer (`app.py`), ensuring maintainability and scalability.

📂 Project Structure
- `treinar.py`: Pipeline for data preparation, tokenization, fine-tuning, and automated publishing to Hugging Face Hub.
- `app.py`: FastAPI REST service that loads the model directly from Hugging Face for real-time inference.
- `requirements.txt`: Project dependencies and environment specifications.

🛠️ Tech Stack
- Language: Python 3.10+
- AI / NLP Architecture: PyTorch, Hugging Face Transformers (`neuralmind/bert-base-portuguese-cased`), Hugging Face Hub
- API & Backend: FastAPI, Uvicorn, Pydantic

**Modelo publicado no Hugging Face:** https://huggingface.co/nwor1958/food-delivery-sentiment-bertimbau


