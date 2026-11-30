# Imagem do app (Streamlit). Só o necessário para rodar: sem testes, docs nem scripts.
# O banco e o provedor de modelos ficam fora; veja o serviço "app" no docker-compose.yml.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Raiz do projeto: o .streamlit/config.toml e o alembic.ini são lidos a partir daqui.
WORKDIR /app

# Instala primeiro o pacote (camada que muda menos que o resto).
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY alembic.ini ./
COPY alembic ./alembic
COPY .streamlit ./.streamlit

EXPOSE 8501

# Aplica as migrações (idempotente) e sobe o app.
CMD ["sh", "-c", "alembic upgrade head && exec streamlit run src/lma/ui/app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true"]
