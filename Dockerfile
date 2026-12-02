FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    SIJ_DEVICE=cpu \
    SIJ_PUBLIC_HOST=1 \
    SIJ_DEMO_DIR=/var/data/demo

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check

COPY app.py sij_io.py sij_model.py ./
COPY .streamlit/config.toml .streamlit/config.toml
COPY demo/public/ demo/public/
COPY models/resnet34-imagenet/ models/resnet34-imagenet/
RUN python -c "from pathlib import Path; p=Path('models/resnet34-imagenet'); assert all((p/f'fold{i}.pt').stat().st_size > 1_000_000 for i in range(9)), 'Run git lfs pull before building'" \
    && useradd --create-home --uid 10001 streamlit

USER streamlit
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
