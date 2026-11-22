# Hugging Face Space (Docker): chat only, guest mode, no Lab.
# Built from the folder scripts/build_space.py makes; see deploy/space/HOW_TO.md.
FROM python:3.14-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY --chown=user . .

USER user
# Guest mode: no settings routes, the fly's memory can't be changed, messages are rate limited.
# No Lab: one experiment would hold the free CPU for minutes. Memory lives in the container and
# is reset to the starter fly on every restart.
ENV FLYBRAIN_GUEST=1 \
    FLYBRAIN_NO_LAB=1 \
    FLYBRAIN_VAULT=/home/user/vault \
    FLYBRAIN_SETTINGS=/home/user/no-settings.json \
    FLYBRAIN_TRANSLATOR=openai \
    PYTHONUNBUFFERED=1

EXPOSE 7860
CMD ["python", "-m", "uvicorn", "flybrain.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
