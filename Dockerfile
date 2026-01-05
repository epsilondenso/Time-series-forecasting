FROM tensorflow/tensorflow:2.15.0

RUN apt-get update && apt-get install -y \
    texlive-full \
    latexmk \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /work