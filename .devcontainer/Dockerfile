FROM debian:bookworm-slim

# Evitar prompts
ENV DEBIAN_FRONTEND=noninteractive

# Instalar LaTeX
RUN apt-get update && apt-get install -y \
    texlive-full \
    ghostscript \
 && apt-get clean && rm -rf /var/lib/apt/lists/*

# Crear usuario no root (opcional pero recomendado para VS Code)
RUN useradd -ms /bin/bash vscode
USER vscode
WORKDIR /wor
