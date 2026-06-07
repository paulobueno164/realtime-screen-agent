# 👁️ Realtime Screen Agent

> Pipeline de **percepção→decisão→ação em tempo real**: captura a tela, entende o que está
> acontecendo com modelos de visão, decide via máquina de estados e executa ações automaticamente.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![SigLIP](https://img.shields.io/badge/SigLIP_(Hugging%20Face)-FFD21E)
![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white)
![OpenCV](https://img.shields.io/badge/Computer_Vision-5C3EE8?logo=opencv&logoColor=white)

**[Português](#-português) · [English](#-english)**

---

## 🇧🇷 Português

### Sobre

Um agente que **olha para a tela como um humano e age sobre ela**. O pipeline foi construído em
fases incrementais: captura → embeddings visuais → detecção de mudança → classificação de estado →
máquina de estados → execução de ações → OCR/VLM. É a base de um agente de automação de UI que não
depende de seletores/DOM — funciona sobre **qualquer** aplicativo, só pela imagem.

### Destaques técnicos

- **Captura de tela de baixa latência** (MSS + ring buffer + thread dedicada).
- **Embeddings visuais com SigLIP** (Hugging Face) para representar o estado da tela.
- **Detecção de mudança híbrida**: similaridade de cosseno do embedding **+** diff de pixels
  multi-escala (32×32 global e 128×128 de detalhe) **+** análise por região 4×4 — pega desde uma
  janela inteira até um único caractere mudando.
- **Classificador de estado k-NN vetorizado** com **pooling temporal ponderado por recência**,
  **margem de confiança** e **histerese** (só troca de estado após N predições consistentes).
- **Motor de decisão por FSM** (estado + evento → ação) com executor `pyautogui` (CLICK/TYPE/WAIT/NOOP)
  e **modo dry-run** por padrão para segurança.
- **Fases avançadas**: OCR e detecção de elementos de UI sob demanda, **VLM** para planejamento/fallback,
  e **export ONNX** do encoder para otimização.
- **Testes de latência e estabilidade** automatizados (pytest).

### Arquitetura (fases)

```
Captura → Embedding (SigLIP) → Detecção de mudança → Agregação temporal
       → Classificador de estado (k-NN) → FSM (decisão) → Executor (ações)
       → [OCR · UI detection · VLM · ONNX]
```

### Stack

Python · PyTorch · SigLIP / Hugging Face · MSS · pyautogui · ONNX · pytest · YAML config.

### Como rodar

```bash
pip install -r requirements.txt
python run_phase1.py     # captura + embedding + detecção de mudança (métricas ao vivo)
python run_phase2.py     # + classificação de estado
python run_phase3.py     # loop fechado: tela → estado → FSM → ação (dry-run)
python run_phase3.py --execute   # executa as ações de verdade
```

Configuração (FPS, resolução, modelo, thresholds, transições da FSM) em `config/default.yaml`.

---

## 🇺🇸 English

### About

An agent that **looks at the screen like a human and acts on it**. The pipeline was built in
incremental phases: capture → visual embeddings → change detection → state classification → finite
state machine → action execution → OCR/VLM. It's the foundation of a UI-automation agent that does
not rely on selectors/DOM — it works on **any** app, purely from the image.

### Technical highlights

- **Low-latency screen capture** (MSS + ring buffer + dedicated thread).
- **Visual embeddings with SigLIP** (Hugging Face) to represent screen state.
- **Hybrid change detection**: embedding cosine similarity **+** multi-scale pixel diff (32×32 global
  and 128×128 detail) **+** 4×4 per-region analysis — catches anything from a full window to a single
  character changing.
- **Vectorized k-NN state classifier** with **recency-weighted temporal pooling**, a **confidence
  margin** and **hysteresis** (only switches state after N consistent predictions).
- **FSM decision engine** (state + event → action) with a `pyautogui` executor (CLICK/TYPE/WAIT/NOOP)
  and a safe **dry-run mode** by default.
- **Advanced phases**: on-demand OCR and UI-element detection, **VLM** for planning/fallback, and
  **ONNX export** of the encoder for optimization.
- **Automated latency & stability tests** (pytest).

### Stack

Python · PyTorch · SigLIP / Hugging Face · MSS · pyautogui · ONNX · pytest · YAML config.

### Getting started

```bash
pip install -r requirements.txt
python run_phase1.py            # capture + embedding + change detection
python run_phase2.py            # + state classification
python run_phase3.py            # closed loop (dry-run)
python run_phase3.py --execute  # actually performs actions
```

---

<sub>Autor / Author: **Paulo Bueno** · [github.com/paulobueno164](https://github.com/paulobueno164)</sub>
