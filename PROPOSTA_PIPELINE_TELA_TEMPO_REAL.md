# Proposta: Pipeline de Captura de Tela → Entendimento → Decisão → Ação em Tempo Real

Documento técnico expandido: fases, tarefas, modelos Hugging Face e arquitetura.

**Status do projeto:** Fases 1–10 implementadas. Fase 10: RUN_SCRIPT em sandbox (phase10, run_script_sandbox, parser). Sec. 15 para checklist.

---

## 1. Visão geral do projeto

### 1.1 Objetivo
Gravar a tela do computador em tempo real, representá-la de forma compacta (embeddings), inferir o “estado” da interface, decidir a próxima ação e executá-la automaticamente, com latência da ordem de dezenas de milissegundos até a decisão.

### 1.2 Princípio central
- **Não** enviar vídeo ou frames brutos para LLM de forma contínua.
- **Sim** extrair embeddings visuais, detectar mudança significativa, classificar estado e tomar decisão via FSM ou policy.
- LLM entra apenas como **módulo de planejamento** (quando necessário), recebendo resumo estruturado da tela, não pixels.

### 1.3 Premissas técnicas
- 10–15 FPS de captura são suficientes para análise cognitiva da tela.
- Resolução reduzida (ex.: 1280×720 ou 960×540) para economia de banda e processamento.
- Pipeline assíncrono: captura, embedding, agregação, classificação, decisão e execução em estágios desacoplados.

---

## 2. Arquitetura do pipeline (visão geral)

```
[Screen Capture Thread]     → 10–15 FPS, resolução reduzida, ring buffer
        ↓
[Frame Sampler]             → 2–5 FPS efetivos para o pipeline
        ↓
[Detecção de mudança]       → comparação por embedding (cosine); só segue se mudou
        ↓
[Embedding Extractor GPU]   → SigLIP base ou MobileCLIP (224/384)
        ↓
[Temporal Aggregator]       → buffer + pooling (média ou attention) → 1 vetor/janela
        ↓
[State Classifier]          → MLP ou k-NN/FAISS → estado_id
        ↓
[Decision Engine]           → FSM (estado + evento → ação); ou LLM com resumo
        ↓
[Action Validator]          → (opcional) checar estado/OCR/UI antes de executar
        ↓
[Action Executor]           → pyautogui / Selenium / etc.
```

**Modo agente (Fases 7–10):** além do fluxo acima (FSM + executor), o pipeline pode rodar em **modo agente**: um objetivo inicial (ex.: `--goal "abrir Chrome e pesquisar X"`) é passado uma vez; a cada passo o sistema **observa** a tela (captura + opcional estado/OCR), **monta** um prompt com objetivo + frame (ou resumo) + histórico das últimas ações, envia ao **VLM** (SmolVLM2, FastVLM, Qwen2-VL); o modelo devolve a **próxima ação** (CLICK, TYPE, etc.) ou **DONE**; o **executor** aplica a ação e o ciclo repete até parada (DONE, interrupção do usuário ou max_steps). Opcionalmente (Fase 10) o agente pode executar código gerado por ele (RUN_SCRIPT) em sandbox.

---

## 3. Modelos Hugging Face por tarefa

### 3.1 Embeddings visuais (núcleo do pipeline)

**Uso:** “A tela mudou?” + representação para o classificador de estado.  
**Saída:** vetor (512 ou 768 dimensões) por frame.

| Modelo | ID no Hugging Face | Dimensão | Resolução | Observação |
|--------|--------------------|----------|-----------|------------|
| **SigLIP base** | `google/siglip-base-patch16-224` | 768 | 224×224 | Recomendado como padrão; boa qualidade/custo |
| **SigLIP large** | `google/siglip-large-patch16-384` | 1024 | 384×384 | Maior qualidade; mais VRAM e latência |
| **CLIP ViT base** | `openai/clip-vit-base-patch32` | 512 | 224×224 | Alternativa clássica |
| **MobileCLIP S1** | `apple/MobileCLIP-S1-OpenCLIP` | var. | 224×224 | Mais rápido e leve; prioridade se latência for crítica |
| **MobileCLIP S0** | (coleção Apple MobileCLIP) | var. | 224×224 | Ainda mais leve |

**Recomendação padrão:** `google/siglip-base-patch16-224`.  
**Recomendação low-latency:** `apple/MobileCLIP-S1-OpenCLIP`.

---

### 3.2 OCR / texto na tela (sob demanda)

**Uso:** quando o classificador ou a decisão exigir leitura de texto (ex.: “qual botão?”, “qual mensagem?”).  
**Acionar:** apenas quando estado ou regra indicar necessidade de OCR.

| Modelo | ID no Hugging Face | Uso principal | Observação |
|--------|--------------------|---------------|------------|
| **TrOCR printed** | `microsoft/trocr-base-printed` | OCR de texto impresso em UI | Rápido; ideal para labels e botões |
| **TrOCR handwritten** | `microsoft/trocr-base-handwritten` | Texto manuscrito | Se houver input manuscrito |
| **Donut** | `naver-clova-ix/donut-base` | Document/UI understanding sem OCR explícito | Formulários, telas estruturadas |
| **LightOnOCR** | `lightonai/LightOnOCR-2-1B` ou variantes | OCR leve e rápido, múltiplos idiomas | Alternativa moderna; ver variantes no Hub |

**Recomendação padrão:** `microsoft/trocr-base-printed` para texto em UI.

---

### 3.3 Detecção de elementos de UI (sob demanda)

**Uso:** “onde clicar?”, “quais elementos existem?”.  
**Acionar:** quando a decisão depender de posição de botões, links ou campos.

| Modelo | ID no Hugging Face | Uso principal | Observação |
|--------|--------------------|---------------|------------|
| **YOLOv11 UI** | `macpaw-research/yolov11l-ui-elements-detection` | Botão, link, text area, etc. (estilo macOS) | Screen2AX; 5 tipos de elementos |
| **UI-DETR** | `racineai/UI-DETR-1` | Elementos clicáveis (class-agnostic) | Web e UIs genéricas; WebClick benchmark |
| **Webpage elements** | `OpenDILabCommunity/webpage_element_detection` | Elementos em páginas web | Foco em browser |

**Recomendação padrão:** `racineai/UI-DETR-1` para UIs genéricas; `macpaw-research/yolov11l-ui-elements-detection` para desktop (especialmente macOS).

---

### 3.4 Entendimento multimodal / VLM (sob demanda ou fallback)

**Uso:** “em qual etapa do fluxo o usuário está?”, descrição da tela para o planejador, ou quando o classificador tiver baixa confiança.

| Modelo | ID no Hugging Face | Parâmetros | VRAM aprox. | Observação |
|--------|--------------------|------------|-------------|------------|
| **SmolVLM2 Instruct** | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 2.2B | ~5 GB | Recomendado para tempo real; imagem + vídeo + texto |
| **FastVLM-7B** | `apple/FastVLM-7B` | 7B | maior | Mais rápido que outros 7B; melhor qualidade |
| **ScreenAI** | (paper/datasets no HF; impl. comunidade) | ~5B | - | Especializado em UI e infográficos; verificar checkpoint no Hub |

**Recomendação padrão:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct` como VLM principal; `apple/FastVLM-7B` se houver GPU maior.

---

### 3.5 Modelos para o loop do agente (Fases 7–10)

**Uso:** um único objetivo inicial (ex.: “abrir Chrome e pesquisar X”); o modelo recebe objetivo + frame (ou resumo) + histórico das últimas ações e decide a próxima ação (CLICK, TYPE, etc.) ou DONE. Loop até parada por DONE, usuário ou max_steps. O modelo não emite “FAIL” — sempre tenta outras abordagens; a parada é responsabilidade do sistema (max_steps, anti-loop, usuário).

| Modelo | ID no Hugging Face | Parâmetros | VRAM aprox. | Observação |
|--------|--------------------|------------|-------------|------------|
| **SmolVLM2 Instruct** | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 2.2B | ~5 GB | Mesmo VLM da Fase 5; imagem + prompt longo (objetivo + histórico); adequado para agente |
| **FastVLM-7B** | `apple/FastVLM-7B` | 7B | maior | Melhor raciocínio e seguimento de objetivo; preferir se GPU permitir |
| **Qwen2-VL** | `Qwen/Qwen2-VL-2B-Instruct` ou `Qwen/Qwen2-VL-7B-Instruct` | 2B / 7B | ~5 GB / maior | Multimodal; boa para instruções longas e planejamento passo a passo |
| **Llama 3.2 Vision** | `meta-llama/Llama-3.2-11B-Vision-Instruct` (ou variantes) | 11B | maior | Visão + linguagem; contexto longo para histórico de ações |
| **Phi-3 Vision** | `microsoft/Phi-3-vision-128k-instruct` | ~14B | maior | Contexto muito longo (128k); útil se histórico grande |

**Recomendação padrão para agente (config atual):** `HuggingFaceTB/SmolVLM-500M-Instruct` (mais rápido; carregado ao rodar `run_agent.py`). Ver sec. 3.5.2 para tabela completa. Alternativas: `SmolVLM2-2.2B-Instruct` ou `Qwen2.5-VL-3B-Instruct` (mais capacidade); `Qwen2.5-VL-7B` ou `apple/FastVLM-7B` para máxima capacidade (mais VRAM).

**Auto-construção (Fase 10):** o mesmo VLM pode gerar blocos de código (RUN_SCRIPT); executar em sandbox (ex.: subprocess, diretório restrito). Para “propor alterações no próprio agente” (patch no código), opcionalmente usar um LLM só-texto (ex.: `Qwen/Qwen2-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct`) que recebe diff e descrição; aplicação apenas com aprovação humana.

#### 3.5.1 VLM quantizadas e otimizadas para o agente (tempo real / “Jarvis”)

Para latência e VRAM mínimas no modo agente (e futuramente câmera/óculos), priorizar **VLMs quantizadas** ou **GGUF** compatíveis com llama.cpp/Ollama ou **4-bit via bitsandbytes** no `transformers`. Modelos abaixo fazem sentido para “ver tela (ou câmera) e decidir ação” sem treino específico.

| Modelo | ID / origem no Hugging Face | Formato | VRAM aprox. | Observação |
|--------|-----------------------------|---------|--------------|------------|
| **SmolVLM2 Instruct GGUF** | `ggml-org/SmolVLM2-2.2B-Instruct-GGUF` | Q4_K_M (modelo ~1 GB + mmproj vision ~832 MB) | ~2–3 GB | **Recomendado padrão** para agente; uso com llama.cpp ou Ollama; mesma capacidade que FP16 com menor custo |
| **SmolVLM2 500M / 256M GGUF** | `ggml-org/SmolVLM2-500M-Video-Instruct-GGUF`, `SmolVLM2-256M-Video-Instruct-GGUF` | GGUF (V2) | <2 GB | Máxima leveza; aceita sequência de imagens (vídeo); qualidade menor que 2.2B |
| **Qwen2-VL 2B GGUF** | `tensorblock/Qwen2-VL-2B-GGUF` ou coleção `ggml-org/qwen-2-vl-and-qwen-25-vl` | Q4_K_M (~0.99 GB) | ~2–3 GB | Alternativa ao SmolVLM2; bom para instruções e planejamento; múltiplas quantizações na coleção |
| **LLaVA 1.5 7B 4-bit** | `unsloth/llava-1.5-7b-hf-bnb-4bit` | 4-bit bitsandbytes (HF transformers) | ~4.5 GB | Maior capacidade; integração direta com `transformers` + `bitsandbytes`; sem GGUF |
| **SmolVLM2 FP16 (baseline)** | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | FP16 | ~5 GB | Já usado na Fase 5; fallback se GGUF não for usado |

**Backends:** (1) **GGUF + llama.cpp / Ollama** — melhor para SmolVLM2 e Qwen2-VL quantizados; baixa VRAM e inferência rápida. (2) **transformers + bitsandbytes** — carregar `HuggingFaceTB/SmolVLM2-2.2B-Instruct` ou `llava-hf/llava-1.5-7b-hf` em 4-bit; único processo Python, sem binário externo. Ver Fase 6.3 para config e carregamento.

**Referências para tarefa “tela/UI” (benchmarks e abordagens):** **ScreenSuite** (Hugging Face) — suite de avaliação para agentes em GUI; **ScreenAgent** (arXiv 2402.07945) — VLM para controle de computador (planejar–agir–refletir); **TRISHUL** (training-free) — melhora LVLMs genéricos para compreensão de GUI. Não é obrigatório usar um checkpoint específico desses trabalhos; SmolVLM2/Qwen2-VL quantizados já cobrem “ver tela e decidir ação” de forma genérica; ScreenSuite pode ser usado depois para avaliar o agente.

#### 3.5.2 Modelos pesquisados no Hugging Face (velocidade vs capacidade)

Pesquisa no site do Hugging Face para VLMs adequados a agente em tela (baixa latência, imagem → ação ou texto). O pipeline atual usa **transformers** com imagem + prompt → texto (CLICK x y, TYPE, etc.); modelos com API diferente (ex.: saída direta em coordenadas) exigem adaptação.

| Modelo | ID Hugging Face | Parâmetros | Observação |
|--------|------------------|------------|------------|
| **SmolVLM-500M-Instruct** | `HuggingFaceTB/SmolVLM-500M-Instruct` | 500M | **Padrão atual.** Drop-in (AutoModelForImageTextToText ou Vision2Seq); mais rápido que 2.2B; mesma família SmolVLM. |
| **SmolVLM-256M-Instruct** | `HuggingFaceTB/SmolVLM-256M-Instruct` | 256M | Ainda mais leve e rápido; qualidade menor. |
| **SmolVLM2-2.2B-Instruct** | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 2.2B | Mais capaz que 500M; latência maior. |
| **FastVLM-0.5B** | `apple/FastVLM-0.5B` | ~758M | ~85× TTFT mais rápido em benchmarks; usa `trust_remote_code` e API própria (não drop-in). |
| **PTA (AskUI)** | `AskUI/pta-text-0.1`, `AskUI/PTA-1` | — | Saída em coordenadas/bbox para GUI; API e formato próprios; integração exige adapter. |
| **GUI-Spotlight** | `Bin12345/GUI-Spotlight` | 849k | Muito pequeno; focado em coordenadas para GUI; API diferente. |

**Recomendação:** Para uso imediato com `run_agent.py` e `config/default.yaml`, manter **SmolVLM-500M-Instruct** (ou 256M se priorizar velocidade). Para mais capacidade, usar **SmolVLM2-2.2B-Instruct** ou **Qwen2.5-VL-3B-Instruct**. FastVLM-0.5B e PTA/GUI-Spotlight são opções para evolução futura (adapter de API ou dois níveis: VLM planejador + policy rápida).

---

### 3.6 Resumo de uso dos modelos no pipeline

| Estágio | Modelo(s) | Quando usar |
|---------|-----------|-------------|
| Sempre | Um embedding (SigLIP base ou MobileCLIP) | Todo frame amostrado; “mudou?” + vetor para estado |
| Sob demanda | OCR (TrOCR ou LightOnOCR) | Decisão precisa de texto visível |
| Sob demanda | Detecção de UI (UI-DETR ou YOLOv11 UI) | Decisão precisa de elementos clicáveis/posição |
| Fallback/planejamento | VLM (SmolVLM2 ou FastVLM) | Estado ambíguo ou planejador precisa de descrição textual |
| **Fases 7–10 (modo agente)** | VLM quantizada (SmolVLM2 GGUF, Qwen2-VL GGUF, LLaVA 4-bit) ou FP16 | Objetivo + frame + histórico → próxima ação ou DONE; carregamento via Fase 6.3; RUN_SCRIPT para auto-construção |

---

## 4. Captura da tela (detalhamento)

### 4.1 Opções por plataforma

| Plataforma | Opção recomendada | Alternativa | Observação |
|------------|-------------------|-------------|------------|
| **Windows** | DXGI Desktop Duplication API | MSS (Python), FFmpeg gdigrab | DXGI: menor latência e CPU |
| **Linux** | pipewire (Wayland) / ximagesrc (X11) | FFmpeg | Depende do ambiente gráfico |
| **macOS** | AVFoundation / Quartz Display Services | - | APIs nativas |

### 4.2 Parâmetros sugeridos
- **FPS de captura:** 10–15.
- **Resolução:** 1280×720 ou 960×540 (evitar 4K bruto).
- **Buffer:** circular (ring buffer), ex.: 2–3 segundos.
- **Formato:** RGB ou BGR conforme o pré-processador do modelo.

### 4.3 Tarefas associadas
- [x] Escolher backend de captura (MSS vs DXGI vs outro) conforme OS.
- [x] Implementar ring buffer com tamanho configurável.
- [x] Expor FPS e resolução via configuração.
- [x] Medir latência de captura (alvo: ~5 ms) — Phase1Output.capture_latency_ms + métricas Fase 6.

---

## 5. Pré-processamento

### 5.1 Pipeline
```
Frame bruto → Resize → (Crop dinâmico opcional) → Normalização → Entrada do feature extractor
```

### 5.2 Tarefas
- [x] Resize para tamanho do modelo (224 ou 384).
- [x] Aplicar normalização (média/desvio do modelo; ex. ImageNet).
- [ ] (Opcional) Crop dinâmico por região de interesse.
- [x] Garantir que saída seja tensor no formato esperado pelo encoder (batch, channels, H, W).

---

## 6. Detecção de mudança significativa

### 6.1 Estratégia
- Comparar embedding do frame atual com o do último frame “processado”.
- Métrica: similaridade de cosseno entre vetores.
- Threshold sugerido: 0,96–0,98; se abaixo, considerar “mudou” e seguir no pipeline.

### 6.2 Tarefas
- [x] Manter último embedding processado em memória.
- [x] Calcular cosine similarity (embedding_atual, embedding_anterior).
- [x] Configurar threshold e persistir apenas quando “mudou”.
- [ ] (Opcional) debounce: exigir N frames consecutivos “mudados” para evitar flicker.

---

## 7. Agregação temporal

### 7.1 Objetivo
Transformar janela temporal (ex.: últimos 5 s) em um único vetor para o classificador de estado.

### 7.2 Opções
- **Média:** média dos últimos K embeddings.
- **Attention pooling:** pesos aprendidos ou fixos sobre a janela.
- **GRU leve:** rede recorrente sobre sequência de embeddings (mais complexo).

### 7.3 Tarefas
- [x] Definir tamanho da janela (ex.: 5 s) e taxa de amostragem (ex.: 2 FPS → 10 vetores).
- [x] Implementar buffer circular de embeddings.
- [x] Implementar pooling (média primeiro; depois opcional attention/GRU).
- [x] Expor vetor consolidado para o classificador.

---

## 8. Classificação de estado

### 8.1 Entrada e saída
- **Entrada:** vetor consolidado (ex.: 768-d).
- **Saída:** estado discreto (ex.: `menu_aberto`, `jogo_em_combate`, `campo_login`, `erro_tela`).

### 8.2 Opções de modelo
- **MLP pequeno:** 2–3 camadas; treinado com embeddings rotulados; inferência <2 ms.
- **k-NN ou FAISS:** banco de vetores rotulados; sem treino; fácil adicionar novos estados.

### 8.3 Tarefas
- [x] Definir lista inicial de estados (labels).
- [x] Coletar ou gerar embeddings rotulados por estado.
- [x] Implementar classificador (MLP ou k-NN/FAISS).
- [x] Integrar no pipeline (recebe vetor consolidado; retorna state_id e opcionalmente confiança).
- [x] Definir política para baixa confiança (ex.: acionar VLM ou marcar “desconhecido”).

---

## 9. Motor de decisão

### 9.1 Abordagem recomendada: FSM
- **Estados:** saída do classificador (ex.: state_id).
- **Eventos:** mudança de estado, timer, entrada externa.
- **Transições:** estado + evento → ação (ex.: clicar, digitar, esperar).
- **Vantagem:** latência baixa e comportamento estável.

### 9.2 Uso de LLM (opcional)
- LLM não recebe pixels; recebe resumo estruturado, por exemplo:
```json
{
  "app": "chrome",
  "page": "gmail",
  "unread_emails": 12,
  "popup_detected": false,
  "state_id": "inbox"
}
```
- LLM atua como **planejador:** “dado esse estado, qual o próximo passo?”.
- Tarefas: [x] Definir schema do resumo (state_id, OCR, UI no contexto); [x] Chamar LLM apenas quando FSM/classificador indicar “precisa planejamento” (phase5); [x] Parsear saída em ações concretas (vlm_parser).

### 9.3 Tarefas gerais
- [x] Implementar FSM (tabela de transições ou código explícito) — src/fsm.py, decision_engine.
- [x] Mapear state_id + evento → ação (IDs de ação + parâmetros).
- [x] (Opcional) Módulo critic/validator: validar ação contra estado atual antes de executar — validate_click_inside_ui (phase4).
- [x] Interface com executor (fila de ações) — run_phase3 chama Decision Engine → Executor.

---

## 10. Execução de ações

### 10.1 Opções
- **Windows:** pyautogui, win32api, AutoHotkey.
- **Browser:** Selenium, Playwright.
- **Genérico:** RobotJS (cross-platform).

### 10.2 Tarefas
- [x] Escolher biblioteca por contexto (desktop vs browser) — pyautogui para desktop.
- [x] Implementar executor: recebe ação (tipo + parâmetros) e executa (clique, digitação, etc.) — src/executor.py.
- [x] (Opcional) Action validator: checar estado/OCR/UI antes de executar (ex.: botão ainda visível) — validate_click_inside_ui em run_phase3.
- [x] Medir latência típica por tipo de ação — Fase 6 métricas (estágio execution).

---

## 11. Fases de implementação (expandidas)

### Fase 1 – Captura e embedding
**Objetivo:** captura estável + embedding por frame + detecção de mudança.

| # | Tarefa | Detalhe |
|---|--------|---------|
| 1.1 | Configurar ambiente | Python 3.10+, PyTorch, transformers, biblioteca de captura (MSS ou DXGI) |
| 1.2 | Implementar captura | Thread de captura, FPS e resolução configuráveis, ring buffer |
| 1.3 | Integrar encoder | Carregar `google/siglip-base-patch16-224` (ou MobileCLIP); resize + normalização |
| 1.4 | Pipeline frame → embedding | Frame → pré-processamento → modelo → vetor 768-d (ou 512-d) |
| 1.5 | Detecção de mudança | Cosine similarity com último embedding; threshold configurável; log “mudou/não mudou” |
| 1.6 | Testes e métricas | Medir latência captura + resize + embedding; validar detecção de mudança em cenários reais |

**Status:** [x] Concluído (incl. detecção refinada: multi-escala + pixel por região).  
**Entregável:** script ou módulo que, a partir da tela, produz stream de “mudou” + embedding quando mudou.

---

### Fase 2 – Estado (agregação + classificador)
**Objetivo:** janela temporal → vetor consolidado → estado discreto.

| # | Tarefa | Detalhe |
|---|--------|---------|
| 2.1 | Buffer temporal | Buffer circular de embeddings (ex.: últimos 5 s a 2 FPS = 10 vetores) |
| 2.2 | Pooling | Média (ou attention) sobre a janela → 1 vetor por janela |
| 2.3 | Definir estados | Lista de state_id (ex.: 3–5 estados iniciais) |
| 2.4 | Dados rotulados | Coletar embeddings por estado (captura manual ou script guiado) |
| 2.5 | Classificador | Implementar MLP ou k-NN/FAISS; treinar ou indexar |
| 2.6 | Integração | Agregador → classificador → state_id (+ confiança) |
| 2.7 | Política baixa confiança | Decidir: marcar “desconhecido” ou acionar VLM |

**Status:** [x] Concluído (k-NN, buffer 5 s, pooling média, collect_state_examples.py, unknown_threshold).  
**Entregável:** pipeline que recebe stream de embeddings e emite state_id a cada janela.

---

### Fase 3 – Decisão e ações
**Objetivo:** FSM + executor para automação mínima funcional.

| # | Tarefa | Detalhe |
|---|--------|---------|
| 3.1 | Definir FSM | Estados (state_id), eventos, tabela de transições estado+evento → ação |
| 3.2 | Mapear ações | IDs de ação (ex.: CLICK, TYPE, WAIT) + parâmetros (coord, texto, tempo) |
| 3.3 | Implementar Decision Engine | Dado state_id e evento, retornar ação (ou sequência) |
| 3.4 | Implementar executor | pyautogui (ou Selenium) para CLICK, TYPE, etc. |
| 3.5 | Ligar pipeline | Classificador → Decision Engine → Executor |
| 3.6 | Testes end-to-end | Cenário simples: 2–3 estados, 2–3 ações; validar execução correta |

**Status:** [x] Concluído (FSM com evento "enter", ações CLICK/TYPE/WAIT/NOOP, executor pyautogui com dry_run, run_phase3 integrado).  
**Entregável:** loop fechado: tela → estado → decisão → ação executada.

---

### Fase 4 – OCR e detecção de UI (sob demanda)
**Objetivo:** enriquecer decisão com texto e posição de elementos quando necessário.

| # | Tarefa | Detalhe |
|---|--------|---------|
| 4.1 | Integrar OCR | Carregar `microsoft/trocr-base-printed`; função: região ou full frame → texto |
| 4.2 | Quando chamar OCR | Regra: por estado (ex.: estado “formulário”) ou por decisão (“preciso do texto do botão”) |
| 4.3 | Integrar detecção de UI | Carregar `racineai/UI-DETR-1` (ou YOLOv11 UI); frame → bboxes + tipos |
| 4.4 | Quando chamar detecção | Quando decisão precisar de “onde clicar” ou “elementos visíveis” |
| 4.5 | Resumo estruturado | Montar estrutura (state_id, texto_ocr, elementos_ui) para FSM ou LLM |
| 4.6 | Action validator | Antes de clicar: checar se elemento ainda existe e está visível (opcional) |

**Status:** [x] Concluído (OCR: `src/ocr.py` TrOCR; UI: `src/ui_detection.py` UI-DETR; `src/phase4_pipeline.py` enricher por estado; config `phase4`; integração em `run_phase3.py` com `validate_click_inside_ui` opcional).  
**Entregável:** pipeline que, em certos estados ou decisões, usa OCR e/ou UI detection e alimenta decisão/validação.

---

### Fase 5 – VLM e planejamento (opcional)
**Objetivo:** fallback ou planejamento quando estado for ambíguo ou necessário “raciocínio”.

| # | Tarefa | Detalhe |
|---|--------|---------|
| 5.1 | Integrar VLM | Carregar `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (ou FastVLM-7B) |
| 5.2 | Quando chamar VLM | Ex.: confiança do classificador < threshold; ou estado “precisa_planejamento” |
| 5.3 | Entrada do VLM | Imagem (frame atual ou último “mudou”) + pergunta (ex.: “Qual etapa do fluxo está?”) |
| 5.4 | Parsear saída | Resposta em texto → extrair ação ou próximo estado (template ou LLM secundário) |
| 5.5 | Integrar ao Decision Engine | FSM pode delegar “próximo passo” ao VLM e depois executar ação sugerida |

**Status:** [x] Concluído (`src/vlm.py` SmolVLM2; `src/vlm_parser.py` texto→Action; `src/phase5_pipeline.py` planner; config `phase5`; integração em `run_phase3.py`: quando confidence < threshold ou state in need_planning_states, VLM substitui FSM para ações enter).  
**Entregável:** caminho opcional: estado ambíguo ou pedido de planejamento → VLM → ação sugerida → executor.

---

### Fase 6 – Otimização e produção
**Objetivo:** latência e uso de recursos adequados para uso contínuo.

| # | Tarefa | Detalhe |
|---|--------|---------|
| 6.1 | Exportar encoder para ONNX | SigLIP ou MobileCLIP → ONNX; inferência via ONNX Runtime |
| 6.2 | (Opcional) TensorRT / INT8 | Se GPU NVIDIA; quantização INT8 para encoder |
| 6.3 | Batch fixo | Manter batch size constante (ex.: 1) para evitar realocs |
| 6.4 | Pipeline assíncrono | Threads/filas entre captura, embedding, agregação, classificação, decisão, execução |
| 6.5 | Configuração | Arquivo de config: modelos, thresholds, estados, FSM, FPS, resolução |
| 6.6 | Logs e métricas | Latência por estágio; taxa de “mudou”; erros de execução |

| Status | Item |
|--------|------|
| [x] | 6.1 ONNX — export_encoder_onnx.py; EmbeddingExtractorOnnx em src/embedding.py; phase6.encoder_onnx_path no config; build_phase1 usa ONNX quando path definido |
| [x] | 6.2 TensorRT/INT8 — ONNX Runtime com TensorrtExecutionProvider; phase6.tensorrt (use_tensorrt_ep, trt_fp16, trt_int8, trt_engine_cache_path); EmbeddingExtractorOnnx com backend TensorRT quando encoder_onnx_path + use_tensorrt_ep |
| [x] | 6.3 Batch fixo — uso implícito batch 1 no encoder |
| [x] | 6.4 Pipeline assíncrono — run_phase3 com `phase6.async_pipeline`, fila configurável (queue_maxsize, queue_put_timeout_seconds), thread produtora (phase1) e consumidor (phase2→decisão→execução) |
| [x] | 6.5 Configuração — config/default.yaml (capture, pipeline, embedding, state, phase3, phase4, phase5, phase6) |
| [x] | 6.6 Logs e métricas — src/phase6_metrics.py (PipelineMetrics: capture, embed, aggregate_classify, phase4_enrich, phase5_vlm, execution, full_cycle; taxa mudou; percentis p95/max opcionais; resumo ao encerrar e periódico) |

**Status:** [x] Concluído (métricas, pipeline assíncrono, config, encoder ONNX 6.1, TensorRT/INT8 6.2).  
**Entregável:** pipeline estável, configurável e mensurável, pronto para uso prolongado.

---

### Fase 6.3 – VLM do agente: escolha e carregamento (quantizada / otimizada)

**Objetivo:** definir e carregar a VLM usada no modo agente (Fases 7–10) de forma **quantizada ou otimizada**, para menor VRAM e menor latência (tempo real; futuro uso com câmera/óculos “Jarvis”). Reaproveitar a interface de VLM já existente (Fase 5) quando possível, com backend configurável.

| # | Tarefa | Detalhe |
|---|--------|---------|
| 6.3.1 | Backend da VLM | Suportar (1) **transformers + bitsandbytes**: carregar `HuggingFaceTB/SmolVLM2-2.2B-Instruct` ou `llava-hf/llava-1.5-7b-hf` em 4-bit; (2) **GGUF**: uso de SmolVLM2 ou Qwen2-VL via llama.cpp ou Ollama (modelo + mmproj); config (ex.: `phase7.vlm.backend`: `transformers` \| `ollama` \| `llamacpp`) |
| 6.3.2 | Config phase7.vlm | `model_id` (HF), ou `gguf_path` + `mmproj_path` para GGUF; `quantization`: 4bit, none; `image_max_size` (ex.: 336 ou 384) para reduzir tokens de imagem; opcional: `ollama_model_name` se backend ollama |
| 6.3.3 | Download e cache | Script ou função (ex.: reutilizar/estender `download_model.py`) para baixar e cachear modelo HF ou arquivos GGUF (modelo + mmproj) conforme config; evitar carregar no pipeline de FSM quando modo agente não estiver ativo |
| 6.3.4 | Integração no agente | Ponto único de carregamento da VLM no run_agent (ou modo agente em run_phase3): ler config phase7.vlm, instanciar wrapper (transformers 4-bit ou cliente Ollama/llama.cpp) que expõe `run(prompt, image_rgb) -> str`; compatível com parser de ações (CLICK, TYPE, DONE) da Fase 7 |

**Modelos recomendados:** ver sec. 3.5.1 (SmolVLM2 GGUF Q4_K_M, Qwen2-VL-2B GGUF, LLaVA 1.5 7B 4-bit).  
**Entregável:** config e código para carregar VLM quantizada/otimizada para o agente; Fase 7 usa essa VLM sem duplicar lógica de carregamento.  
**Implementado:** `config/default.yaml` (phase7.vlm), `src/agent_vlm.py` (build_agent_vlm_from_config; backends `transformers` com 4-bit opcional e `ollama`); `src/vlm.py` (VLMPlanner.load_in_4bit).

---

### Fase 7 – Loop do agente (objetivo inicial → controle total)

**Objetivo:** um único comando inicial (ex.: “abrir Chrome e pesquisar X”); o sistema assume controle de mouse e teclado, usa a tela como feedback e roda em loop até parada (DONE, usuário ou max_steps). Reaproveita Fases 1 (captura), 3 (executor), 4 (OCR/UI opcional), 5 (VLM).

| # | Tarefa | Detalhe |
|---|--------|---------|
| 7.1 | Entrada de objetivo | CLI (--goal "…") ou arquivo/pipe; objetivo persiste durante a sessão |
| 7.2 | Loop principal | A cada iteração: capturar frame → (opcional) estado + OCR/UI → montar prompt = objetivo + tela/resumo + histórico → VLM retorna próxima ação ou DONE → executar ação → registrar no histórico → repetir |
| 7.3 | Parser de saída do VLM | Reconhecer ações (CLICK, TYPE, KEY, HOTKEY, WAIT) e DONE; sem FAIL — modelo sempre tenta outras abordagens; parada é do sistema |
| 7.4 | Integração com executor | Reutilizar ActionExecutor (Fase 3); mesmo formato de ações |
| 7.5 | Entrypoint | Novo script (ex.: run_agent.py) ou modo em run_phase3; config phase7 (goal_source, model_id, max_steps, etc.) |
| 7.6 | VLM do agente | Usar VLM carregada conforme Fase 6.3 (quantizada/otimizada); modelo e backend definidos em config phase7.vlm; ver sec. 3.5 e 3.5.1 |

**Modelos:** sec. 3.5 (recomendações gerais) e **3.5.1** (VLMs quantizadas/otimizadas para tempo real: SmolVLM2 GGUF, Qwen2-VL GGUF, LLaVA 1.5 4-bit). Carregamento: Fase 6.3.  
**Entregável:** comando único que inicia o agente; loop observar → decidir → executar até uma condição de parada.  
**Implementado:** `run_agent.py` (--goal, --config, --max-steps, --execute); loop: captura → prompt(objetivo + histórico) → agent_vlm.run → parse_vlm_response (CLICK, TYPE, WAIT, KEY, HOTKEY, NOOP, DONE) → executor; parada por DONE, Ctrl+C ou max_steps. Parser e executor tratam DONE (`src/vlm_parser.py`, `src/executor.py`).

---

### Fase 8 – Histórico e contexto

**Objetivo:** o modelo “enxergar” o que já foi feito e o que a tela mostrou após cada ação, para se corrigir e gerar novas etapas (inclusive não ortodoxas).

| # | Tarefa | Detalhe |
|---|--------|---------|
| 8.1 | Memória de ações | Estrutura (em memória ou log): passo, ação executada (tipo + parâmetros), timestamp; opcional: resumo do frame antes/depois ou estado/OCR |
| 8.2 | Janela no prompt | Incluir no prompt as últimas K ações (ex.: 5–10) + resumo do que a tela mostrava após cada uma |
| 8.3 | Token budget | Truncar ou resumir histórico se o prompt crescer demais; evitar estourar contexto do modelo |

**Entregável:** histórico curto e estruturado enviado ao VLM a cada passo; agente consegue mudar de estratégia com base no que já tentou.  
**Implementado:** `config/default.yaml` (phase8.use_state_in_history); `run_agent.py`: quando ativo, usa Phase 2 (classificador) no frame após cada passo e inclui "Screen after: state_id" no histórico; histórico como 3-tupla (step, descs, state_after); token budget já coberto por history_max_entries e history_max_chars (phase7).

---

### Fase 9 – Parada e segurança

**Objetivo:** loop terminar de forma controlada; não depender do modelo dizer FAIL (ele não desiste). Controle total de mouse/teclado com critérios claros de parada e segurança.

| # | Tarefa | Detalhe |
|---|--------|---------|
| 9.1 | Parada por DONE | Modelo emite DONE → encerrar loop e reportar “tarefa concluída” |
| 9.2 | Parada por usuário | Sempre: Ctrl+C, failsafe (mover mouse para canto com pyautogui), ou botão “parar” se houver UI |
| 9.3 | Limite de passos | Parâmetro (ex.: --max-steps 200); ao atingir, parar e reportar “limite atingido” — evita loop infinito quando a tarefa é impossível ou o modelo está girando |
| 9.4 | Anti-loop (opcional) | Detectar repetição (ex.: mesma ação muitas vezes); parar ou injetar no prompt “você já repetiu isso; tente outra estratégia ou diga DONE” |
| 9.5 | Dry-run / confirmação | Flag para apenas logar ações ou pedir confirmação antes de executar; útil para testar sem controle total |

**Entregável:** critérios de parada bem definidos (DONE + usuário + max_steps + opcional anti-loop); uso seguro do executor no modo agente.  
**Implementado:** DONE, Ctrl+C e max_steps já existiam; `config/default.yaml` (phase9): anti_loop_enabled, anti_loop_window, anti_loop_action (inject | stop), confirm_before_execute; em `run_agent.py`: detecção de mesma assinatura de ação nas últimas N decisões (inject = aviso no prompt; stop = encerra); confirmação "Execute? [y/N]" antes de executar quando confirm_before_execute e não dry_run.

---

### Fase 10 – Auto-construção (opcional)

**Objetivo:** quando o agente “não tem uma função”, estender-se gerando e executando código (RUN_SCRIPT) ou, com aprovação humana, propor alterações no próprio agente.

| # | Tarefa | Detalhe |
|---|--------|---------|
| 10.1 | Ação RUN_SCRIPT | Novo tipo de ação: modelo gera um bloco de código (ex.: Python); sistema salva em arquivo temporário, executa em subprocess/sandbox (diretório restrito, sem rede ou com rede limitada), captura stdout/stderr e repassa ao modelo no próximo passo |
| 10.2 | Sandbox | Executar código gerado com restrições (ex.: timeout, diretório fixo, sem acesso a arquivos sensíveis) |
| 10.3 | Propor alterações no agente (opcional) | Modelo gera um patch (ex.: novo tipo de ação, alteração em run_agent.py); sistema exibe a proposta e só aplica com aprovação do usuário (humano no loop) |
| 10.4 | Modelos | Mesmo VLM para RUN_SCRIPT; opcionalmente LLM só-texto (Qwen2-7B, Llama-3.1-8B) para gerar patches a partir de descrição do problema |

**Entregável:** agente pode executar código gerado por ele mesmo para tarefas que o executor não cobre; opcionalmente propor mudanças no próprio código com aprovação humana.  
**Implementado:** `config/default.yaml` (phase10.enabled, timeout_seconds, sandbox_dir, allow_network); `src/run_script_sandbox.py` (run_script_sandbox: subprocess, timeout, cwd); `src/vlm_parser.py` (RUN_SCRIPT + extração de código entre ```); em `run_agent.py`: quando a primeira ação é RUN_SCRIPT e phase10.enabled, executa em sandbox, captura stdout/stderr e injeta no próximo prompt via {last_script_output}. Proposta de patches no agente (10.3) não implementada.

---

## 12. Latência alvo (resumo)

| Estágio | Alvo | Observação |
|---------|------|------------|
| Captura | ~5 ms | Depende do backend (DXGI vs MSS) |
| Resize + normalização | ~2 ms | CPU ou GPU |
| Embedding (SigLIP base GPU) | ~10–15 ms | Pode reduzir com MobileCLIP ou ONNX |
| Agregação + classificação | <2 ms | MLP ou k-NN |
| **Total até decisão** | **~25–35 ms** | Por ciclo em que “mudou” |
| Execução de ação | variável | pyautogui rápido; Selenium/API maior |

---

## 13. Gargalos e mitigações

| Gargalo | Mitigação |
|---------|------------|
| Transferência CPU → GPU | Manter tensores em GPU quando possível; reduzir cópias |
| VRAM | Modelo menor (MobileCLIP-S1); quantização INT8; um modelo ativo por vez (embedding vs OCR vs VLM) |
| Sincronização de threads | Filas com tamanho limitado; backpressure quando downstream lento |
| Overhead Python | Núcleo de captura e embedding em thread dedicada; considerar C++/Rust só se medição justificar |
| Latência do VLM | Usar apenas sob demanda; SmolVLM2 2.2B primeiro; FastVLM se GPU permitir |

---

## 14. Stack técnica sugerida

- **Linguagem:** Python 3.10+
- **Deep learning:** PyTorch, Hugging Face `transformers`
- **Captura:** MSS (cross-platform) ou DXGI (Windows); opcional: dxcam, mss
- **Embedding:** `google/siglip-base-patch16-224` ou `apple/MobileCLIP-S1-OpenCLIP`
- **OCR:** `microsoft/trocr-base-printed`; opcional: `naver-clova-ix/donut-base`, LightOnOCR
- **UI detection:** `racineai/UI-DETR-1` ou `macpaw-research/yolov11l-ui-elements-detection`
- **VLM (agente / Fases 7–10):** preferir **quantizada**: `ggml-org/SmolVLM2-2.2B-Instruct-GGUF` (Q4_K_M) + llama.cpp/Ollama, ou `unsloth/llava-1.5-7b-hf-bnb-4bit` (transformers); baseline FP16: `HuggingFaceTB/SmolVLM2-2.2B-Instruct` ou `apple/FastVLM-7B` (ver sec. 3.5.1)
- **Automação:** pyautogui (desktop), Selenium ou Playwright (browser)
- **Otimização (opcional):** ONNX Runtime, TensorRT, FAISS (para k-NN)

---

## 15. Checklist geral do projeto

- [x] Ambiente e dependências (Python, PyTorch, transformers, captura)
- [x] Fase 1: Captura + embedding + detecção de mudança
- [x] Fase 2: Agregação temporal + classificador de estado
- [x] Fase 3: FSM + executor + loop fechado
- [x] Fase 4: OCR e detecção de UI sob demanda
- [x] Fase 5 (opcional): VLM para planejamento/fallback
- [x] Fase 6: Otimização (config, logs, métricas, pipeline assíncrono)
- [x] Fase 6.1: encoder em ONNX (export_encoder_onnx.py + EmbeddingExtractorOnnx)
- [x] Fase 6.2: TensorRT/INT8 para encoder (ONNX Runtime + TensorrtExecutionProvider; config phase6.tensorrt)
- [x] Fase 6.3: VLM do agente quantizada/otimizada (config phase7.vlm; backend transformers 4-bit ou Ollama; src/agent_vlm.py, vlm.load_in_4bit)
- [x] Fase 7: Loop do agente (run_agent.py; --goal; VLM por passo; DONE/parada; histórico textual no prompt)
- [x] Fase 8: Histórico e contexto (phase8.use_state_in_history; Screen after: state_id; history_max_entries/chars)
- [x] Fase 9: Parada e segurança (DONE + usuário + max_steps; phase9 anti_loop + confirm_before_execute)
- [x] Fase 10: Auto-construção (RUN_SCRIPT em sandbox; src/run_script_sandbox.py; parser RUN_SCRIPT; phase10 no config)
- [x] Documentação de estados, eventos e ações da FSM — `docs/FSM_ESTADOS_EVENTOS_ACOES.md`
- [x] Testes de latência e estabilidade em uso contínuo — tests/test_latency_stability.py; run_phase3.run_pipeline(config, args) retorna count/metrics; pytest ou python tests/test_latency_stability.py --duration 8

---

*Documento gerado a partir da proposta expandida do pipeline de tela em tempo real. Atualizar IDs dos modelos no Hugging Face conforme novas versões ou fine-tunes específicos.*
