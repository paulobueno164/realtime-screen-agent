# Pipeline: Tela → Entendimento → Decisão → Ação em Tempo Real

Projeto baseado na [PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md](PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md).

## Objetivo

Capturar a tela em tempo real, extrair embeddings visuais, detectar mudança significativa, classificar estado e executar ações automaticamente.

## Estrutura

- `config/default.yaml` – configuração (FPS, resolução, modelo, threshold).
- `src/` – código do pipeline:
  - `capture.py` – captura de tela (MSS + ring buffer + thread).
  - `embedding.py` – extração de embedding com SigLIP (Hugging Face).
  - `change_detection.py` – detecção de mudança: embedding (cosine) + pixel multi-escala e por região (até pequenas mudanças em qualquer área).
  - `phase1_pipeline.py` – orquestração da Fase 1.
  - `config.py` – carregamento da configuração YAML.
- `run_phase1.py` – Fase 1 (captura + embedding + mudança). Padrão: `--duration 0 --verbose`.
- `run_phase2.py` – Fase 1 + Fase 2 (+ estado: state_id + confiança).
- `collect_state_examples.py` – coleta exemplos rotulados para o classificador de estado.
- `src/temporal_aggregator.py` – buffer temporal + pooling (Fase 2).
- `src/state_classifier.py` – classificador k-NN (Fase 2).
- `src/phase2_pipeline.py` – orquestração Fase 2.
- `src/actions.py` – tipos de ação (CLICK, TYPE, WAIT, NOOP).
- `src/fsm.py` – FSM (state_id + evento → ação).
- `src/decision_engine.py` – motor de decisão (FSM).
- `src/executor.py` – executor pyautogui (Fase 3).
- `run_phase3.py` – pipeline Fase 1+2+3 (loop fechado com ações).
- `docs/FSM_ESTADOS_EVENTOS_ACOES.md` – documentação de estados, eventos, ações e transições da FSM.

## Requisitos

- Python 3.10+
- GPU com CUDA (opcional; funciona em CPU com modelo menor).

## Instalação

```bash
cd c:\projetos\video
pip install -r requirements.txt
```

Na primeira execução, o script baixa o modelo `google/siglip-base-patch16-224` do Hugging Face.

## Uso – Fase 1

**Padrão (recomendado):** rodar até Ctrl+C com métricas (sim, pd):

```bash
python run_phase1.py
```

Equivalente a `python run_phase1.py --duration 0 --verbose`. Use `--no-verbose` para desativar métricas.

- Captura a tela (FPS configurável em `config/default.yaml`).
- Extrai embedding e detecção de mudança; imprime `mudou` / `não mudou`, latência, `sim=` e `pd=`.

## Uso – Fase 2 (estado)

Pipeline Fase 1 + agregação temporal + classificador de estado (state_id + confiança + margem):

```bash
python run_phase2.py
```

- Janela temporal com **pooling ponderado** (ex.: `weight_by_recency: exponential` para dar mais peso aos frames recentes).
- **k-NN vetorizado** (escala a muitos exemplos); **margem** = diferença entre 1º e 2º estado; **desempate** por similaridade média.
- **Histerese:** só muda o estado emitido após N predições consecutivas iguais ou tempo mínimo no estado (config: `state.hysteresis`).
- Opção `classify_only_on_change: true` para classificar apenas quando a Fase 1 marcar “mudou”.
- Sem exemplos, estado fica `unknown`. Para treinar: `python collect_state_examples.py` — comandos: **1-5** = gravar estado, **l** = listar por estado, **d** = remover último, **b** = balanceamento, **q** = sair. Dedup opcional (`dedup_min_similarity`) evita gravar exemplos quase duplicados.

## Uso – Fase 3 (decisão e ações)

Loop fechado: tela → estado → FSM → executor (pyautogui).

```bash
python run_phase3.py
```

- Por padrão o executor está em **dry_run** (só loga a ação, não executa). Para executar de verdade: `python run_phase3.py --execute`.
- Ao **mudar de estado** (state_id da Fase 2), a FSM dispara o evento `enter` e retorna a ação configurada para esse estado. Ações: **CLICK** (x, y), **TYPE** (texto), **WAIT** (segundos), **NOOP**.
- Configurar transições em `config/default.yaml` em `phase3.transitions`. Exemplo:
```yaml
phase3:
  executor:
    dry_run: false
  transitions:
    - state: menu
      event: enter
      action: { type: CLICK, x: 100, y: 200 }
    - state: desktop
      event: enter
      action: { type: WAIT, seconds: 0.5 }
```
- Dependência: `pip install pyautogui`.

### Detecção refinada (multi-escala + região)

Por padrão a Fase 1 usa:
- **Embedding:** threshold 0.999 (similaridade de cosseno abaixo disso = mudou).
- **Pixel multi-escala:** escalas 32×32 (global) e 128×128 (detalhe); qualquer escala acima de `pixel_threshold` dispara.
- **Por região:** cada miniatura é dividida em 4×4 regiões; mudança em **qualquer** região conta (cursor em um canto, um caractere, etc.).
- **Métricas:** use `--verbose` para ver `sim=` (similaridade) e `pd=` (pixel diff) e afinar thresholds em `config/default.yaml`.

## Próximas fases (proposta)

- **Fase 3:** FSM + executor de ações (pyautogui) — concluída; ver `run_phase3.py` e `phase3.transitions`.
- **Fase 4:** OCR e detecção de elementos de UI sob demanda.
- **Fase 5:** VLM para planejamento/fallback.
- **Fase 6:** otimização (ONNX, config, logs).

Ver detalhes e checklist em [PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md](PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md).

## Testes de latência e estabilidade

Rode o pipeline por um tempo fixo com métricas ativas e valide amostras/latência/erros (checklist sec. 15 da proposta):

```bash
python tests/test_latency_stability.py --duration 8 --min-samples 3
```

Com pytest: `pip install pytest` e depois `pytest tests/test_latency_stability.py -v` (teste longo: `pytest -m "not slow"` para pular).
