# Documentação: Estados, Eventos e Ações da FSM

Documentação da máquina de estados (FSM) do pipeline, integrada às Fases 1–6.  
Referência: `PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md` (sec. 9, Fase 3).

---

## 1. Visão geral

O pipeline classifica a tela em um **estado** (Fase 2). Quando o estado muda, o **motor de decisão** (Fase 3) usa uma FSM para obter **ações** associadas aos eventos **enter** (entrada no estado) e **leave** (saída do estado). Essas ações são executadas pelo **executor** (pyautogui). Opcionalmente, a Fase 5 (VLM) pode substituir as ações de **enter** quando o estado for ambíguo ou estiver em `need_planning_states`.

```
[Classificador estado] → state_id
        ↓
[Mudança de estado?] → evento "leave" (estado antigo) + evento "enter" (estado novo)
        ↓
[FSM / VLM] → List[Action]
        ↓
[Executor] → pyautogui (CLICK, TYPE, etc.)
```

---

## 2. Estados

### 2.1 Onde são definidos

- **Config:** `config/default.yaml` → seção `state`:
  - **`state.state_ids`**: lista de identificadores de estado. Ex.: `["unknown", "desktop", "browser", "menu"]`.
  - **`state.classifier.examples_path`**: diretório com exemplos (embeddings rotulados) para o classificador k-NN (ex.: `data/state_examples`).

- **Código:** o classificador (Fase 2) emite um `state_id` por amostra. Os IDs devem pertencer a `state_ids`; caso contrário, o motor pode não ter transição configurada (e o `build_decision_engine_from_config` emite aviso para transições cujo `state` não está em `state_ids`).

### 2.2 Como adicionar ou treinar estados

1. **Incluir o ID em `state.state_ids`** no config.
2. **Coletar exemplos:** rodar `python collect_state_examples.py`. Comandos: teclas 1–5 mapeiam para os primeiros estados; `l` lista por estado; `d` remove o último; `q` sai. Os exemplos são salvos em `state.classifier.examples_path`.
3. **Transições:** adicionar entradas em `phase3.transitions` para cada `(state, event)` desejado (ver sec. 5).

### 2.3 Estado especial

- **`unknown`**: costuma ser usado quando a confiança do classificador fica abaixo de `state.unknown_threshold`. Pode ser listado em `phase5.need_planning_states` para que o VLM sugira ações ao entrar nesse estado.

---

## 3. Eventos

| Evento   | Constante (código) | Quando é disparado |
|----------|--------------------|---------------------|
| **enter** | `EVENT_ENTER` em `src/fsm.py` | Ao **entrar** em um estado (primeira vez que o classificador emite esse `state_id` ou ao mudar de outro estado para este). |
| **leave** | `EVENT_LEAVE` em `src/fsm.py` | Ao **sair** de um estado (quando o classificador muda de `state_id`; as ações de leave são do estado **anterior**). |

### 3.1 Ordem de execução no pipeline

Em `run_phase3.py`, quando o estado muda de A para B:

1. São obtidas as ações para **(A, leave)** e executadas (se permitido por cooldown e regras).
2. Em seguida, as ações para **(B, enter)** (ou as ações retornadas pelo VLM, se Fase 5 ativa e condições atendidas) e executadas.

A primeira vez que um estado é visto pode ainda disparar **(B, enter)** se `phase3.emit_enter_on_first_state` for `true`.

---

## 4. Ações

### 4.1 Tipos e parâmetros

Definidos em `src/actions.py` (classe `Action`). O executor está em `src/executor.py`.

| Tipo    | Parâmetros principais | Descrição |
|---------|----------------------|-----------|
| **CLICK** | `x`, `y` (int) | Clique em coordenadas de tela (pyautogui). |
| **TYPE**  | `text` (str) | Digitação do texto; `extra.interval` opcional entre teclas. |
| **WAIT**  | `seconds` (float) | Espera em segundos. |
| **KEY**   | `key` ou `text` (str) | Uma tecla (ex.: "enter", "tab"). |
| **HOTKEY**| `keys` (lista de str) | Combinação (ex.: `["ctrl", "c"]`). Aceita "ctrl+c" ou "ctrl c" no parser VLM. |
| **NOOP**  | — | Nenhuma operação; usada quando não há ação configurada. |

Outros campos da ação: `extra` (dict), usado por exemplo para `interval` em TYPE.

### 4.2 Formato no config (YAML)

Cada ação em `phase3.transitions` é um dict com `type` e os parâmetros opcionais:

```yaml
# Uma ação
- type: CLICK
  x: 100
  y: 200

# Ou sequência de ações
- type: WAIT
  seconds: 0.2
- type: CLICK
  x: 100
  y: 200
- type: TYPE
  text: "hello"
```

---

## 5. Transições (tabela FSM)

### 5.1 Onde são definidas

- **Config:** `config/default.yaml` → `phase3.transitions`.
- **Código:** `src/fsm.py` (classe `FSM`), `src/decision_engine.py` (`build_decision_engine_from_config` lê `phase3.transitions` e opcionalmente `phase3`/`fsm`).

### 5.2 Formato de cada transição

Cada item é um dict com:

| Campo   | Obrigatório | Descrição |
|---------|-------------|-----------|
| **state** | Sim | `state_id` (deve estar em `state.state_ids`). |
| **event** | Não (default: `enter`) | `"enter"` ou `"leave"`. |
| **action** | Sim | Um dict de ação ou **lista** de dicts (sequência de ações). |

### 5.3 Exemplo completo

```yaml
phase3:
  transitions:
    - state: menu
      event: enter
      action:
        - type: WAIT
          seconds: 0.2
        - type: CLICK
          x: 100
          y: 200
    - state: menu
      event: leave
      action: { type: NOOP }
    - state: browser
      event: enter
      action: { type: KEY, key: "tab" }
```

Transições não definidas retornam lista vazia (equivalente a NOOP).

---

## 6. Fluxo no pipeline (integração com Fases 1–6)

1. **Fase 1:** captura + embedding + detecção de mudança → `Phase1Output` (com ou sem ONNX).
2. **Fase 2:** agregação + classificador → `state_id` + confiança.
3. **run_phase3:**
   - Se o estado mudou (ou é o primeiro): decide se executa **leave** do estado anterior e **enter** do novo.
   - **Fase 4** (opcional): enriquece com OCR/UI; usado para validação de CLICK (`validate_click_inside_ui`) e para contexto do VLM.
   - **Fase 5** (opcional): para **(novo_state, enter)**, se `should_use_vlm` (ex.: confiança baixa ou estado em `need_planning_states`), o VLM pode retornar a lista de ações no lugar da FSM.
   - **DecisionEngine:** `get_actions(state_id, event)` → lista de `Action`.
   - **Executor:** executa cada ação (respeitando `phase3.executor.dry_run`, validação de CLICK quando Fase 4 ativa, e métricas Fase 6).
4. **Fase 6:** métricas (latência por estágio, taxa mudou, erros de execução); pipeline pode rodar em modo assíncrono.

---

## 7. Referência rápida de arquivos

| Conceito    | Arquivo / config |
|------------|-------------------|
| Estados    | `config/default.yaml` → `state.state_ids`, `state.classifier.examples_path` |
| Eventos    | `src/fsm.py` → `EVENT_ENTER`, `EVENT_LEAVE` |
| Ações      | `src/actions.py` → `Action`, tipos e `from_dict` |
| FSM        | `src/fsm.py` → `FSM`, tabela `(state_id, event)` → `List[Action]` |
| Motor      | `src/decision_engine.py` → `DecisionEngine`, `build_decision_engine_from_config` |
| Transições | `config/default.yaml` → `phase3.transitions` |
| Executor   | `src/executor.py` → `ActionExecutor` |
| Coleta de exemplos | `collect_state_examples.py` |

---

*Documento alinhado ao pipeline das Fases 1–6 e ao `PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md`.*
