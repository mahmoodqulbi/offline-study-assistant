# Offline Study Assistant

A study assistant that runs **entirely on your own computer**. It answers
questions from your notes, quotes the sentence it used, writes revision
questions, grades your answers, and includes a benchmark that compares small
open-source models on the same tasks.

No internet, no API keys, no data leaves the machine. Models run through
[Ollama](https://ollama.com).

Use it from a **web page on localhost** or from the terminal menu.

## Screenshots

**Terminal Screenshot**
![alt text](docs/image.png)
**UI Screenshot 1**
![alt text](docs/ui-ask.png) 
**UI Screenshot 2**
![alt text](docs/ui-quiz-results.png) 

## Features

- **Grounded answers.** Answers come only from your notes, with the supporting
  sentence and file shown. If nothing in the notes matches, the model is not
  called and the app says "Not found in notes".
- **Reliable structured output.** Every model reply is forced into a JSON Schema
  and validated with Pydantic. Invalid replies are sent back with the exact
  error and retried (up to 3 times).
- **Quote check.** A validator confirms the evidence sentence really exists in
  the notes, so the model cannot invent a quote.
- **Quiz mode.** Generates questions from your notes, grades your answers, and
  ends with a "To revise" list. Yes/no questions are rejected, and a number
  guard stops "1000" being accepted for "100".
- **Web interface.** A Streamlit page with Ask and Quiz tabs, a model picker,
  and note upload. It listens on localhost only and sends no usage statistics.
- **Model benchmark.** Q&A (with trap questions), grading and question
  generation across several models, with accuracy, reliability and speed.

## How it works

```
 notes/*.txt, *.md
        |
        v
 load + split by heading/paragraph  -->  keyword search (top 3 sections)
                                                |
                                   no match ----+---- match
                                      |               |
                           "Not found in notes"       v
                                              prompt + JSON Schema --> Ollama (local model)
                                                                          |
                                                                          v
                                                              Pydantic validation
                                                              (shape + quote exists in notes)
                                                                 |            |
                                                               valid        invalid
                                                                 |            |
                                                          answer + evidence   error sent back, retry (max 3)
```

| Module | Responsibility |
|---|---|
| `study_assistant/config.py` | Paths (built from the project folder), default model, limits |
| `study_assistant/notes.py` | Load notes, split into sections, keyword search |
| `study_assistant/schemas.py` | Pydantic models and validators |
| `study_assistant/llm.py` | The single Ollama call with validation and retry |
| `study_assistant/qa.py` | Grounded question answering |
| `study_assistant/quiz.py` | Question generation and grading |
| `study_assistant/cli.py` | Terminal menu program |
| `app.py` | Streamlit web interface (same modules as the CLI) |
| `benchmark/run.py` | Model comparison |

## Quick start

Requirements: Python 3.10+ and [Ollama](https://ollama.com/download).

```bash
ollama pull llama3.2:3b

git clone https://github.com/mahmoodqulbi/offline-study-assistant.git
cd offline-study-assistant
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

streamlit run app.py           # web interface, opens http://localhost:8501
python -m study_assistant      # or the terminal menu
```

On a fresh clone the app uses the demo notes in `sample_notes/`. Put your own
`.txt` or `.md` files in `notes/` (subfolders are fine) and they are used instead.

In the web interface you can also upload `.txt`/`.md` files from the sidebar;
they are saved into `notes/`. Use **Reload notes** after editing files by hand.

```bash
python -m study_assistant --model gemma2:2b        # another model
python -m study_assistant --notes "D:/Uni/Notes"   # any notes folder
```

## Benchmark

```bash
ollama pull qwen2.5:3b
ollama pull gemma2:2b
python -m benchmark.run                    # all three models
python -m benchmark.run --seeds 1 2 3      # several runs for steadier numbers
python -m benchmark.run llama3.2:3b --plain   # v1 answers without evidence quote
```

Summary of the November 2026 run ([full write-up](docs/benchmark.md)):

| Model | QA acc (v2) | Grade acc (v2) | 1st-try valid | Sec/call |
|---|---|---|---|---|
| **llama3.2:3b** | **80%** | 100% | **100%** | **9.8** |
| qwen2.5:3b | 40% | 100% | 78% | 14.3 |
| gemma2:2b | 70% | 100% | 94% | 16.1 |

Key lessons: schema-forced JSON is reliable even on 2-3B models; a strict
evidence rule helps transparency but hurts weaker models; and every model
answered a "forbidden (403)" trap with the related 401 fact instead of
admitting it was missing.

## Tests

The tests replace Ollama with canned replies, so they run in a few seconds
without any model. They also drive the Streamlit page headlessly (Ask and a
full Quiz round).

```bash
pip install -r requirements-dev.txt
pytest
```

## Limitations

- Keyword search, not embeddings: questions must share words with the notes,
  and it works best in English.
- Small models still answer some trap questions with a related fact. The
  evidence sentence is shown so you can check.
- Only `.txt` and `.md` notes for now.
- The benchmark is small (10 cases per task).

## Roadmap

- PDF and Word import
- Embedding search (e.g. `nomic-embed-text` through Ollama)
- Larger benchmark with more subjects

## Project history

Built step by step: first model call, structured output, retry loop, notes Q&A,
quiz, two benchmark versions, then the final app. 

## License

MIT
