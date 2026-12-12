# GestureConnect: ASL Recognition and RAG Chatbot

GestureConnect recognizes ASL fingerspelled letters from a webcam and sends the
assembled text to a local, PDF-grounded chatbot. The current classifier supports
the letters A-Z, a space class, and a backspace class. It recognizes individual
signs, not continuous sign-language sentences or grammar.

## Setup

Use Python 3.10 or 3.11 in a virtual environment. Install the project
dependencies:

```bash
python -m pip install -r requirements.txt
```

`llama-cpp-python` may need a compiler to build. The default configuration uses
CPU inference; GPU builds depend on the machine and CUDA setup.

## Train the ASL model

The training dataset should contain one directory for each numeric class:
`0`-`25` for A-Z, `26` for space, and `27` for backspace. Each directory should
contain image files for that sign. Every class included in training needs at
least two images.

```bash
python slr.py --dataset-dir /path/to/ASL --model-path asl_model_new.pkl
```

The model is saved to `asl_model_new.pkl` by default. Alternatively, set
`ASL_MODEL_PATH` to its location.

## Configure the chatbot

Provide a directory of PDF knowledge sources and a local GGUF language model.
The GGUF file is not included in this repository. For example, in a Bash shell:

```bash
export CHATBOT_PDF_DIR=/path/to/chatbot-pdfs
export CHATBOT_MODEL_PATH=/path/to/model.gguf
```

The default PDF directory is `data/chatbot_documents`. On its first run, the
chatbot builds a Chroma vector store in `chroma_db`; subsequent runs reuse it.
Set `CHATBOT_VECTOR_STORE` to change that location. Rebuild or remove the
vector-store directory after changing the PDF sources.

Optional settings:

- `CHATBOT_EMBEDDING_MODEL` (default: `NeuML/pubmedbert-base-embeddings`)
- `CHATBOT_GPU_LAYERS` (default: `0`; increase for a compatible GPU build)
- `CHATBOT_CONTEXT_LENGTH` (default: `4096`)

The embedding model is downloaded by Sentence Transformers the first time it is
used.

## Run the integrated application

```bash
python "slr+chatbot.py" --camera 0
```

In the webcam window, fingerspell a message. The accepted letter is appended
once; release your hand between signs, including repeated letters. The space
and backspace classes insert a space and delete the previous character.

- Press `q` to send the assembled message to the RAG chatbot.
- Press `c` to clear the message.
- Press `Esc`, or press `q` with an empty message, to exit.

The application requires a trained model, webcam, PDF source directory, GGUF
model file, and installed dependencies. Missing configuration or assets are
reported with an actionable error.
