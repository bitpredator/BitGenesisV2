# Installation

BitGenesis currently runs on Windows with Python 3.11 or newer. Configuration,
corpus loading, and tokenization use only the Python standard library. Training
and generation require the optional PyTorch dependency.

## System requirements

| Component | Current requirement or support |
| --- | --- |
| Operating system | Windows is the currently documented platform |
| Python | 3.11 or newer |
| Training and generation | PyTorch CUDA 12.6 build, installed from `requirements-training.txt` |
| Processor | CPU execution is supported |
| GPU | NVIDIA GPU with a CUDA-compatible driver; training automatically uses CUDA when available |
| RAM and free disk space | No minimum has been measured or published |

The model is initialized from random weights and runs locally. The included
conversation data contains original Italian examples for general responses and
Python programming, but is still small; training it is not expected to produce
a reliable general assistant. Training time and memory use depend on the
dataset and on settings such as context length, batch size, and model
dimensions in `config.toml`. The current default model is small, but this alone
is not enough to promise a minimum hardware configuration. Hardware
recommendations will be added after repeatable measurements on documented
datasets and settings.

## Set up the project

Open PowerShell in the repository folder and create a virtual environment:

```powershell
py -3 -m venv .venv
```

If the Python launcher is unavailable, use `python -m venv .venv` instead.
Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell activation is restricted, you can run the environment's Python
directly without changing the execution policy:

```powershell
.\.venv\Scripts\python.exe -m bitgenesis
```

## Install training support

Training and generation need PyTorch. Activate the virtual environment, then
install the dependency:

```powershell
python -m pip install -r requirements-training.txt
```

The training requirements install the CUDA 12.6 build of PyTorch. The project
automatically selects CUDA when it is available and otherwise falls back to
the CPU. Verify the selected Python environment can see the GPU:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Training limits PyTorch's caching allocator to 3 GiB, leaving a 1 GiB margin
for CUDA context overhead within the 4 GiB target. This is not a hard cap on
total GPU memory: CUDA driver/context allocations and other processes are
outside that allocator limit. Use `--device cpu` to force CPU training or
`--device cuda` to require CUDA.

The model starts with random weights; the result depends on the amount,
quality, and permitted use of your local text. Training a tiny example is not
expected to produce useful conversational behavior.

During chat, explicit work preferences such as “Preferisco risposte brevi e
passaggi numerati” are saved to `Preferenze.md` in the directory where
BitGenesis was started and included in subsequent prompts. Ambiguous messages
are not used to infer preferences. Use `/preferenze mostra`,

To build a local family tree, state an explicit relationship in chat.
BitGenesis encrypts `AlberoGenealogico.json` for the current Windows user after
each recognized statement; siblings and spouses are shown at the same
generation with distinct connectors. The web interface renders the evolving
SVG on demand and lets you add or remove both kinds of relationships manually;
it can also download the SVG when explicitly requested. In terminal chat use
`/albero mostra`, `/albero aggiungi <genitore> -> <figlio>`,
`/albero rimuovi <genitore> -> <figlio>`,
`/albero aggiungi fratelli <nome> -> <nome>`, or
`/albero rimuovi fratelli <nome> -> <nome>`,
`/albero aggiungi coniugi <nome> -> <nome>`, or
`/albero rimuovi coniugi <nome> -> <nome>`. Only explicitly stated
relationships are recorded; inferred links are not added. The encrypted JSON
stays local and is ignored by Git. Legacy plaintext JSON is encrypted on first
load, and previously generated SVG files are removed. Use `/preferenze mostra`,
`/preferenze aggiungi <testo>`, and `/preferenze sostituisci <testo>` in the
terminal, or manage them in the web interface. `Preferenze.md` is ignored by
Git because it may contain personal information.

## Configure generation and model defaults

Edit `config.toml` to set the default generation length and temperature, the
evaluation settings, and the model dimensions used by training. For example:

```toml
[generation]
max_new_tokens = 80
temperature = 1.0

[evaluation]
max_new_tokens = 160
temperature = 0.7

[model]
vocab_size = 1000
context_length = 128
embedding_dim = 64
heads = 4
layers = 2
dropout = 0.1
```

Command-line options take precedence over the configuration. For example:

```powershell
python -m bitgenesis --max-new-tokens 120 --temperature 0.8 --effort auto
python -m bitgenesis --web
python -m bitgenesis --web --port 8766
python -m bitgenesis.generate --prompt "Ciao" --max-new-tokens 120 --temperature 0.8
python -m bitgenesis.train --data-format conversations --context-length 96 --embedding-dim 48 --heads 4
python -m bitgenesis.evaluate --temperature 0.6 --max-new-tokens 120
```

Values are checked when the configuration is loaded; invalid temperatures,
token counts, or incompatible model dimensions produce an error.

During chat, use `/impegno auto`, `/impegno minimo`, `/impegno medio`, or
`/impegno alto` to change the effort level; `/impegno` displays the current
setting. Auto uses simple request cues to select a level: short messages use
minimum, ordinary questions use medium, and longer or task-oriented requests
use high. Minimum uses one quarter of `max_new_tokens`, medium uses the
configured value, and high uses twice that value. These levels change only the
maximum response length; they do not add reasoning capabilities or guarantee
more accurate answers.

## Retrieve information from the local corpus

During chat, BitGenesis searches `.txt` documents and `.jsonl` conversations in
the configured `paths.datasets` directory. For questions that strongly match a passage, it
quotes the passage directly with its relative file and line or paragraph;
otherwise it adds up to two relevant excerpts to the model prompt. The prompt
asks the model to treat excerpts as data, avoid filling gaps with invented
details, and cite the provided source location. Retrieval uses lexical term
matching; it does not browse the Internet or verify whether a source is true.
Its effectiveness depends on the coverage and quality of the local corpus.

The index is built in memory the first time a question reaches the model and
reused for that chat session. Restart the terminal chat or web server to index
corpus changes. If a matching excerpt does not fit the model's context window,
it is omitted rather than displacing the user's message or conversation history.

After training a conversation model, compare the four levels against a small
fixed prompt set with:

```powershell
python -m bitgenesis.evaluate --compare-effort --max-new-tokens 80
```

The command saves `data/models/effort_benchmark_results.jsonl`. It records the
response, selected level, tokenizer count of response tokens, and generation
time for each prompt and mode. Compare response quality manually against the
criteria recorded in the report; performance measurements do not establish
factual correctness.

## Verify the installation

Run the test suite from the repository root:

```powershell
python -m unittest discover -s tests -v
```

Start the terminal interface:

```powershell
python -m bitgenesis
```

For a browser-based local interface, run:

```powershell
python -m bitgenesis --web
```

The page opens automatically and provides local chat, profile and effort
controls, project instructions, and conversational model training. The
interface listens only on `127.0.0.1`; keep the terminal window open while
using it and press `Ctrl+C` to stop the server. If port 8765 is already in
use, choose another port with `--port 8766`.

The terminal shows an ASCII welcome banner with the model-file status and
reminds you that responses are experimental. Type `esci` to exit. After
training a conversation model as described below,
`python -m bitgenesis` loads the local checkpoint and tokenizer and generates
responses during the session. It reports a clear message if either artifact is
missing. Previous user/assistant turns are included in subsequent prompts
during the session; when the context window fills, the newest complete turns
are used. A message that cannot fit on its own is rejected with an explanation.
Type `/compact` to ask the local model for a summary of older turns. BitGenesis
shows the proposed summary and only replaces the in-memory history after you
confirm; declining leaves it unchanged. Summaries are experimental and may
omit details, so review them before accepting. Conversation history is not
saved after exit.

The chat starts with the general `chat` profile. Switch profiles with
`/agente chat` or `/agente coding`; `/agente` displays the active profile. The
coding profile guides responses toward coding tasks, but both profiles use the
same checkpoint and share conversation history and `Genesis.md` instructions.
They do not represent separately trained models. Explicit requests for a
self-introduction and standalone greetings such as `Ciao` receive short
informational responses without model generation. Other messages use the
trained model. For programming requests, Coding follows project conventions,
favors focused changes, asks about essential missing requirements, and
distinguishes executed tests from suggested or unrun tests. For programming requests,
Coding follows project conventions, favors focused changes, asks about
essential missing requirements, and distinguishes executed tests from
suggested or unrun tests.

Project-specific persistent instructions are stored in `Genesis.md` in the
directory where BitGenesis was started. Use `/genesis aggiungi <testo>` to
append instructions, `/genesis sostituisci <testo>` to replace the current
instructions, and `/genesis mostra` to read them back. The file is loaded for
each generated reply. Changes are explicit; ordinary conversation never writes
to the file. As with other generated replies, the experimental model may not
reliably follow the instructions.

In local mode, BitGenesis always addresses the person using it as `Utente`;
nicknames cannot be selected or reserved locally. Personal nicknames may be
added in a future official-server version and associated with verified
accounts.

## Add local training data

Training data stays in `data\datasets\`, which is excluded from Git. Only use
material you have permission to use.

For conversational training, create UTF-8 `.jsonl` files. Each non-empty line
must contain a JSON object with a `messages` array made of alternating,
non-empty user and assistant messages, starting with the user and ending with
the assistant. A line may contain multiple turns:

```json
{"messages":[{"role":"user","content":"Ciao!"},{"role":"assistant","content":"Ciao, come posso aiutarti?"}]}
{"messages":[{"role":"user","content":"Quanto fa 2 + 2?"},{"role":"assistant","content":"Fa 4."},{"role":"user","content":"E 3 + 3?"},{"role":"assistant","content":"Fa 6."}]}
```

Each JSONL line is one conversation, and files are loaded recursively in stable
path order. Before training, exact duplicate conversations are reported with
their file and line locations. Copies are retained, but all copies are assigned
to the same training or validation split to avoid leakage. The training
pipeline splits whole conversations before learning the tokenizer, so
validation conversations are not used to train it. At least two distinct
conversations are required for a non-empty validation split. Both splits must
contain more tokens than the configured context length (128 by default).

The included `data\datasets\programmazione_python_basi.jsonl` and
`data\datasets\programmazione_python_pratica.jsonl` provide Italian lessons
from introductory syntax to practical topics: conditions, loops, collections,
functions, type annotations, exceptions, files, JSON, modules, virtual
environments, classes, and tests. They are included automatically when training
on the default conversation corpus. The examples target Python 3.11 or newer.
After training, use `data\evaluation\programming_prompts.jsonl` to review
answers across these topics; criteria support manual review and do not prove
generated code is correct.

Plain UTF-8 `.txt` documents remain supported as an alternative. Select the
input format explicitly using `--data-format text` or
`--data-format conversations`. Exact duplicate text documents are reported and
kept in the same split as one another.

## Train and generate text

Train with the JSONL conversation format from the repository root:

```powershell
python -m bitgenesis.train --data-format conversations --steps 1000
```

For plain-text `.txt` files instead, run:

```powershell
python -m bitgenesis.train --data-format text --steps 1000
```

Training data and model artifacts are saved locally in the ignored `data`
directory. The default model is intentionally small and CPU-oriented. Adjust
the context length, model dimensions, batch size, and step count for your
hardware and dataset. The training command prints periodic training and
validation losses and saves the run settings and loss history to
`data\models\training_metrics.json`. Use `--metrics-output` to choose a
different report path, and a different `--output-dir` for each run you want to
keep. A resumable checkpoint, including the optimizer and random-number
generator states, is periodically saved to
`data\models\bitgenesis_training.pt`; the default interval is 100 steps and
`--checkpoint-interval` changes it. The final inference checkpoint remains
`data\models\bitgenesis.pt`. Training also saves
`data\models\bitgenesis_best.pt` when validation loss improves and selects it
for inference; the metrics report records the selected step and loss. If
interrupted, the latest periodic checkpoint limits lost work to at most one
checkpoint interval; before the first checkpoint is written, there is nothing
to resume yet.

To resume the default checkpoint and train until a total of 2000 steps:

```powershell
python -m bitgenesis.train --data-format conversations --steps 2000 --resume
```

`--resume` prefers `bitgenesis_training.pt` and falls back to `bitgenesis.pt`
for older model-only checkpoints. Use `--resume-from CHECKPOINT` to select
another local file.
Resumption checks the encoded dataset, tokenizer, model, and training settings;
if they differ, training stops with an error. `--steps` is the total target step
count, not the number of additional steps. Existing model-only checkpoints are
still loadable and can be used with `--resume-from`; they resume from their
weights with a fresh optimizer and step count. The losses are sampled estimates
for monitoring training, not a measure of answer quality. The command also
prints a short generated reply. The
tokenizer marks user and assistant roles and an end-of-response token;
generation stops at that marker or when the token limit is reached. For
conversational data, the loss is
calculated only on assistant response tokens and end-of-response markers;
user messages and role markers are context only. Plain-text training continues
to calculate loss on every next-token target.

Generate text from a saved checkpoint later:

```powershell
python -m bitgenesis.generate --prompt "Ciao, come stai?"
```

The generated output is an experiment, not evidence that the model understands
Italian or can reliably answer questions.

## Evaluate a conversation model

The fixed Italian evaluation prompts and manual review criteria are in
`data\evaluation\prompts.jsonl`. This file is separate from the training
directory and is not loaded by the training command. The prompts use different
wording from the synthetic training examples to check whether the model can
respond to the same facts without simply repeating a training question.

After training a conversation model, run the evaluation with a fixed seed:

```powershell
python -m bitgenesis.evaluate --seed 42 --output data\models\evaluation.jsonl
```

The report records each prompt, response, review criteria, generation settings,
checkpoint path, and checks for empty replies or internal conversation
markers. In each report row, fill in `passed` as `true` or `false` for every
criterion after reviewing the response. Passing the automatic checks alone
does not mean its factual answer is correct. Keep reports out of the training
directory.

To compare two checkpoints, keep their model and tokenizer files in separate
directories and run the same cases, seed, temperature, and token limit for
each. Give each run a different `--output` path and compare the saved reports.
