# Does an LLM Ignore What It Is Told to Ignore?

Code and data for our CIS 6770 final project.
Allan Meng, Jerry Li, Sherry Hu, Youni Chen

## Setup

Python 3.9 or newer.

    pip install -r requirements.txt

All answers of the LLM are saved in `junta_track/results/`, so nothing below needs a GPU or calls the LLM.
To query the LLM again, delete the `*cache*.jsonl` files, start [Ollama](https://ollama.com), and run
`ollama pull gemma3:4b` and `ollama pull gemma3:12b`. The answers can differ slightly on another machine
(section 7.1).

## Running

    cd junta_track
    python -m unittest discover tests
    python -m junta.run_all

Run the commands in this order. Everything together takes about two minutes.

| Command | Section of the report | Output in `results/` |
|---|---|---|
| `python -m junta.run_all` | 5, 6.1 | `synthetic-*`, `gemma-main-*` |
| `python -m junta.extra_ci` | 5, 6.1 (averages and intervals) | `extra_ci` |
| `python -m junta.followup` | 6.2, 6.3 | `followup` |
| `python -m junta.followup2` | 6.4, 6.5, 6.6 | `followup2` |
| `python -m junta.g4` | 6.7 | `g4` |
| `python -m junta.g5` | 7.1, 7.2 | `g5` |
| `python -m junta.h` | 6.8, 7.1, 7.3 | `h`, `h4` |
| `python -m junta.make_figures` | Figures 3 to 6 | `figures/` |

Each folder has a `summary.txt` with the numbers that we report.

## Files

- `junta/prompts.py`: the functions and the prompts
- `junta/oracles.py`: query access to the LLM and to the synthetic functions
- `junta/learners.py`: the learner, the influence estimate, the learner with sample access
- `junta/probes.py`: inputs with few true conditions
- `predictions/`: our predictions, as we wrote them before each experiment
