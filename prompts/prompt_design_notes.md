# Prompt design notes

The prompt files operationalize the four rating dimensions in a form that can be used for stateless LLM calls. They preserve the task structure of the human questionnaire while asking for machine-readable JSON output.

For reproducibility, hold the following parameters constant across calls when possible:

- temperature: 1.0
- top_p: 1.0
- max tokens: 500
- frequency penalty: 0.0 for OpenAI chat completions
- stateless calls: yes
- number of repeated calls/runs: 30

The collection script logs both raw responses and parsed CSV outputs.
