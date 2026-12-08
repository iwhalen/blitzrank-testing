# Blitzrank testing 

This repo is a collection of scripts used to test my fork of Blitzrank. 

For the fork, see here: [https://github.com/iwhalen/BlitzRank](https://github.com/iwhalen/BlitzRank)

For the blog post on this topic, see here: []().

## Quickstart

These tests assume use of OpenRouter.

To start, put your OpenRouter `OPENROUTER_API_KEY` in your environment or use a `.env` file.

Then, to recreate the results from the blog, run:

```bash
uv run --env-file .env evaluate_decisions.py
uv run plot_comparison.py
uv run significance.py
```

If you're not using a `.env`, omit the `--env-file` flags.
