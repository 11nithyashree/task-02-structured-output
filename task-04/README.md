# Task 04: Capstone — Grounded Assistant

## Overview
This project implements a grounded assistant that stays within its allowed domain (RAG and AI assistant design), blocks unsafe or off-topic requests using guardrails, tracks estimated token usage and cost, and runs a scored evaluation suite.

## What Is Included
- `assistant.py`: Grounded assistant with input/output guardrails, token estimation, cost calculation, and a built-in evaluation runner.
- `eval_results.json`: Sample scored evaluation results across allowed, off-topic, and unsafe prompts.

## How to Run
```bash
python task-04/assistant.py
