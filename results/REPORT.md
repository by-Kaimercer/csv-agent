| System | Accuracy (answerable, n=36) | Profile (n=10) | Compute (n=14) | Multi-step (n=12) | Refuses unanswerable (n=6) | False refusals | Grounded answers | Tool calls / q | LLM calls / q | Latency p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| Single-shot LLM (profile in prompt) | **31%** | 80% | 14% | 8% | 83% | 36% | n/a | 0.0 | 1.0 | 1.5s |
| Agent, no self-check | **97%** | 100% | 100% | 92% | 83% | 0% | n/a | – | – | – |
| Agent + self-check | **97%** | 100% | 100% | 92% | 83% | 0% | 100% | 2.3 | 4.4 | 9.4s |
| Routed (router -> single-shot | agent) | **86%** | 80% | 86% | 92% | 83% | 6% | 100% | 1.6 | 4.2 | 10.7s |

Router accuracy (profile -> single-shot, everything else -> agent): 86%.
Self-check: sent 5 answers back for revision; 0 went from wrong to right, 0 from right to wrong.
