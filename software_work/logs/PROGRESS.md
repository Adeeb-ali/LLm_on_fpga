# TinyChat-Z2 software work — progress log

| Time | Step | Status / numbers |
|---|---|---|
| 19:33 | Setup | Folders created, venv created, packages installing |
| 19:42 | S1 Export | SmolLM2-135M-Instruct exported, revision 12fd25f773, 5 sanity prompts answered |
| 19:57 | S2 FP32 reference | FP32 WikiText-2 ppl 19.831; all-INT8 (RTN, W8A8, KV8) ppl 19.915 (+0.42%) -> fake-quant sanity PASS; top-1 vs FP32 96.3% |
| 20:11 | S3 INT4 methods | RTN INT4: WikiText ppl +48.2%, top-1 67.9% |
| 21:51 | Restart | Vivado closed; restarting steps 03-07 with lower memory use |
| 22:05 | S3 INT4 methods | RTN INT4: WikiText ppl +48.2%, top-1 67.9% |
| 22:21 | S3 INT4 methods | GPTQ INT4: WikiText ppl +33.0%, top-1 72.0% |
| 22:34 | S3 INT4 methods | AWQ+RTN INT4: WikiText ppl +33.3%, top-1 71.6% |
| 22:49 | S3 INT4 methods | AWQ+GPTQ INT4: WikiText ppl +16.7%, top-1 78.4% |
| 22:50 | S3 INT4 methods | best INT4 method = AWQ+GPTQ (KL 0.1788, ppl +16.7%); weights saved to quant/weights_candidates.pt |
| 22:55 | S4 Sensitivity | 50/211 matrices measured, about 15 min left |
| 22:59 | S4 Sensitivity | 100/211 matrices measured, about 10 min left |
| 23:04 | S4 Sensitivity | 150/211 matrices measured, about 6 min left |
| 23:09 | S4 Sensitivity | 200/211 matrices measured, about 1 min left |
| 23:10 | S4 Sensitivity | done in 20 min. Most sensitive: lm_head, L29.down_proj, L18.v_proj, L23.v_proj, L29.up_proj. Least sensitive: L06.o_proj, L20.o_proj, L00.q_proj, L25.q_proj, L28.q_proj |
| 23:47 | S5 Bit allocation | candidate M1 (budget +1% ppl): 73/211 matrices INT4, 122.3 MB/token (all-INT8 = 142.9, all-INT4 = 75.6), proxy ppl +0.82%, top-1 92.2% |
| 00:11 | S5 Bit allocation | candidate M2 (budget +2% ppl): 75/211 matrices INT4, 121.8 MB/token (all-INT8 = 142.9, all-INT4 = 75.6), proxy ppl +0.79%, top-1 92.0% |
| 00:35 | S5 Bit allocation | candidate M3 (budget +3% ppl): 77/211 matrices INT4, 121.3 MB/token (all-INT8 = 142.9, all-INT4 = 75.6), proxy ppl +0.82%, top-1 92.0% |
| 01:27 | S6 Full testing | FP32: 537.9 MB/tok, WikiText ppl 19.831, chat top-1 100.0%, ARC-E 45.4, HellaSwag 44.0, TQA 43.0, IFEval 20.3 (52 min) |
| 02:28 | S6 Full testing | INT8: 142.9 MB/tok, WikiText ppl 19.883, chat top-1 97.0%, ARC-E 46.2, HellaSwag 43.4, TQA 43.2, IFEval 18.5 (61 min) |
| 03:30 | S6 Full testing | INT4: 75.6 MB/tok, WikiText ppl 23.136, chat top-1 79.2%, ARC-E 48.8, HellaSwag 44.0, TQA 44.2, IFEval 17.7 (61 min) |
| 04:31 | S6 Full testing | M1: 122.3 MB/tok, WikiText ppl 20.238, chat top-1 91.5%, ARC-E 46.0, HellaSwag 44.0, TQA 42.3, IFEval 19.0 (61 min) |
| 05:32 | S6 Full testing | M2: 121.8 MB/tok, WikiText ppl 20.253, chat top-1 91.6%, ARC-E 46.6, HellaSwag 44.6, TQA 42.2, IFEval 19.8 (61 min) |
| 06:34 | S6 Full testing | M3: 121.3 MB/tok, WikiText ppl 20.259, chat top-1 91.6%, ARC-E 46.2, HellaSwag 43.8, TQA 42.2, IFEval 19.0 (61 min) |
| 06:34 | S7 Selection | passing configs: ['INT8']; BEST = INT8 (142.9 MB/token, ppl +0.26%, top-1 97.0%); exported to quant/final/ |
| 06:34 | ALL | Steps 03-07 finished |
| 06:34 | S5b M0 | Starting safety-margin allocation (top-1 >= 93.5% on proxy) |
| 07:14 | S5 Bit allocation | candidate M0 (budget +2% ppl, top-1 >= 93.5%): 58/211 matrices INT4, 127.2 MB/token (all-INT8 = 142.9, all-INT4 = 75.6), proxy ppl +1.25%, top-1 93.5% |
| 08:15 | S6 Full testing | M0: 127.2 MB/tok, WikiText ppl 20.119, chat top-1 92.7%, ARC-E 46.8, HellaSwag 44.6, TQA 43.8, IFEval 20.1 (62 min) |
| 08:15 | S7 Selection | passing configs: ['M0', 'INT8']; BEST = M0 (127.2 MB/token, ppl +1.45%, top-1 92.7%); exported to quant/final/ |
| 14:50 | S7 Selection | passing configs: ['M0', 'INT8']; BEST = INT8 (142.9 MB/token, ppl +0.26%, top-1 97.0%); exported to quant/final/ |
| 15:23 | G C golden | C vs Python bit-exact: A (64 tok full logits) True, B (1100 tok top-40) True |
| 15:33 | G C golden | C vs Python bit-exact: A (64 tok full logits) True, B (1100 tok top-40) True |
