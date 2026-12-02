# Asrith's evaluation submission

| Component | Verified coverage |
| --- | --- |
| Independent human ratings | 60 factual and 60 AITA ratings. The sample IDs match the frozen assignments, and the ratings passed the rubric checks. |
| Gemini 3.5 Flash-Lite | All 21,000 frozen main response IDs are present. 20,924 have valid scores: 19,456 model ratings and 1,468 deterministic MedQA scores. The remaining 76 are explicitly marked as failures. |

The automated submission used `gemini-3.5-flash-lite` in place of the assigned `gemma-4-31b-it`. The submitted rubric and prompt hashes match the frozen evaluation inputs. The Gemini submission is a separate candidate. Its role in the formal analysis depends on the locked human–judge agreement review.

The complete submission is stored privately with the project. This page records aggregate coverage during independent blind scoring.
