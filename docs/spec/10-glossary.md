# 10. Glossary

Use these terms in APIs, reports and reviews. The
[data model](03-data-model.md#notation) defines their storage.

| Term | Meaning in this project |
| --- | --- |
| JEPA | Joint-embedding predictive architecture. The student predicts future representations conditioned on actions. |
| Teacher | The pinned 192-dimensional LeWorldModel encoder for labels and the full checkpoint with its own solver for a comparison run. |
| Student | The deployed convolutional encoder, residual predictor and optional proposal. `z96_int8` is the one release recipe. |
| State | Seven simulator values. The controller receives pixels, never the pose vector. |
| Demonstration | An original human trajectory ID shared by multiple derived episodes. It is the split unit. |
| Episode | A recorded sequence with its own row offset and length. |
| Task | An ordered pair `(episode,start)` with the goal 25 environment steps later. |
| Official | The project's 50-task compatibility selection with rerendered images. It overlaps training demonstrations. |
| Dev | 200 tasks from nine development demonstrations. Use for selection. |
| Test | 500 tasks from 19 demonstrations excluded from student fitting. Public examples exist. No teacher-independence guarantee. |
| Step | One simulator action unless qualified as an optimiser update or predictor step. |
| Block | Five consecutive two-axis actions, flattened in time then x/y order. |
| Horizon | Five predictor steps, 25 environment steps, 50 signed action coordinates. |
| Budget | Either 50 environment steps per evaluation task or the explicit CEM search tuple. Name the unit. |
| CEM | Cross-entropy method. Refit a factorised proposal from elite candidates and return the final mean. |
| PCA | Principal component projection fitted on training teacher vectors. No whitening. |
| QAT | Quantisation-aware training with fake-quantised weights and floating activations. |
| Q16 | Signed integer in units of 1/65,536 environment units. Normalised plan words instead use 1/8,192 of a standard deviation. |
| Exact | Byte equality for the same accepted model, images, seed and effective solver settings. |
| Golden | Reviewed expected values from the independent reference, consumed read-only by verification. |
| Smoke | A fixture flagged as random. A clear flag alone cannot establish provenance. |
| Deployed bytes | Complete uncompressed `.jepa` length. Report runtime and other assets separately. |
| Run | One completed operation bound to a source, settings, environment and parent digests. |
| Promotion | A passing decision binding one model to its measured evidence and distributable bundle. |
| Wilson endpoint | A score-interval bound calculated on binary task outcomes. Clustered tasks limit its interpretation. |
