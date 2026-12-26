# External dependencies and release boundary

SSD-VLA integrates external VLA, dataset, and simulation projects without copying their model weights or full source trees into this repository.

| Component | Role | Release status |
| --- | --- | --- |
| Dream-VLX / Dream-VL | Backbone and RLDS training backend | External; use the revision and weights recorded in the selected run config |
| RoboTwin and XPolicyLab | Simulation and policy-serving integration | External; follow each upstream project's installation and license terms |
| IBM soft-masked-diffusion-language-models | Compatibility implementation used by selected upstream trainer interfaces | External optional dependency; set `SSD_VLA_SOFTMASK_ROOT` to the checkout at commit `8c3ec65872f6943ad366ffac877a0d6d8cffe29e`; no source checkout is included |
| PyTorch, Transformers, Accelerate, PEFT, NumPy, SciPy, PyYAML | Runtime and training libraries | Install versions suitable for the selected CUDA/Python environment |

The [workstation subset](../simulation/workstation/README.md) includes selected RoboTwin object meshes and the [processed RoboCasa knife and its attribution](../simulation/workstation/comb03-knife/NOTICE.md) for Comb03 `exclude_blue`. Keep all other simulator assets, pretrained model files, RLDS shards, training/evaluation outputs, API credentials, cluster credentials, and private paths outside the checkout. The example configs use environment placeholders for local model, data, and output roots.

The Dream-VLX backbone template records the upstream revision used during integration. For a scientific reproduction, also record the exact installed backend commit, model checkpoint revision/hash, dependency lock, dataset manifest/hash, and simulator commit in the experiment's own run record.

The Comb01 sampling check used Python 3.12, tensorflow-cpu 2.21.0, tensorflow-datasets 4.9.3 and protobuf 6.33.5. TFDS 4.9.3 uses a descriptor field removed in protobuf 7. Install the training extra in the same environment as the patched backend. The loader checks that all 12 components use shared action and proprioception scales and that the effective window probabilities match the manifest.

The default test suite can run without the upstream trainer checkout. Backend integration checks skip when the compatible Dream-VLX and soft-masking dependencies are unavailable; those skipped tests should be run in the pinned training environment before a reproduction is considered validated.
