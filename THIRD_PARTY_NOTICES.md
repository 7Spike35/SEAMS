# Third-party notices

SEAMS builds on the MIT-licensed Agentic Harness Engineering framework. Its
original copyright and license are retained in `LICENSE`. Attribution is not
removed for anonymous review.

- **NexAU**: external dependency, `nex-agi/NexAU`, version v0.3.9; repository-derived
  tool and middleware files retain their own copyright/license headers.
- **Harbor compatibility fork**: vendored under `vendor/harbor`, version 0.1.42,
  including the OpenSandbox adapter and NexAU integration. Its Apache-2.0 license
  is `vendor/harbor/LICENSE`. The source includes the NexAU and OpenSandbox
  integration used by the controller. This is not a claim that the fork is an
  unmodified upstream PyPI release. Local publication edits remove machine-only
  paths/comments; no upstream Git history or credentials are included.
- **NexAU-harbor**: container CLI dependency; pinned by the runtime recipe to
  revision `981704263b98560071b1f7219d20dfdc64b98dba` of `Curry09/NexAU-harbor`.
- **Google/Gemini-derived shell tools** and **Nex-AGI components** retain their
  Apache-2.0 headers. The Apache-2.0 text is included in `licenses/Apache-2.0.txt`.
- Benchmark data and model weights are separate dependencies, governed by their
  respective licenses; neither is redistributed here.
