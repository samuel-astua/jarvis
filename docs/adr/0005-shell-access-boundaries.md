# 0005. Shell access boundaries

**Status:** Accepted
**Date:** 2026-12-29

Jarvis needs a shell, but it is not possible to tell reliably from a command's text whether it is safe. We will give agents free use of a disposable sandbox, read-only access to the real PC, and writes on the real PC only after approval. The operating system enforces read-only access through a restricted user and read-only mounts, and that user cannot read SSH keys, password stores, browser data or other secrets. The cost is that some harmless commands will need approval, and the sandbox must be maintained.
