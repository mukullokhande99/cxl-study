# Contributing

This repository is currently private research-in-progress. Software is MIT-licensed; public release remains subject to repository visibility and IP review.

Use Python 3.10+ for the existing analytical experiments. Run python run_all.py before changing the Python model. For the standalone browser explorer, open explorer/index.html and exercise single/combined clusters, valid/invalid numeric inputs, configuration export/import and CSV export.

Keep changes small. Add a regression test for every equation or encoding change. Document units, assumptions and validation limits. Never present synthetic defaults as measured PPA or use modeled GEMM performance as measured inference. Do not commit proprietary RTL, PDK files, licensed reports, private datasets or unpublished third-party material without permission.

For issues and proposed features, include a minimal configuration, expected behavior, actual behavior and reproducible steps.
