# empiroar-simulation

Native conversion of tree sequences (`.trees` files written by tskit or msprime) into
[empiroar](https://pypi.org/project/empiroar/)'s ROAR genotype format.

It reads the file by path and does not depend on msprime or Python tskit: write the
`.trees` file with whatever tool you already use.

```bash
pip install "empiroar[simulation]"
```

This package is a prototype; its output may change shape between releases.

- Documentation: https://docs.empiroar.io
- Source and issues: https://github.com/empirico-oss/empiroar
