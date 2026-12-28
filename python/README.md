# jepa-pusht

The Python package supplies the pinned data pipeline, teacher supervision,
projection, student training, integer export, reference planner, native
bindings and closed-loop evaluation for Tiny JEPA for Push-T.

Use Python 3.11 through 3.13. The reference checkout selects 3.12.16.
Run `make setup native` at the repository root and `uv run --frozen jepa-pusht --help`
in `python/`. The [raw-frame example](../docs/spec/02-public-api.md#minimal-replay)
checks the 24,248-byte synthetic fixture. It needs no research inputs.

For an installed wheel set `JEPA_NATIVE_LIB` to the absolute path of the
verified shared library supplied separately for your platform. Use
`jepa_pusht.format.load` to read a complete v2 file and close
`jepa_pusht.native.NativeModel` with a context manager. Plan inputs are
64 × 64 RGB byte arrays and an unsigned 64-bit seed. Each of the 50
integer coordinates is in 1/8192 training standard deviations.

Pipeline commands require a source checkout. `--work` before a command
selects private storage. Use the [runbook](../docs/REPRODUCE.md) for
training and measurement order and the [specification](../SPEC.md) for
compatibility, failure codes and versioned records. Fixture agreement alone
establishes no controller success rate.
