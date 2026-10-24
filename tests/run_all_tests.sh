#!/bin/bash
# Run the VOYAGER 2 suite. No test starts Metashape or touches a card: the
# fake executable in tests/fake_metashape/ stands in for Metashape.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="${VOYAGER2_TEST_PYTHON:-/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python}"
cd "$here"
"$python" -m pytest -q -p no:cacheprovider tests "$@"
