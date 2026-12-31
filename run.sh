#!/bin/bash
# Run from the project root or invoke by path. The input is never modified.
set -euo pipefail
cd "$(dirname "$0")"
if [ "$(uname)" = Darwin ]; then
  JAVA_HOME=$(/usr/libexec/java_home -v 1.8)
  export JAVA_HOME
  export PATH="$JAVA_HOME/bin:$HOME/Library/Application Support/Coursier/bin:$PATH"
fi
mkdir -p work output
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/work/mpl"
python3 -m unittest discover -s tests -v 2>&1 | tee work/python-tests.log
python3 scripts/sample.py
sbt -J-Xmx3G test exportRuntime "run sequential" "Test / runMain SerializationCheck" 2>&1 | tee work/scala-tests.log
python3 scripts/analysis.py
python3 scripts/performance.py
python3 scripts/plot_results.py
python3 scripts/check_outputs.py
if [ "${1:-}" = --spark ]; then
  bash Verify-Spark.command
fi
