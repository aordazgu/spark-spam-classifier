#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SPARK_LOCAL_IP=127.0.0.1
if [ "$(uname)" = Darwin ]; then
  JAVA_HOME=$(/usr/libexec/java_home -v 1.8)
  export JAVA_HOME
  export PATH="$JAVA_HOME/bin:$HOME/Library/Application Support/Coursier/bin:$PATH"
fi
mkdir -p work output
echo 'Spark verification pending' > output/spark_status.txt
if [ ! -f work/sample.tsv ]; then python3 scripts/sample.py; fi
if [ ! -f work/sequential/predictions.csv ]; then sbt -J-Xmx3G "run sequential"; fi
if ! sbt -J-Xmx3G "run spark" 2>&1 | tee work/spark-run.log; then
  if grep -q 'java.net.SocketException: Operation not permitted' work/spark-run.log; then
    echo 'UNVERIFIED. Spark could not open a local socket. Retry Verify-Spark.command in an environment allowing loopback sockets.' > output/spark_status.txt
  else
    echo 'UNVERIFIED. The Spark job failed. Check work/spark-run.log before retrying.' > output/spark_status.txt
  fi
  cat output/spark_status.txt
  exit 1
fi
if ! python3 scripts/parity.py; then
  echo 'FAIL. Spark output verification failed. Inspect the prediction files under work/.' > output/spark_status.txt
  exit 1
fi
