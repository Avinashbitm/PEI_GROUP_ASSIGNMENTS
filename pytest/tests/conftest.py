import glob
import os
import shutil
import sys

import pytest


def _ensure_java():
    """Point Spark at a JDK if JAVA_HOME isn't set and java isn't on PATH."""
    if os.environ.get("JAVA_HOME") or shutil.which("java"):
        return
    patterns = [
        r"C:\Program Files\Eclipse Adoptium\jdk-*",
        r"C:\Program Files\Java\jdk*",
        r"C:\Program Files\Microsoft\jdk-*",
        r"C:\Program Files\Zulu\zulu-*",
    ]
    for pattern in patterns:
        for jdk in sorted(glob.glob(pattern), reverse=True):
            if os.path.isfile(os.path.join(jdk, "bin", "java.exe")):
                os.environ["JAVA_HOME"] = jdk
                os.environ["PATH"] = os.path.join(jdk, "bin") + os.pathsep + os.environ["PATH"]
                return


_ensure_java()
# Make Spark workers use the same Python interpreter as pytest.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession  # noqa: E402


@pytest.fixture(scope="session")
def spark_session():
    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("SalesTransformationTests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "1")
        .getOrCreate()
    )
    yield spark
    spark.stop()
