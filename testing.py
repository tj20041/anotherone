import logging
import sys
from pyspark.sql.types import StructType, StructField, IntegerType, StringType

# ==========================================
# 0. DATABRICKS-SAFE LOGGING SETUP
# ==========================================
logger = logging.getLogger("CustomerDemographicsETL")
logger.setLevel(logging.INFO)

# Prevent duplicate handlers if the cell is re-run
if not logger.handlers:
    stream_handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

logger.propagate = False

logger.info("Initializing Customer Demographics ETL Job...")

# Canonical column order enforced across all Bronze DataFrames
CANONICAL_COLUMNS = ["id", "name", "age"]

try:
    # ==========================================
    # 1. SCHEMA DEFINITIONS
    # ==========================================
    logger.info("Defining explicit schemas...")
    schema1 = StructType([
        StructField("id", IntegerType(), True),
        StructField("name", StringType(), True),
        StructField("age", IntegerType(), True)
    ])

    # schema2 now uses the same canonical column order as schema1
    # to make the schema contract explicit and consistent
    schema2 = StructType([
        StructField("id", IntegerType(), True),
        StructField("name", StringType(), True),
        StructField("age", IntegerType(), True)
    ])

    # ==========================================
    # 2. BRONZE LAYER (Extraction)
    # ==========================================
    logger.info("Extracting data into Bronze layer...")
    df1_bronze = spark.createDataFrame([
        (1, "Alice", 25),
        (2, "TestUser", -15),
        (3, "Charlie", 30)
    ], schema=schema1)

    # Data tuples reordered to (id, name, age) to match the canonical schema2
    df2_bronze = spark.createDataFrame([
        (4, "Dave", 22),
        (5, "BotAccount", -5),
        (6, "Eve", 28)
    ], schema=schema2)

    # Schema validation assertions: catch column order mismatches at extraction
    # time rather than as a cryptic cast error during the Gold union
    assert df1_bronze.columns == CANONICAL_COLUMNS, (
        f"df1_bronze schema mismatch: {df1_bronze.columns}"
    )
    assert df2_bronze.columns == CANONICAL_COLUMNS, (
        f"df2_bronze schema mismatch: {df2_bronze.columns}"
    )
    logger.info("Bronze schema validation passed.")

    # ==========================================
    # 3. SILVER LAYER (Transformation)
    # ==========================================
    logger.info("Filtering noisy data for Silver layer...")
    df1_silver = df1_bronze.filter("age >= 0")
    df2_silver = df2_bronze.filter("age >= 0")

    # Defensive column reorder guard: explicitly select in canonical order
    # so the Gold union is safe even if upstream schema definitions drift
    df1_silver = df1_silver.select(*CANONICAL_COLUMNS)
    df2_silver = df2_silver.select(*CANONICAL_COLUMNS)

    # Data quality assertions: make filter correctness explicit and auditable
    assert df1_silver.filter("age < 0").count() == 0, (
        "df1_silver contains records with negative age after Silver filter"
    )
    assert df2_silver.filter("age < 0").count() == 0, (
        "df2_silver contains records with negative age after Silver filter"
    )
    logger.info("Silver data quality validation passed.")

    # ==========================================
    # 4. GOLD LAYER (Integration)
    # ==========================================
    logger.info("Integrating Silver tables into Gold layer...")
    # unionByName() aligns columns by name rather than position, correctly
    # matching 'id' to 'id', 'name' to 'name', and 'age' to 'age' regardless
    # of declaration order. This prevents the CAST_INVALID_INPUT
    # SparkNumberFormatException (SQLSTATE: 22018) caused by positional union().
    df_gold = df1_silver.unionByName(df2_silver)

    logger.info("Pipeline completed successfully.")
    display(df_gold)

except Exception as e:
    logger.error("Pipeline failed during execution. Error details: %s", str(e))
    raise
