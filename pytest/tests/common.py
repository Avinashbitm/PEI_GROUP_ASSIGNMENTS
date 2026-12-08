
from __future__ import annotations

import re

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

# Transformation logic copied as-is from PEI_GROUP_Assignment.ipynb
# (Task 1 helper, Task 2 dimensions, enriched orders, Task 4 aggregate)


#Convert source headers into snake_case

def normalize_column_names(df: DataFrame) -> DataFrame:
    """Convert source headers with spaces/hyphens into Delta-safe snake_case."""
    renamed = df
    for col_name in df.columns:
        clean_col = re.sub(r"[^a-zA-Z0-9]+", "_", col_name.strip()).strip("_").lower()
        renamed = renamed.withColumnRenamed(col_name, clean_col)
    return renamed


#Clean customer dimension (enriched_customers)

def transform_customers(df_customers: DataFrame) -> DataFrame:
    r"""
    Clean customer attributes:
    - Strip injected digits/symbols from customer_name while keeping Unicode letters (\p{L}).
    - Replace null/blank customer names with 'Unknown Customer'.
    - Standardize US phone numbers to 10 digits (null out '#ERROR!' and short fragments).
    - Flatten embedded newlines in address and zero-pad 5-digit postal codes.
    - Deduplicate on customer_id.
    """
    cleaned_name = F.trim(
        F.regexp_replace(
            F.regexp_replace(F.col("customer_name").cast("string"), r"[^\p{L}\s]", ""),
            r"\s+",
            " ",
        )
    )

    no_ext_phone = F.regexp_replace(F.col("phone").cast("string"), r"(?i)x.*$", "")
    digits_phone = F.regexp_replace(no_ext_phone, r"[^0-9]", "")
    std_phone = (
        F.when((F.length(digits_phone) == 13) & digits_phone.startswith("001"), F.substring(digits_phone, 4, 10))
        .when((F.length(digits_phone) == 11) & digits_phone.startswith("1"), F.substring(digits_phone, 2, 10))
        .otherwise(digits_phone)
    )

    clean_address = F.trim(F.regexp_replace(F.col("address").cast("string"), r"[\r\n]+", ", "))
    clean_postal = F.lpad(
        F.regexp_replace(F.col("postal_code").cast("string"), r"\.0$", ""), 5, "0"
    )

    return (
        df_customers.filter(F.col("customer_id").isNotNull() & (F.trim(F.col("customer_id")) != ""))
        .select(
            F.trim(F.col("customer_id")).alias("customer_id"),
            F.coalesce(F.nullif(cleaned_name, F.lit("")), F.lit("Unknown Customer")).alias("customer_name"),
            F.lower(F.trim(F.col("email").cast("string"))).alias("email"),
            F.when(F.length(std_phone) == 10, std_phone).otherwise(F.lit(None)).alias("phone"),
            clean_address.alias("address"),
            F.trim(F.col("segment").cast("string")).alias("segment"),
            F.coalesce(F.nullif(F.trim(F.col("country").cast("string")), F.lit("")), F.lit("Unknown")).alias("country"),
            F.trim(F.col("city").cast("string")).alias("city"),
            F.trim(F.col("state").cast("string")).alias("state"),
            clean_postal.alias("postal_code"),
            F.trim(F.col("region").cast("string")).alias("region"),
        )
        .dropDuplicates(["customer_id"])
    )


#Clean product dimension (enriched_products)

def transform_products(df_products: DataFrame) -> DataFrame:
    """
    Clean product catalog and enforce 1-row-per-product_id master grain.
    Products.csv contains 33 product_ids repeated across states; deduplicating
    deterministically prevents row explosion when joining with orders.
    """
    cleaned = (
        df_products.filter(F.col("product_id").isNotNull() & (F.trim(F.col("product_id")) != ""))
        .select(
            F.trim(F.col("product_id")).alias("product_id"),
            F.trim(F.col("category").cast("string")).alias("category"),
            F.trim(F.col("sub_category").cast("string")).alias("sub_category"),
            F.trim(F.regexp_replace(F.col("product_name").cast("string"), r"\s+", " ")).alias("product_name"),
            F.trim(F.col("state").cast("string")).alias("state"),
            F.round(F.col("price_per_product").cast(DoubleType()), 4).alias("price_per_product"),
        )
    )

    dedup_window = Window.partitionBy("product_id").orderBy(
        F.col("state").asc_nulls_last(),
        F.col("product_name").asc_nulls_last(),
    )

    return (
        cleaned.withColumn("_rn", F.row_number().over(dedup_window))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )


#Master enriched orders table (enriched_orders)

def build_enriched_orders(
    df_orders: DataFrame,
    df_customers: DataFrame,
    df_products: DataFrame,
) -> DataFrame:
    """
    Clean orders and enrich with customer (name, country) and product (category, sub_category).
    - Deduplicates orders on line-item primary key `row_id`.
    - Parses d/M/yyyy dates and extracts `order_year`.
    - Rounds `profit` to 2 decimal places.
    - Uses broadcast left joins so orders with unmapped product_ids are not dropped;
      infers missing category from Product ID prefix (FUR/OFF/TEC) with 'Unknown' fallback.
    """
    orders_clean = (
        df_orders.filter(F.col("row_id").isNotNull() & F.col("order_id").isNotNull())
        .select(
            F.col("row_id").cast(IntegerType()).alias("row_id"),
            F.trim(F.col("order_id").cast("string")).alias("order_id"),
            F.to_date(F.trim(F.col("order_date").cast("string")), "d/M/yyyy").alias("order_date"),
            F.to_date(F.trim(F.col("ship_date").cast("string")), "d/M/yyyy").alias("ship_date"),
            F.trim(F.col("ship_mode").cast("string")).alias("ship_mode"),
            F.trim(F.col("customer_id").cast("string")).alias("customer_id"),
            F.trim(F.col("product_id").cast("string")).alias("product_id"),
            F.col("quantity").cast(IntegerType()).alias("quantity"),
            F.round(F.col("price").cast(DoubleType()), 2).alias("price"),
            F.round(F.col("discount").cast(DoubleType()), 2).alias("discount"),
            F.round(F.col("profit").cast(DoubleType()), 2).alias("profit"),
        )
        .dropDuplicates(["row_id"])
        .withColumn("order_year", F.year(F.col("order_date")))
    )

    cust_lookup = df_customers.select("customer_id", "customer_name", "country")
    prod_lookup = df_products.select("product_id", "category", "sub_category")

    inferred_category = (
        F.when(F.col("o.product_id").startswith("FUR-"), F.lit("Furniture"))
        .when(F.col("o.product_id").startswith("OFF-"), F.lit("Office Supplies"))
        .when(F.col("o.product_id").startswith("TEC-"), F.lit("Technology"))
        .otherwise(F.lit("Unknown"))
    )

    return (
        orders_clean.alias("o")
        .join(F.broadcast(cust_lookup).alias("c"), on="customer_id", how="left")
        .join(F.broadcast(prod_lookup).alias("p"), on="product_id", how="left")
        .select(
            F.col("o.row_id"),
            F.col("o.order_id"),
            F.col("o.order_date"),
            F.col("o.order_year"),
            F.col("o.ship_date"),
            F.col("o.ship_mode"),
            F.col("o.customer_id"),
            F.coalesce(F.col("c.customer_name"), F.lit("Unknown Customer")).alias("customer_name"),
            F.coalesce(F.col("c.country"), F.lit("Unknown")).alias("country"),
            F.col("o.product_id"),
            F.coalesce(F.col("p.category"), inferred_category).alias("category"),
            F.coalesce(F.col("p.sub_category"), F.lit("Unknown")).alias("sub_category"),
            F.col("o.quantity"),
            F.col("o.price"),
            F.col("o.discount"),
            F.col("o.profit"),
        )
    )


#Profit aggregate table (agg_profit_summary)

def build_profit_aggregate_table(df_enriched_orders: DataFrame) -> DataFrame:
    """
    Aggregate profit by Year, Product Category, Product Sub-Category, and Customer
    using PySpark DataFrame transformations.
    """
    return (
        df_enriched_orders.groupBy(
            F.col("order_year").alias("year"),
            F.col("category").alias("product_category"),
            F.col("sub_category").alias("product_sub_category"),
            F.col("customer_id"),
            F.col("customer_name"),
        )
        .agg(
            F.round(F.sum(F.coalesce(F.col("profit"), F.lit(0.0))), 2).alias("total_profit"),
            F.sum(F.coalesce(F.col("quantity"), F.lit(0))).alias("total_quantity"),
            F.countDistinct("order_id").alias("distinct_orders"),
        )
        .orderBy("year", "product_category", "product_sub_category", "customer_name")
    )
